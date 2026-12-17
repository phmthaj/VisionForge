import random
import shutil

import pytest
from PIL import Image

from visionforge.tasks.object_detection.analysis import analyze_gaps
from visionforge.tasks.object_detection.data.schemas import Annotation, BoundingBox, ClassDefinition, DetectionDataset, ImageSample
from visionforge.tasks.object_detection.models.schemas import ImagePrediction, InferenceConfig, PredictionResult
from visionforge.tasks.object_detection.mining import ImageEmbedder, MiningConfig, mine_candidates
from visionforge.tasks.object_detection.mining.index import EmbeddingIndex


class TestEmbedder(ImageEmbedder):
    __test__ = False

    @property
    def model_id(self):
        return "test/rgb"

    def embed(self, images):
        result = []
        for image in images:
            pixels = list(image.get_flattened_data() if hasattr(image, "get_flattened_data") else image.getdata())
            result.append([sum(p[i] for p in pixels) / len(pixels) + 1 for i in range(3)])
        return result


def create_noise(path, seed):
    randomizer = random.Random(seed)
    img = Image.new("RGB", (32, 32))
    img.putdata([(randomizer.randrange(256), randomizer.randrange(256), randomizer.randrange(256)) for _ in range(1024)])
    img.save(path)


def create_fixture(tmp_path):
    for name, seed in (("val.png", 4), ("train.png", 5), ("pool1.png", 7), ("pool2.png", 8)):
        create_noise(tmp_path / name, seed)
    shutil.copyfile(tmp_path / "val.png", tmp_path / "leak.png")
    shutil.copyfile(tmp_path / "pool1.png", tmp_path / "duplicate.png")
    gt = Annotation(class_id=0, bbox=BoundingBox(xmin=1, ymin=1, xmax=16, ymax=16))
    val = ImageSample(image_id="val", file_path="val.png", width=32, height=32, split="val", annotations=(gt,))
    train = ImageSample(image_id="train", file_path="train.png", width=32, height=32, split="train", annotations=(gt,))
    classes = (ClassDefinition(class_id=0, name="cat"),)
    dataset = DetectionDataset(dataset_id="dataset", name="reference", root_dir=str(tmp_path), source_format="canonical", classes=classes, samples=(train, val))
    predictions = PredictionResult(dataset_id="dataset", model_artifact_id="m", config=InferenceConfig(confidence_threshold=.001),
                                   images=(ImagePrediction(image_id="val", file_path="val.png", width=32, height=32),), inference_time_seconds=0)
    report = analyze_gaps(dataset, predictions)
    pool_samples = tuple(ImageSample(image_id=name, file_path=f"{name}.png", width=32, height=32, split="pool", is_labeled=False)
                         for name in ("pool1", "pool2", "duplicate", "leak"))
    pool_samples += (val,)
    pool = DetectionDataset(dataset_id="pool", name="pool", root_dir=str(tmp_path), source_format="canonical", classes=classes, samples=pool_samples)
    return dataset, pool, report


def test_mining_excludes_leakage_duplicates_and_keeps_provenance(tmp_path):
    dataset, pool, report = create_fixture(tmp_path)
    result = mine_candidates(dataset, pool, report, TestEmbedder(), MiningConfig(budget=3), tmp_path / "out")
    assert len(result.queries) == 1
    assert len(result.selected) == 2
    assert all(x.split == "pool" and x.requires_annotation_review and not x.is_labeled for x in result.selected)
    assert all(x.query_image_id == "val" and x.query_evidence for x in result.selected)
    excluded = {x.image_id: x for x in result.excluded}
    assert excluded["leak"].reason == "exact_duplicate"
    assert excluded["val"].reason == "protected_split"
    assert any(x.reason == "candidate_exact_duplicate" for x in result.excluded)
    assert (tmp_path / "out" / "mining_result.json").is_file()
    index, metadata = EmbeddingIndex.load(tmp_path / "out" / "candidate_embeddings.json")
    assert len(index.ids) == 2
    assert metadata["model_id"] == "test/rgb"
    with pytest.raises(FileExistsError):
        mine_candidates(dataset, pool, report, TestEmbedder(), output_dir=tmp_path / "out")


def test_object_crop_queries_and_index_validation(tmp_path):
    dataset, pool, report = create_fixture(tmp_path)
    result = mine_candidates(dataset, pool, report, TestEmbedder(), MiningConfig(query_mode="object", budget=1))
    assert result.queries[0].bbox == dataset.get_split("val")[0].annotations[0].bbox
    assert result.queries[0].query_id.endswith(":fn:0")
    assert len(result.selected) == 1
    with pytest.raises(ValueError, match="nonzero"):
        EmbeddingIndex(["x"], [[0, 0]])
    with pytest.raises(ValueError, match="dimensions"):
        EmbeddingIndex(["x"], [[1, 0]]).search([1, 2, 3])


def test_mining_requires_reference_split_and_matching_gap(tmp_path):
    dataset, pool, report = create_fixture(tmp_path)
    with pytest.raises(ValueError, match="does not belong"):
        mine_candidates(dataset, pool, report.model_copy(update={"dataset_id": "other"}), TestEmbedder())
    no_heldout = dataset.model_copy(update={"samples": dataset.get_split("train")})
    # Directly validate the fail-closed reference check independently of query construction.
    from visionforge.tasks.object_detection.mining.selector import filter_protected
    with pytest.raises(ValueError, match="validation or test"):
        filter_protected(pool, (no_heldout,), 2)


def test_near_duplicate_against_validation_is_excluded(tmp_path):
    from visionforge.tasks.object_detection.mining.selector import filter_protected
    dataset, pool, _ = create_fixture(tmp_path)
    with Image.open(tmp_path / "val.png") as source:
        # A monotonic contrast change preserves dHash while changing file and pixels.
        source.point(lambda value: value // 2 + 32).save(tmp_path / "near.png")
    near = ImageSample(image_id="near", file_path="near.png", width=32, height=32, split="pool", is_labeled=False)
    pool = pool.model_copy(update={"samples": pool.samples + (near,)})
    eligible, _, excluded = filter_protected(pool, (dataset,), 2)
    assert "near" not in {sample.image_id for sample in eligible}
    assert next(item for item in excluded if item.image_id == "near").reason == "possible_near_duplicate"


def test_empty_and_invalid_embedding_results_are_rejected(tmp_path):
    dataset, pool, report = create_fixture(tmp_path)

    class BadEmbedder(TestEmbedder):
        def embed(self, images):
            return []

    with pytest.raises(ValueError, match="wrong query count"):
        mine_candidates(dataset, pool, report, BadEmbedder())
