import json
import runpy
from pathlib import Path

import pytest
from PIL import Image

from visionforge.tasks.object_detection.data.schemas import Annotation, BoundingBox, DetectionDataset
from visionforge.tasks.object_detection.data import export_dataset, load_dataset
from visionforge.tasks.object_detection.mining import MiningConfig, mine_candidates
from visionforge.tasks.object_detection.mining.selector import fingerprint
from visionforge.tasks.object_detection.refinement import AnnotationReview, AugmentationConfig, RefinementConfig, propose_annotations, refine_dataset
from visionforge.tasks.object_detection.refinement.augmentation import augment
from visionforge.tasks.object_detection.models.schemas import DetectionPrediction, ImagePrediction, InferenceConfig, PredictionResult


def setup_mining(tmp_path):
    helpers = runpy.run_path(str(Path(__file__).with_name("test_data_mining.py")))
    dataset, pool, gap = helpers["create_fixture"](tmp_path)
    mining = mine_candidates(dataset, pool, gap, helpers["TestEmbedder"](), MiningConfig(budget=2))
    samples = {s.image_id: s for s in pool.samples}
    annotation = Annotation(class_id=0, bbox=BoundingBox(xmin=2, ymin=3, xmax=12, ymax=13))
    reviews = tuple(AnnotationReview(image_id=c.image_id, image_sha256=fingerprint(pool.root_dir, samples[c.image_id]).sha256,
                                     reviewer="reviewer", verdict="approved", annotations=(annotation,))
                    for c in mining.selected)
    return dataset, pool, mining, reviews


def test_creates_reviewed_version_and_preserves_eval(tmp_path):
    dataset, pool, mining, reviews = setup_mining(tmp_path)
    config = RefinementConfig(dataset_id="v2", augmentation=AugmentationConfig(
        operations=("horizontal_flip",), target_class_ids=(0,), max_augmented_images=1))
    result = refine_dataset(dataset, pool, mining, reviews, config, tmp_path / "v2")
    version = DetectionDataset.model_validate_json(Path(result.canonical_path).read_text())
    assert result.added_images == 2 and result.augmented_images == 1
    assert result.class_counts_before == {0: 1} and result.class_counts_after == {0: 4}
    assert len(version.get_split("train")) == 4
    old_val, new_val = dataset.get_split("val")[0], version.get_split("val")[0]
    assert old_val.image_id == new_val.image_id and old_val.annotations == new_val.annotations
    assert fingerprint(dataset.root_dir, old_val).sha256 == fingerprint(version.root_dir, new_val).sha256
    assert json.loads(Path(result.manifest_path).read_text())["config"]["dataset_id"] == "v2"
    exported = export_dataset(version, tmp_path / "yolo_export", "yolo")
    reloaded = load_dataset(exported.config_path)
    assert len(reloaded.get_split("train")) == 4
    assert len(reloaded.get_split("val")) == 1


def test_flip_changes_coordinates_and_preserves_class():
    ann = Annotation(class_id=3, bbox=BoundingBox(xmin=2, ymin=3, xmax=7, ymax=9))
    _, boxes = augment(Image.new("RGB", (20, 10)), (ann,), "horizontal_flip", AugmentationConfig())
    assert boxes[0].bbox == BoundingBox(xmin=13, ymin=3, xmax=18, ymax=9)
    assert boxes[0].class_id == 3


def test_scale_down_tracks_box_geometry():
    ann = Annotation(class_id=0, bbox=BoundingBox(xmin=2, ymin=2, xmax=10, ymax=8))
    transformed, boxes = augment(Image.new("RGB", (20, 10)), (ann,), "scale_down", AugmentationConfig(scale_factor=.5))
    assert transformed.size == (20, 10)
    assert boxes[0].bbox == BoundingBox(xmin=6, ymin=3, xmax=10, ymax=6)


def test_requires_review_and_rejects_changed_or_unlabeled_candidates(tmp_path):
    dataset, pool, mining, reviews = setup_mining(tmp_path)
    config = RefinementConfig(dataset_id="v2")
    with pytest.raises(ValueError, match="exactly one review"):
        refine_dataset(dataset, pool, mining, reviews[:1], config, tmp_path / "v2")
    with pytest.raises(ValueError, match="changed since review"):
        refine_dataset(dataset, pool, mining, (reviews[0].model_copy(update={"image_sha256": "0" * 64}), *reviews[1:]), config, tmp_path / "v2")
    assert not (tmp_path / "v2").exists()
    with pytest.raises(ValueError, match="confirmed_background"):
        AnnotationReview(image_id="x", image_sha256="0" * 64, reviewer="a", verdict="approved")


def test_rechecks_mining_leakage_and_preserves_original(tmp_path):
    dataset, pool, mining, reviews = setup_mining(tmp_path)
    candidate = mining.selected[0]
    source = tmp_path / candidate.file_path
    source.write_bytes((tmp_path / "val.png").read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        refine_dataset(dataset, pool, mining, reviews, RefinementConfig(dataset_id="v2"), tmp_path / "v2")
    assert not (tmp_path / "v2").exists()
    assert (tmp_path / "val.png").exists()


def test_balancing_target_bounds_and_proposal_requires_review(tmp_path):
    dataset, pool, mining, reviews = setup_mining(tmp_path)
    samples = {s.image_id: s for s in pool.samples}
    pred = tuple(ImagePrediction(image_id=c.image_id, file_path=c.file_path, width=32, height=32,
                                 predictions=(DetectionPrediction(class_id=0, bbox=BoundingBox(xmin=1, ymin=1, xmax=8, ymax=8), confidence=.9),))
                 for c in mining.selected)
    predictions = PredictionResult(dataset_id=pool.dataset_id, model_artifact_id="m", images=pred,
                                   config=InferenceConfig(confidence_threshold=.001), inference_time_seconds=0)
    proposals = propose_annotations(pool, mining, predictions)
    assert len(proposals) == 2 and all(x["status"] == "requires_review" for x in proposals)
    result = refine_dataset(dataset, pool, mining, reviews, RefinementConfig(dataset_id="v2", augmentation=AugmentationConfig(
        operations=("brightness", "contrast"), target_min_class_counts={0: 4}, max_augmented_images=10)), tmp_path / "version")
    assert result.augmented_images == 1
    assert result.class_counts_after[0] == 4
