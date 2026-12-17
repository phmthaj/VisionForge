import json

import pytest

from visionforge.tasks.object_detection.analysis import GapAnalysisConfig, KPIConfig, analyze_gaps
from visionforge.tasks.object_detection.analysis.gap_analyzer import _ap50
from visionforge.tasks.object_detection.analysis.schemas import BoxGap
from visionforge.tasks.object_detection.data.schemas import Annotation, BoundingBox, ClassDefinition, DetectionDataset, ImageSample
from visionforge.tasks.object_detection.models.schemas import DetectionPrediction, ImagePrediction, InferenceConfig, PredictionResult


def fixture_data():
    box = BoundingBox(xmin=0, ymin=0, xmax=10, ymax=10)
    samples = (
        ImageSample(image_id="a", file_path="a.jpg", width=20, height=20, split="val",
                    annotations=(Annotation(class_id=0, bbox=box),)),
        ImageSample(image_id="b", file_path="b.jpg", width=20, height=20, split="val"),
    )
    dataset = DetectionDataset(dataset_id="d", name="d", root_dir=".", source_format="canonical",
                               classes=(ClassDefinition(class_id=0, name="cat"),), samples=samples)
    det = lambda score: DetectionPrediction(class_id=0, bbox=box, confidence=score)
    images = (
        ImagePrediction(image_id="a", file_path="a.jpg", width=20, height=20,
                        predictions=(det(.9), det(.8))),
        ImagePrediction(image_id="b", file_path="b.jpg", width=20, height=20,
                        predictions=(det(.7),)),
    )
    predictions = PredictionResult(model_artifact_id="m", dataset_id="d",
                                   config=InferenceConfig(confidence_threshold=.001), images=images,
                                   inference_time_seconds=0)
    return dataset, predictions


def test_matching_ap_and_background_weak_image(tmp_path):
    dataset, predictions = fixture_data()
    report = analyze_gaps(dataset, predictions, output_dir=tmp_path / "results")
    assert (report.tp, report.fp, report.fn) == (1, 2, 0)
    assert [x.outcome for x in report.box_gaps] == ["tp", "fp", "fp"]
    assert report.classes[0].ap50 == pytest.approx(1.0)
    assert report.image_metrics[0].ap50 == pytest.approx(1.0)
    assert report.image_metrics[1].ap50 is None
    assert report.image_metrics[1].weak
    assert len(json.loads((tmp_path / "results" / "weak_images.json").read_text())) == 1
    with pytest.raises(FileExistsError):
        analyze_gaps(dataset, predictions, output_dir=tmp_path / "results")


def test_ap_uses_low_confidence_but_operating_counts_do_not():
    dataset, predictions = fixture_data()
    images = list(predictions.images)
    images[0] = images[0].model_copy(update={"predictions": (images[0].predictions[0].model_copy(update={"confidence": .1}),)})
    images[1] = images[1].model_copy(update={"predictions": ()})
    predictions = predictions.model_copy(update={"images": tuple(images)})
    report = analyze_gaps(dataset, predictions)
    assert (report.tp, report.fp, report.fn) == (0, 0, 1)
    assert report.image_metrics[0].ap50 == pytest.approx(1)
    assert not report.image_metrics[0].weak


def test_validation_and_class_kpi():
    dataset, predictions = fixture_data()
    with pytest.raises(ValueError, match="image IDs"):
        analyze_gaps(dataset, predictions.model_copy(update={"images": predictions.images[:1]}))
    with pytest.raises(ValueError, match="unknown class"):
        analyze_gaps(dataset, predictions, GapAnalysisConfig(kpi=KPIConfig(per_class_ap50={4: .9})))
    with pytest.raises(ValueError, match="below the stored"):
        analyze_gaps(dataset, predictions, GapAnalysisConfig(confidence_threshold=.0001))
    with pytest.raises(ValueError):
        KPIConfig(per_class_ap50={0: 1.1})


def test_ap50_matches_coco_recall_grid_at_seventy_percent():
    detections = [BoxGap(image_id="a", class_id=0, class_name="cat", outcome="tp",
                         confidence=0.9 - i * 0.01) for i in range(7)]
    assert _ap50(detections, 10) == pytest.approx(70 / 101)


def test_rejects_duplicate_images_even_if_schema_was_bypassed():
    dataset, predictions = fixture_data()
    duplicate = predictions.model_copy(update={"images": predictions.images + (predictions.images[0],)})
    with pytest.raises(ValueError, match="Duplicate prediction image IDs"):
        analyze_gaps(dataset, duplicate)


def test_ap_floor_rejects_high_threshold_and_accepts_explicit_limit():
    dataset, predictions = fixture_data()
    predictions = predictions.model_copy(update={"config": predictions.config.model_copy(update={"confidence_threshold": .01})})
    with pytest.raises(ValueError, match="AP50 requires stored predictions"):
        analyze_gaps(dataset, predictions)
    assert analyze_gaps(dataset, predictions, GapAnalysisConfig(max_ap_confidence_floor=.01)).num_images == 2
    with pytest.raises(ValueError):
        GapAnalysisConfig(max_ap_confidence_floor=.25)


def test_precision_recall_kpi_and_ranked_weak_images(tmp_path):
    dataset, predictions = fixture_data()
    config = GapAnalysisConfig(kpi=KPIConfig(default_precision=.8, default_recall=.8,
                                             per_class_precision={0: .9}))
    report = analyze_gaps(dataset, predictions, config, tmp_path / "ranked")
    first = report.image_metrics[0]
    assert first.classes[0].precision == .5
    assert first.classes[0].kpi_precision == .9
    assert first.classes[0].meets_precision_kpi is False
    assert first.classes[0].meets_recall_kpi is True
    assert first.weak_score == pytest.approx(.4)
    ranking = json.loads((tmp_path / "ranked" / "weak_images.json").read_text())
    assert [item["image_id"] for item in ranking] == ["b", "a"]
    assert ranking[0]["weak_score"] == 1.0
