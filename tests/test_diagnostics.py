import pytest
from PIL import Image

from visionforge.tasks.object_detection.analysis import DiagnosticConfig, SemanticHypothesis, analyze_diagnostics
from visionforge.tasks.object_detection.analysis.confusion_analyzer import analyze_confusion
from visionforge.tasks.object_detection.analysis.error_taxonomy import diagnose_image
from visionforge.tasks.object_detection.analysis.matcher import match_image
from visionforge.tasks.object_detection.data.schemas import Annotation, BoundingBox, ClassDefinition, DetectionDataset, ImageSample
from visionforge.tasks.object_detection.models.schemas import DetectionPrediction, ImagePrediction, InferenceConfig, PredictionResult


def box(x1, y1, x2, y2):
    return BoundingBox(xmin=x1, ymin=y1, xmax=x2, ymax=y2)


def detection(class_id, bbox, score=.9):
    return DetectionPrediction(class_id=class_id, bbox=bbox, confidence=score)


@pytest.mark.parametrize("predictions,expected", [
    ((detection(0, box(5, 0, 15, 10)),), {"localization"}),
    ((detection(1, box(0, 0, 10, 10)),), {"classification"}),
    ((detection(1, box(5, 0, 15, 10)),), {"combined"}),
    ((detection(0, box(15, 15, 20, 20)),), {"background", "missed_detection"}),
    ((detection(0, box(0, 0, 10, 10), .1),), {"low_confidence", "missed_detection"}),
    ((detection(0, box(0, 0, 10, 10), .9), detection(0, box(0, 0, 10, 10), .8)), {"duplicate"}),
    ((), {"missed_detection"}),
])
def test_taxonomy(predictions, expected):
    sample = ImageSample(image_id="a", file_path="a", width=20, height=20, split="val",
                         annotations=(Annotation(class_id=0, bbox=box(0, 0, 10, 10)),))
    image = ImagePrediction(image_id="a", file_path="a", width=20, height=20, predictions=predictions)
    gaps = match_image(sample, image, {0: "cat", 1: "dog"}, .25, .5)
    result = diagnose_image(sample, image, gaps, .25, .5, .1)
    assert {r.error_type for r in result} == expected
    assert all(r.overlapping_diagnosis for r in result if r.error_type == "low_confidence")
    assert all("not proof" in r.explanation for r in result if r.error_type == "background")


def test_confusion_and_size_quality_and_semantic(tmp_path):
    Image.new("RGB", (64, 64), (20, 20, 20)).save(tmp_path / "x.png")
    sample = ImageSample(image_id="x", file_path="x.png", width=64, height=64, split="val",
                         annotations=(Annotation(class_id=0, bbox=box(0, 0, 32, 32)),))
    image = ImagePrediction(image_id="x", file_path="x.png", width=64, height=64,
                            predictions=(detection(1, box(0, 0, 32, 32)),))
    dataset = DetectionDataset(dataset_id="d", name="d", root_dir=str(tmp_path), source_format="canonical",
                               classes=(ClassDefinition(class_id=0, name="cat"), ClassDefinition(class_id=1, name="dog")),
                               samples=(sample,))
    predictions = PredictionResult(model_artifact_id="m", dataset_id="d", config=InferenceConfig(confidence_threshold=.001),
                                   images=(image,), inference_time_seconds=0)

    class Backend:
        def analyze(self, sample, diagnoses):
            return (SemanticHypothesis(image_id=sample.image_id, semantic_tags=("low_light",), description="Hypothesis"),)

    report = analyze_diagnostics(dataset, predictions, output_dir=tmp_path / "out", semantic_backend=Backend(),
                                 config=DiagnosticConfig(brightness_threshold=15, sharpness_threshold=50))
    assert report.error_counts["classification"] == 1
    assert report.confusion_matrix["matrix"][0][1] == 1
    assert report.size_analysis["absolute_pixels"]["medium"]["recall"] == 0
    assert report.image_quality["records"][0]["mean_luminance"] == 20
    assert report.image_quality["records"][0]["laplacian_variance"] == 0
    assert report.image_quality["groups"]["brightness"]["threshold"] == 15
    assert report.image_quality["groups"]["brightness"]["buckets"]["at_or_above"]["images"] == 1
    assert report.image_quality["groups"]["sharpness"]["threshold"] == 50
    assert report.semantic_status == "completed"
    assert report.semantic_hypotheses[0].semantic_tags == ("low_light",)
    assert (tmp_path / "out" / "diagnostic_report.json").is_file()
    with pytest.raises(ValueError, match="min_diagnostic_iou"):
        analyze_diagnostics(dataset, predictions, config=DiagnosticConfig(min_diagnostic_iou=.5))


def test_confusion_background_row_and_column():
    sample = ImageSample(image_id="a", file_path="a", width=20, height=20, split="val",
                         annotations=(Annotation(class_id=0, bbox=box(0, 0, 10, 10)),))
    image = ImagePrediction(image_id="a", file_path="a", width=20, height=20,
                            predictions=(detection(1, box(15, 15, 20, 20)),))
    matrix = analyze_confusion((sample,), {"a": image}, {0: "cat", 1: "dog"}, .25, .5)["matrix"]
    assert matrix[0][2] == 1
    assert matrix[2][1] == 1


def test_low_confidence_prediction_is_assigned_to_only_one_gt():
    annotation = Annotation(class_id=0, bbox=box(0, 0, 10, 10))
    sample = ImageSample(image_id="a", file_path="a", width=20, height=20, split="val",
                         annotations=(annotation, annotation))
    image = ImagePrediction(image_id="a", file_path="a", width=20, height=20,
                            predictions=(detection(0, box(0, 0, 10, 10), .1),))
    gaps = match_image(sample, image, {0: "cat"})
    result = diagnose_image(sample, image, gaps, .25, .5, .1)
    assert sum(d.error_type == "low_confidence" for d in result) == 1
    assert sum(d.error_type == "missed_detection" for d in result) == 2
