from types import SimpleNamespace

import pytest

from visionforge.tasks.object_detection.data.schemas import ImageSample
from visionforge.tasks.object_detection.models import ModelAdapterError, ModelArtifact, ModelRegistry, register_yolo_models


class Tensor:
    def __init__(self, data): self.data = data
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return self.data


def setup():
    registry = ModelRegistry(); register_yolo_models(registry)
    adapter = registry.get_adapter("yolo11n")
    sample = ImageSample(image_id="test", file_path="test.jpg", width=100, height=80)
    artifact = ModelArtifact(artifact_id="m", model_id="yolo11n", experiment_id="e", dataset_id="d",
                             checkpoint_path="checkpoint.pt", backend="ultralytics", reverse_class_mapping={0: 0},
                             class_names={0: "person"}, training_image_size=320)
    return adapter, sample, artifact


def backend(coords, cls, scores):
    return SimpleNamespace(orig_shape=(80,100), speed={}, boxes=SimpleNamespace(xyxy=Tensor(coords), cls=Tensor(cls), conf=Tensor(scores)))


def test_drops_and_counts_zero_area_boxes_but_preserves_valid(caplog):
    adapter, sample, artifact = setup()
    result = adapter._convert_image_prediction(backend([[10,10,30,30],[100,2,110,5],[2,4,2,7]], [0,0,0], [.9,.5,.4]), sample, artifact)
    assert len(result.predictions) == 1
    assert result.dropped_degenerate_predictions == 2
    assert "Dropped 2" in caplog.text


@pytest.mark.parametrize("coords,classes,scores", [
    ([[30,10,20,30]], [0], [.9]),
    ([[0,0,10,10]], [0], [float('nan')]),
    ([[100,0,100,10]], [0], [2.0]),
])
def test_malformed_backend_output_still_fails(coords, classes, scores):
    adapter, sample, artifact = setup()
    with pytest.raises(ModelAdapterError):
        adapter._convert_image_prediction(backend(coords, classes, scores), sample, artifact)
