from unittest.mock import patch

import pytest

from visionforge.tasks.object_detection.models import (
    ModelCompatibilityError,
    ModelRegistry,
    RTDETRAdapter,
    TrainingConfig,
    register_detection_models,
)


def test_registry_exposes_independent_implemented_families():
    registry = ModelRegistry()
    register_detection_models(registry)
    adapter = registry.get_adapter("rtdetr-l")
    assert isinstance(adapter, RTDETRAdapter)
    assert adapter.spec.pretrained_weights == "rtdetr-l.pt"
    assert adapter.spec.dataset_format == "yolo"
    assert all(adapter.supports(op) for op in ("train", "predict", "evaluate"))
    assert registry.get_adapter("yolo11n").spec.architecture == "YOLO11"
    with pytest.raises(ModelCompatibilityError):
        RTDETRAdapter(registry.get_spec("yolo11n"))


def test_rtdetr_backend_receives_no_task_argument():
    pytest.importorskip("ultralytics")
    registry = ModelRegistry()
    register_detection_models(registry)
    adapter = registry.get_adapter("rtdetr-l")
    with patch("ultralytics.RTDETR") as model:
        _, factory = adapter._load_backend()
        adapter._initialize_training_model(TrainingConfig(), factory)
        model.assert_called_once_with("rtdetr-l.pt")
