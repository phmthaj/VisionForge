"""
VisionForge - Object Detection Model Services

Public interfaces for model specifications,
training, prediction, evaluation, and deployment.
"""

from .schemas import (
    ModelCapabilities,
    ModelSpec,
    TrainingConfig,
    InferenceConfig,
    EvaluationConfig,
    ModelArtifact,
    EpochMetrics,
    TrainingResult,
    DetectionPrediction,
    ImagePrediction,
    PredictionResult,
    DetectionMetrics,
    ClassEvaluationMetrics,
    EvaluationResult,
    ModelExportConfig,
    ModelExportResult,
)

from .base import (
    BaseModelAdapter,
    ModelAdapterError,
    UnsupportedOperationError,
    ModelCompatibilityError,
)

__all__ = [
    "ModelCapabilities",
    "ModelSpec",
    "TrainingConfig",
    "InferenceConfig",
    "EvaluationConfig",
    "ModelArtifact",
    "EpochMetrics",
    "TrainingResult",
    "DetectionPrediction",
    "ImagePrediction",
    "PredictionResult",
    "DetectionMetrics",
    "ClassEvaluationMetrics",
    "EvaluationResult",
    "ModelExportConfig",
    "ModelExportResult",
    "BaseModelAdapter",
    "ModelAdapterError",
    "UnsupportedOperationError",
    "ModelCompatibilityError",
]

# Model registry public interface.

from .registry import (
    AdapterFactory,
    RegisteredModel,
    ModelRegistry,
    ModelRegistryError,
    DuplicateModelError,
    ModelNotFoundError,
    InvalidAdapterError,
    default_registry,
)

__all__ += [
    "AdapterFactory",
    "RegisteredModel",
    "ModelRegistry",
    "ModelRegistryError",
    "DuplicateModelError",
    "ModelNotFoundError",
    "InvalidAdapterError",
    "default_registry",
]

# YOLO backend integration.

from .yolo import (
    YOLOAdapter,
    get_yolo_model_specs,
    register_yolo_models,
)

__all__ += [
    "YOLOAdapter",
    "get_yolo_model_specs",
    "register_yolo_models",
]

from .rtdetr import RTDETRAdapter, get_rtdetr_model_specs, register_rtdetr_models

__all__ += ["RTDETRAdapter", "get_rtdetr_model_specs", "register_rtdetr_models"]


def register_detection_models(registry: ModelRegistry) -> None:
    """Register all currently implemented detection model families."""
    register_yolo_models(registry)
    register_rtdetr_models(registry)


__all__ += ["register_detection_models"]
