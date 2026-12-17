
"""
VisionForge - Object Detection Model Schemas
============================================

Purpose
-------
Define standardized input and output contracts for
object detection model services.

Responsibilities
----------------
1. Describe supported model architectures.
2. Define model capabilities and backend requirements.
3. Standardize training configurations.
4. Standardize inference configurations.
5. Represent trained model artifacts.
6. Represent canonical model predictions.
7. Standardize evaluation metrics.
8. Define model deployment export configurations.

Design principles
-----------------
- Backend-independent schemas.
- Structured and serializable outputs.
- Explicit configuration validation.
- Canonical prediction coordinates.
- Reusable contracts for future agent tools.

This module contains data definitions only.
It does not perform training or inference.
"""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

# Reuse the canonical bounding box representation
# defined in the Data Services layer.
from ..data.schemas import BoundingBox


# ==========================================================
# 1. Common Types
# ==========================================================

DatasetFormat = Literal[
    "yolo",
    "coco",
    "voc",
    "canonical",
]

ModelOperation = Literal[
    "train",
    "predict",
    "evaluate",
    "export",
]

OptimizerName = Literal[
    "auto",
    "SGD",
    "Adam",
    "AdamW",
]

EvaluationSplit = Literal[
    "train",
    "val",
    "test",
]

DeploymentFormat = Literal[
    "onnx",
    "torchscript",
    "tensorrt",
]


# ==========================================================
# 2. Base Schema
# ==========================================================

class ModelSchema(BaseModel):
    """
    Common configuration for all model service schemas.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )


# ==========================================================
# 3. Model Capabilities
# ==========================================================

class ModelCapabilities(ModelSchema):
    """
    Describe operations supported by a model adapter.

    Capabilities must reflect actual implementation
    support rather than theoretical model capabilities.
    """

    supported_operations: tuple[
        ModelOperation, ...
    ] = (
        "train",
        "predict",
        "evaluate",
    )

    supported_export_formats: tuple[
        DeploymentFormat, ...
    ] = ()

    supports_pretrained_weights: bool = True

    supports_mixed_precision: bool = True

    supports_resume_training: bool = False

    supports_multi_gpu: bool = False

    supports_open_vocabulary: bool = False

    @model_validator(mode="after")
    def validate_export_capability(self):

        if (
            self.supported_export_formats
            and "export" not in self.supported_operations
        ):
            raise ValueError(
                "Export formats require export capability"
            )

        return self


# ==========================================================
# 4. Model Specification
# ==========================================================

class ModelSpec(ModelSchema):
    """
    Describe a registered object detection model.

    ModelSpec represents model metadata, not a loaded
    PyTorch model or a trained model instance.
    """

    model_id: str = Field(min_length=1)

    display_name: str = Field(min_length=1)

    architecture: str = Field(min_length=1)

    backend: str = Field(min_length=1)

    task: Literal[
        "object_detection"
    ] = "object_detection"

    description: str = ""

    pretrained_weights: str | None = None

    # Dataset format required by the training backend.
    dataset_format: DatasetFormat

    default_image_size: int = Field(
        default=640,
        gt=0,
    )

    # Optional model parameter count.
    # None means that the information is unavailable.
    parameter_count: int | None = Field(
        default=None,
        gt=0,
    )

    capabilities: ModelCapabilities = Field(
        default_factory=ModelCapabilities
    )


# ==========================================================
# 5. Training Configuration
# ==========================================================

class TrainingConfig(ModelSchema):
    """
    Backend-independent training configuration.

    Model adapters translate these common parameters
    into backend-specific training arguments.

    Backend-specific parameters should be explicitly
    validated by the corresponding model adapter.
    """

    epochs: int = Field(
        default=30,
        ge=1,
    )

    batch_size: int = Field(
        default=8,
        ge=1,
    )

    image_size: int = Field(
        default=640,
        gt=0,
    )

    learning_rate: float = Field(
        default=0.001,
        gt=0,
    )

    weight_decay: float = Field(
        default=0.0005,
        ge=0,
    )

    optimizer: OptimizerName = "auto"

    patience: int = Field(
        default=10,
        ge=0,
    )

    workers: int = Field(
        default=4,
        ge=0,
    )

    # Examples:
    # "auto", "cpu", "cuda:0", "cuda:1"
    device: str = Field(
        default="auto",
        min_length=1,
    )

    seed: int = Field(
        default=42,
        ge=0,
    )

    mixed_precision: bool = True

    deterministic: bool = True

    use_pretrained_weights: bool = True

    # Initialize a new training run from an existing
    # checkpoint, for example during DEFT refinement.
    #
    # This is not necessarily a full optimizer-state
    # resume operation.
    initial_checkpoint: str | None = None

    @model_validator(mode="after")
    def validate_initialization(self):

        if (
            self.initial_checkpoint is not None
            and self.use_pretrained_weights
        ):
            raise ValueError(
                "Choose either registered pretrained "
                "weights or an explicit checkpoint"
            )

        return self


# ==========================================================
# 6. Inference Configuration
# ==========================================================

class InferenceConfig(ModelSchema):
    """
    Configure object detection inference.

    Confidence and NMS thresholds are separate
    from evaluation IoU thresholds.
    """

    image_size: int = Field(
        default=640,
        gt=0,
    )

    batch_size: int = Field(
        default=8,
        ge=1,
    )

    confidence_threshold: float = Field(
        default=0.25,
        ge=0,
        le=1,
    )

    nms_iou_threshold: float = Field(
        default=0.7,
        gt=0,
        le=1,
    )

    max_detections: int = Field(
        default=300,
        ge=1,
    )

    device: str = Field(
        default="auto",
        min_length=1,
    )

    mixed_precision: bool = False


# ==========================================================
# 7. Evaluation Configuration
# ==========================================================

class EvaluationConfig(ModelSchema):
    """
    Configure model evaluation.

    A low prediction confidence threshold is used
    by default to retain detections across a wide
    range of confidence scores for AP computation.

    Operating-point precision and recall use a
    separate confidence threshold.
    """

    split: EvaluationSplit = "val"

    image_size: int = Field(
        default=640,
        gt=0,
    )

    batch_size: int = Field(
        default=8,
        ge=1,
    )

    prediction_confidence_threshold: float = Field(
        default=0.001,
        ge=0,
        le=1,
    )

    operating_confidence_threshold: float = Field(
        default=0.25,
        ge=0,
        le=1,
    )

    operating_iou_threshold: float = Field(
        default=0.5,
        gt=0,
        le=1,
    )

    nms_iou_threshold: float = Field(
        default=0.7,
        gt=0,
        le=1,
    )

    max_detections: int = Field(
        default=300,
        ge=1,
    )

    device: str = Field(
        default="auto",
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_confidence_thresholds(self):

        if (
            self.prediction_confidence_threshold
            > self.operating_confidence_threshold
        ):
            raise ValueError(
                "Prediction confidence threshold must "
                "not exceed the operating threshold"
            )

        return self


# ==========================================================
# 8. Model Artifact
# ==========================================================

class ModelArtifact(ModelSchema):
    """
    Reference a trained model checkpoint.

    The checkpoint itself is stored on disk.
    This schema contains metadata and provenance.
    """

    artifact_id: str = Field(min_length=1)

    model_id: str = Field(min_length=1)

    experiment_id: str = Field(min_length=1)

    dataset_id: str = Field(min_length=1)

    checkpoint_path: str = Field(min_length=1)

    backend: str = Field(min_length=1)

    # Model output class ID -> canonical class ID.
    reverse_class_mapping: dict[int, int]

    # Canonical class ID -> class name.
    class_names: dict[int, str]

    training_image_size: int = Field(gt=0)

    parent_artifact_id: str | None = None

    @model_validator(mode="after")
    def validate_class_mapping(self):

        expected_ids = set(
            range(len(self.reverse_class_mapping))
        )

        if set(self.reverse_class_mapping) != expected_ids:
            raise ValueError(
                "Model class IDs must be contiguous"
            )

        canonical_ids = list(
            self.reverse_class_mapping.values()
        )

        if len(set(canonical_ids)) != len(canonical_ids):
            raise ValueError(
                "Class mapping must be one-to-one"
            )

        if set(canonical_ids) != set(self.class_names):
            raise ValueError(
                "Class mapping and class names disagree"
            )

        if not canonical_ids:
            raise ValueError(
                "Model artifact must define classes"
            )

        return self


# ==========================================================
# 9. Training Metrics
# ==========================================================

class EpochMetrics(ModelSchema):
    """
    Record metrics from a completed training epoch.

    Optional fields allow different training backends
    to expose different loss components.
    """

    epoch: int = Field(ge=1)

    train_loss: float | None = None

    box_loss: float | None = None

    classification_loss: float | None = None

    validation_loss: float | None = None

    learning_rate: float | None = Field(
        default=None,
        ge=0,
    )

    map50: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    map50_95: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


# ==========================================================
# 10. Training Result
# ==========================================================

class TrainingResult(ModelSchema):
    """
    Structured result of a successful training run.

    Failed training operations raise exceptions.
    Job failure states will be handled separately
    by the future Execution Platform.
    """

    status: Literal["success"] = "success"

    experiment_id: str

    model_id: str

    dataset_id: str

    config: TrainingConfig

    best_model: ModelArtifact

    last_checkpoint_path: str | None = None

    output_dir: str

    metrics_path: str | None = None

    completed_epochs: int = Field(ge=1)

    best_epoch: int | None = Field(
        default=None,
        ge=1,
    )

    training_time_seconds: float = Field(ge=0)

    peak_gpu_memory_mb: float | None = Field(
        default=None,
        ge=0,
    )

    epoch_history: tuple[EpochMetrics, ...] = ()

    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_result(self):

        if self.completed_epochs > self.config.epochs:
            raise ValueError(
                "Completed epochs exceed requested epochs"
            )

        if (
            self.best_epoch is not None
            and self.best_epoch > self.completed_epochs
        ):
            raise ValueError(
                "Best epoch exceeds completed epochs"
            )

        if (
            self.best_model.model_id != self.model_id
            or self.best_model.dataset_id != self.dataset_id
            or self.best_model.experiment_id
            != self.experiment_id
        ):
            raise ValueError(
                "Model artifact provenance mismatch"
            )

        return self

    def to_summary(self) -> dict:
        """
        Return a compact agent-facing observation.

        Detailed epoch histories are stored separately
        to avoid unnecessary agent context usage.
        """

        return self.model_dump(
            mode="json",
            exclude={"epoch_history"},
        )


# ==========================================================
# 11. Canonical Detection Prediction
# ==========================================================

class DetectionPrediction(ModelSchema):
    """
    Represent one predicted object.

    Class identifiers refer to canonical dataset
    classes, not backend-specific class identifiers.

    Bounding boxes use absolute XYXY coordinates
    in the original image coordinate system.
    """

    class_id: int = Field(ge=0)

    bbox: BoundingBox

    confidence: float = Field(
        ge=0,
        le=1,
    )


# ==========================================================
# 12. Image Prediction
# ==========================================================

class ImagePrediction(ModelSchema):
    """
    Store all predictions associated with one image.
    """

    image_id: str = Field(min_length=1)

    file_path: str = Field(min_length=1)

    width: int = Field(gt=0)

    height: int = Field(gt=0)

    predictions: tuple[
        DetectionPrediction, ...
    ] = ()

    inference_time_ms: float | None = Field(
        default=None,
        ge=0,
    )

    dropped_degenerate_predictions: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_prediction_bounds(self):

        for prediction in self.predictions:

            bbox = prediction.bbox

            if (
                bbox.xmax > self.width
                or bbox.ymax > self.height
            ):
                raise ValueError(
                    "Prediction exceeds image boundaries"
                )

        return self

    @property
    def num_predictions(self) -> int:

        return len(self.predictions)


# ==========================================================
# 13. Prediction Result
# ==========================================================

class PredictionResult(ModelSchema):
    """
    Store canonical predictions for a collection of
    images generated by one model artifact.
    """

    status: Literal["success"] = "success"

    model_artifact_id: str

    dataset_id: str

    config: InferenceConfig

    images: tuple[ImagePrediction, ...]

    inference_time_seconds: float = Field(ge=0)

    predictions_path: str | None = None

    @model_validator(mode="after")
    def validate_unique_images(self):

        image_ids = [
            image.image_id
            for image in self.images
        ]

        if len(image_ids) != len(set(image_ids)):
            raise ValueError(
                "Duplicate prediction image identifiers"
            )

        return self

    @property
    def num_images(self) -> int:

        return len(self.images)

    @property
    def num_predictions(self) -> int:

        return sum(
            image.num_predictions
            for image in self.images
        )

    @property
    def dropped_degenerate_predictions(self) -> int:
        return sum(image.dropped_degenerate_predictions for image in self.images)

    def to_summary(self) -> dict:
        """
        Avoid returning all individual predictions
        to the agent.
        """

        return {
            "status": self.status,
            "model_artifact_id": self.model_artifact_id,
            "dataset_id": self.dataset_id,
            "num_images": self.num_images,
            "num_predictions": self.num_predictions,
            "dropped_degenerate_predictions": self.dropped_degenerate_predictions,
            "inference_time_seconds": (
                self.inference_time_seconds
            ),
            "predictions_path": self.predictions_path,
        }


# ==========================================================
# 14. Detection Evaluation Metrics
# ==========================================================

class DetectionMetrics(ModelSchema):
    """
    Standard object detection metrics.

    All metric values use the [0, 1] scale.

    None means that the metric was not computed
    or is undefined for the evaluated data.
    """

    map50: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    map75: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    map50_95: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    # Precision and recall at a documented
    # operating confidence and IoU threshold.
    precision: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    recall: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    f1: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    map_small: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    map_medium: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    map_large: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


# ==========================================================
# 15. Per-Class Evaluation Metrics
# ==========================================================

class ClassEvaluationMetrics(ModelSchema):
    """
    Evaluation statistics for one canonical class.
    """

    class_id: int = Field(ge=0)

    class_name: str

    ground_truth_count: int = Field(ge=0)

    prediction_count: int | None = Field(
        default=None,
        ge=0,
    )

    true_positives: int | None = Field(
        default=None,
        ge=0,
    )

    false_positives: int | None = Field(
        default=None,
        ge=0,
    )

    false_negatives: int | None = Field(
        default=None,
        ge=0,
    )

    metrics: DetectionMetrics


# ==========================================================
# 16. Evaluation Result
# ==========================================================

class EvaluationResult(ModelSchema):
    """
    Structured model evaluation output.

    Evaluator identity and metric protocol are
    recorded because different evaluators may
    implement different matching and AP conventions.
    """

    status: Literal["success"] = "success"

    model_artifact_id: str

    dataset_id: str

    config: EvaluationConfig

    evaluator_name: str

    evaluator_version: str | None = None

    metric_protocol: str

    metrics: DetectionMetrics

    per_class_metrics: tuple[
        ClassEvaluationMetrics, ...
    ] = ()

    evaluated_images: int = Field(ge=1)

    dropped_degenerate_predictions: int = Field(default=0, ge=0)

    evaluation_time_seconds: float = Field(ge=0)

    metrics_path: str | None = None

    predictions_path: str | None = None

    def to_summary(self) -> dict:
        """
        Return evaluation information for the agent.
        """

        return self.model_dump(mode="json")


# ==========================================================
# 17. Model Deployment Export Configuration
# ==========================================================

class ModelExportConfig(ModelSchema):
    """
    Configure trained model export for deployment.

    This is different from dataset export.
    """

    target_format: DeploymentFormat = "onnx"

    image_size: int = Field(
        default=640,
        gt=0,
    )

    batch_size: int = Field(
        default=1,
        ge=1,
    )

    dynamic_shapes: bool = False

    precision: Literal[
        "fp32",
        "fp16",
    ] = "fp32"

    opset_version: int = Field(
        default=17,
        ge=1,
    )

    device: str = "cpu"


# ==========================================================
# 18. Model Deployment Export Result
# ==========================================================

class ModelExportResult(ModelSchema):
    """
    Reference a successfully exported deployment model.
    """

    status: Literal["success"] = "success"

    source_artifact_id: str

    config: ModelExportConfig

    exported_model_path: str

    file_size_bytes: int = Field(gt=0)

    export_time_seconds: float = Field(ge=0)

    warnings: tuple[str, ...] = ()
