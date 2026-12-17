"""
VisionForge - YOLO Model Adapter
================================

Purpose
-------
Integrate Ultralytics YOLO models into the standardized
VisionForge object detection model interface.

Responsibilities
----------------
1. Initialize YOLO architectures and pretrained weights.
2. Translate standardized training configurations.
3. Execute supervised object detection training.
4. Collect checkpoints and training metrics.
5. Generate predictions for canonical dataset images.
6. Convert backend predictions into canonical format.
7. Delegate canonical predictions to the shared evaluator.
8. Register supported YOLO model variants.

Design principles
-----------------
- Reuse BaseModelAdapter validation.
- Keep backend-specific logic inside the adapter.
- Load heavy dependencies only when required.
- Preserve canonical class identifiers.
- Store reproducible experiment artifacts.
- Never fabricate missing training metrics.

Evaluation uses a shared backend-independent evaluator.
Deployment export remains a future development stage.
"""

import csv
import logging
import math
import time
import uuid

from pathlib import Path

from ..data.schemas import (
    BoundingBox,
    DetectionDataset,
    DatasetSplit,
)

from ..data.exporter import ExportReport

from .base import (
    BaseModelAdapter,
    ModelAdapterError,
    ModelCompatibilityError,
)

from .schemas import (
    ModelSpec,
    ModelCapabilities,
    ModelArtifact,
    TrainingConfig,
    TrainingResult,
    EpochMetrics,
    InferenceConfig,
    DetectionPrediction,
    ImagePrediction,
    PredictionResult,
    EvaluationConfig,
    EvaluationResult,
)

from .evaluator import DetectionEvaluator
from .registry import ModelRegistry


# ==========================================================
# 1. Backend Dependency Management
# ==========================================================

def _load_backend():
    """
    Import heavy dependencies only when training
    or inference is requested.

    Dataset processing and model discovery do not
    require importing PyTorch or Ultralytics.
    """

    try:

        import torch

        from ultralytics import YOLO

    except ImportError as exc:

        raise ModelAdapterError(
            "Ultralytics backend is unavailable. "
            "Install it using: "
            "pip install 'ultralytics>=8.3,<9'"
        ) from exc

    return torch, YOLO


# ==========================================================
# 2. Device Resolution
# ==========================================================

def _resolve_device(
    requested_device: str,
    torch,
) -> str:
    """
    Convert VisionForge device identifiers into
    Ultralytics-compatible device identifiers.

    Supported examples:
        auto   -> GPU 0 if available, otherwise CPU
        cpu    -> CPU
        cuda   -> GPU 0
        cuda:0 -> GPU 0
        cuda:1 -> GPU 1

    Multi-GPU training is intentionally not supported
    by this initial implementation.
    """

    device = requested_device.strip().lower()

    if device == "auto":

        return (
            "0"
            if torch.cuda.is_available()
            else "cpu"
        )

    if device == "cpu":

        return "cpu"

    if device == "cuda":

        device = "cuda:0"

    if device.startswith("cuda:"):

        device = device.split(":", 1)[1]

    if device.isdecimal():

        gpu_index = int(device)

        if not torch.cuda.is_available():

            raise ModelCompatibilityError(
                "CUDA was requested but is unavailable"
            )

        if gpu_index >= torch.cuda.device_count():

            raise ModelCompatibilityError(
                f"GPU index {gpu_index} is unavailable"
            )

        return str(gpu_index)

    raise ModelCompatibilityError(
        f"Unsupported device: {requested_device}"
    )


# ==========================================================
# 3. Artifact Directory Management
# ==========================================================

def _create_output_directory(
    output_dir: str | Path,
) -> Path:
    """
    Create a new experiment artifact directory.

    Existing directories are rejected to prevent
    accidental overwriting of previous experiments.
    """

    path = Path(output_dir).expanduser().resolve()

    path.mkdir(
        parents=True,
        exist_ok=False,
    )

    return path


def _write_model_json(
    model,
    output_path: Path,
) -> None:
    """
    Serialize a Pydantic model into a JSON artifact.
    """

    output_path.write_text(
        model.model_dump_json(indent=2),
        encoding="utf-8",
    )


# ==========================================================
# 4. Training Metric Parsing
# ==========================================================

def _optional_float(
    value: str | None,
) -> float | None:
    """
    Parse a finite numerical metric.

    Missing, invalid, NaN, or infinite values are
    represented as None rather than fabricated zeros.
    """

    if value is None:

        return None

    try:

        result = float(value)

    except (ValueError, TypeError):

        return None

    if not math.isfinite(result):

        return None

    return result


def _optional_metric(
    value: str | None,
) -> float | None:
    """
    Parse a metric that must belong to [0, 1].
    """

    result = _optional_float(value)

    if result is None:

        return None

    if not 0.0 <= result <= 1.0:

        return None

    return result


def _read_epoch_history(
    csv_path: Path,
) -> tuple[EpochMetrics, ...]:
    """
    Convert Ultralytics results.csv into standardized
    VisionForge epoch metrics.

    Backend column names are isolated in this helper
    to simplify future backend version updates.
    """

    if not csv_path.is_file():

        raise ModelAdapterError(
            f"Training metrics file not found: {csv_path}"
        )

    history = []

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for raw_row in reader:

            # Ultralytics CSV headers may contain spaces.
            row = {
                key.strip(): value
                for key, value in raw_row.items()
                if key is not None
            }

            epoch = _optional_float(
                row.get("epoch")
            )

            if (
                epoch is None
                or epoch < 1
                or not epoch.is_integer()
            ):

                raise ModelAdapterError(
                    "Invalid epoch in training metrics"
                )

            box_loss = _optional_float(
                row.get("train/box_loss")
            )

            cls_loss = _optional_float(
                row.get("train/cls_loss")
            )

            dfl_loss = _optional_float(
                row.get("train/dfl_loss")
            )

            # Only aggregate losses when all expected
            # YOLO detection loss components are present.
            train_loss = None

            if all(
                value is not None
                for value in (
                    box_loss,
                    cls_loss,
                    dfl_loss,
                )
            ):

                train_loss = (
                    box_loss
                    + cls_loss
                    + dfl_loss
                )

            history.append(
                EpochMetrics(
                    epoch=int(epoch),

                    train_loss=train_loss,

                    box_loss=box_loss,

                    classification_loss=cls_loss,

                    learning_rate=_optional_float(
                        row.get("lr/pg0")
                    ),

                    map50=_optional_metric(
                        row.get("metrics/mAP50(B)")
                    ),

                    map50_95=_optional_metric(
                        row.get("metrics/mAP50-95(B)")
                    ),
                )
            )

    if not history:

        raise ModelAdapterError(
            "Training metrics contain no completed epochs"
        )

    epochs = [
        item.epoch
        for item in history
    ]

    if epochs != list(
        range(1, len(history) + 1)
    ):

        raise ModelAdapterError(
            "Training epoch history is not contiguous"
        )

    return tuple(history)


# ==========================================================
# 5. YOLO Model Adapter
# ==========================================================

class YOLOAdapter(BaseModelAdapter):
    """
    Concrete model adapter for Ultralytics YOLO.

    The adapter translates VisionForge contracts into
    backend-specific operations and converts backend
    outputs into standardized artifacts.
    """

    architecture = "YOLO11"

    def __init__(
        self,
        spec: ModelSpec,
    ):

        super().__init__(spec)

        if spec.backend != "ultralytics":

            raise ModelCompatibilityError(
                "YOLOAdapter requires the "
                "Ultralytics backend"
            )

        if spec.dataset_format != "yolo":

            raise ModelCompatibilityError(
                "YOLOAdapter requires YOLO dataset format"
            )

        if spec.architecture != self.architecture:

            raise ModelCompatibilityError(
                f"This adapter requires {self.architecture}"
            )

        # Do not initialize a neural network here.
        #
        # The registry can create adapters without
        # allocating GPU memory or downloading weights.

    # ======================================================
    # 6. Model Initialization
    # ======================================================

    def _load_backend(self):
        return _load_backend()

    def _initialize_training_model(
        self,
        config: TrainingConfig,
        YOLO,
    ):
        """
        Initialize the model using one of three modes:

        1. Fine-tuning from an existing checkpoint.
        2. Fine-tuning from registered pretrained weights.
        3. Training from architecture configuration.
        """

        # Mode 1: Continue from an existing checkpoint.
        #
        # This initializes a new training experiment.
        # It does not resume the previous optimizer state.

        if config.initial_checkpoint is not None:

            return YOLO(
                config.initial_checkpoint,
                task="detect",
            )

        # Mode 2: Initialize pretrained weights.

        if config.use_pretrained_weights:

            return YOLO(
                self.spec.pretrained_weights,
                task="detect",
            )

        # Mode 3: Initialize random model weights.

        architecture_config = (
            f"{self.model_id}.yaml"
        )

        return YOLO(
            architecture_config,
            task="detect",
        )

    # ======================================================
    # 7. Training Configuration Translation
    # ======================================================

    @staticmethod
    def _build_training_arguments(
        dataset_export: ExportReport,
        config: TrainingConfig,
        output_dir: Path,
        device: str,
    ) -> dict:
        """
        Translate VisionForge TrainingConfig into
        Ultralytics training arguments.
        """

        return {
            # Dataset configuration generated by
            # the VisionForge Dataset Exporter.
            "data": str(
                Path(
                    dataset_export.config_path
                ).resolve()
            ),

            # Core training hyperparameters.
            "epochs": config.epochs,

            "batch": config.batch_size,

            "imgsz": config.image_size,

            "lr0": config.learning_rate,

            "weight_decay": config.weight_decay,

            "optimizer": config.optimizer,

            "patience": config.patience,

            # Runtime configuration.
            "device": device,

            "workers": config.workers,

            "seed": config.seed,

            "deterministic": config.deterministic,

            "amp": (
                config.mixed_precision
                and device != "cpu"
            ),

            # Weights have already been initialized.
            "pretrained": config.use_pretrained_weights,

            # Start a new experiment instead of resuming
            # an old optimizer and scheduler state.
            "resume": False,

            # Save training artifacts.
            "project": str(output_dir),

            "name": "backend",

            "exist_ok": False,

            "save": True,

            "val": True,

            "plots": False,

            "verbose": True,
        }

    # ======================================================
    # 8. Training
    # ======================================================

    def train(
        self,
        dataset: DetectionDataset,
        dataset_export: ExportReport | None,
        config: TrainingConfig,
        experiment_id: str,
        output_dir: str | Path,
    ) -> TrainingResult:
        """
        Execute a YOLO training experiment.

        Returns a standardized TrainingResult containing
        checkpoint references, configuration, metrics,
        and execution statistics.
        """

        # --------------------------------------------------
        # Step 1: Validate training prerequisites.
        # --------------------------------------------------

        self.validate_training_request(
            dataset=dataset,
            dataset_export=dataset_export,
            config=config,
        )

        if dataset_export is None:

            raise ModelCompatibilityError(
                "YOLO training requires an exported dataset"
            )

        if not experiment_id.strip():

            raise ValueError(
                "Experiment ID cannot be empty"
            )

        # Dropping ignored or crowd annotations may turn
        # real objects into unlabeled training targets.
        #
        # Reject such exports in this initial adapter.

        if dataset_export.dropped_annotations > 0:

            raise ModelCompatibilityError(
                "Training export contains dropped "
                "annotations. Resolve them explicitly "
                "before training."
            )

        # --------------------------------------------------
        # Step 2: Initialize backend and runtime.
        # --------------------------------------------------

        torch, YOLO = self._load_backend()

        device = _resolve_device(
            config.device,
            torch,
        )

        output_path = _create_output_directory(
            output_dir
        )

        warnings = []

        if (
            config.mixed_precision
            and device == "cpu"
        ):

            warnings.append(
                "Mixed precision was disabled on CPU"
            )

        if config.optimizer == "auto":

            warnings.append(
                "Ultralytics automatic optimizer selection "
                "may override the requested learning rate"
            )

        # Preserve the original requested configuration.

        _write_model_json(
            config,
            output_path / "training_config.json",
        )

        _write_model_json(
            self.spec,
            output_path / "model_spec.json",
        )

        _write_model_json(
            dataset_export,
            output_path / "dataset_export.json",
        )

        # --------------------------------------------------
        # Step 3: Initialize model.
        # --------------------------------------------------

        start_time = time.perf_counter()

        model = self._initialize_training_model(
            config,
            YOLO,
        )

        # --------------------------------------------------
        # Step 4: Build backend-specific arguments.
        # --------------------------------------------------

        train_arguments = (
            self._build_training_arguments(
                dataset_export=dataset_export,
                config=config,
                output_dir=output_path,
                device=device,
            )
        )

        # --------------------------------------------------
        # Step 5: Execute actual neural network training.
        # --------------------------------------------------

        if device != "cpu":

            # The CUDA caching allocator may not exist until the
            # first allocation on this device. Initialize it before
            # resetting its peak statistics, even in a fresh process.
            torch.empty(1, device=f"cuda:{device}")

            torch.cuda.reset_peak_memory_stats(
                int(device)
            )

        model.train(
            **train_arguments
        )

        if device != "cpu":

            torch.cuda.synchronize(
                int(device)
            )

        training_time = (
            time.perf_counter() - start_time
        )

        peak_gpu_memory_mb = None

        if device != "cpu":

            peak_gpu_memory_mb = (
                torch.cuda.max_memory_allocated(
                    int(device)
                )
                / (1024 ** 2)
            )

        # --------------------------------------------------
        # Step 6: Locate generated backend artifacts.
        # --------------------------------------------------

        trainer = getattr(
            model,
            "trainer",
            None,
        )

        if trainer is None:

            raise ModelAdapterError(
                "Ultralytics trainer is unavailable"
            )

        backend_dir = Path(
            trainer.save_dir
        ).resolve()

        best_checkpoint = (
            backend_dir
            / "weights"
            / "best.pt"
        )

        last_checkpoint = (
            backend_dir
            / "weights"
            / "last.pt"
        )

        metrics_path = (
            backend_dir
            / "results.csv"
        )

        if (
            not best_checkpoint.is_file()
            or best_checkpoint.stat().st_size == 0
        ):

            raise ModelAdapterError(
                "Training did not produce a valid "
                "best checkpoint file"
            )

        # --------------------------------------------------
        # Step 7: Parse training metrics.
        # --------------------------------------------------

        epoch_history = _read_epoch_history(
            metrics_path
        )

        completed_epochs = len(
            epoch_history
        )

        # Do not infer the best checkpoint epoch from
        # mAP50 alone. Backend checkpoint selection may
        # use a different fitness function.

        best_epoch = None

        # --------------------------------------------------
        # Step 8: Create canonical model artifact.
        # --------------------------------------------------

        class_names = {
            item.class_id: item.name
            for item in dataset.classes
        }

        artifact = ModelArtifact(
            artifact_id=(
                f"model_{uuid.uuid4().hex}"
            ),

            model_id=self.model_id,

            experiment_id=experiment_id,

            dataset_id=dataset.dataset_id,

            checkpoint_path=str(
                best_checkpoint
            ),

            backend=self.backend,

            reverse_class_mapping=(
                dataset_export.reverse_class_mapping
            ),

            class_names=class_names,

            training_image_size=config.image_size,
        )

        # --------------------------------------------------
        # Step 9: Construct standardized training result.
        # --------------------------------------------------

        result = TrainingResult(
            experiment_id=experiment_id,

            model_id=self.model_id,

            dataset_id=dataset.dataset_id,

            config=config,

            best_model=artifact,

            last_checkpoint_path=(
                str(last_checkpoint)
                if last_checkpoint.is_file()
                else None
            ),

            output_dir=str(output_path),

            metrics_path=str(metrics_path),

            completed_epochs=completed_epochs,

            best_epoch=best_epoch,

            training_time_seconds=training_time,

            peak_gpu_memory_mb=peak_gpu_memory_mb,

            epoch_history=epoch_history,

            warnings=tuple(warnings),
        )

        # --------------------------------------------------
        # Step 10: Persist VisionForge artifacts.
        # --------------------------------------------------

        _write_model_json(
            artifact,
            output_path / "model_artifact.json",
        )

        _write_model_json(
            result,
            output_path / "training_result.json",
        )

        return result

    # ======================================================
    # 9. Image Path Resolution
    # ======================================================

    @staticmethod
    def _resolve_image_path(
        dataset: DetectionDataset,
        file_path: str,
    ) -> Path:
        """
        Resolve a canonical image path and prevent
        access outside the declared dataset root.
        """

        root = Path(
            dataset.root_dir
        ).expanduser().resolve()

        image_path = (
            root / file_path
        ).resolve()

        if not image_path.is_relative_to(root):

            raise ModelCompatibilityError(
                f"Image path escapes dataset root: "
                f"{file_path}"
            )

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        return image_path

    # ======================================================
    # 10. Prediction Conversion
    # ======================================================

    def _convert_image_prediction(
        self,
        backend_result,
        sample,
        artifact: ModelArtifact,
    ) -> ImagePrediction:
        """
        Convert one Ultralytics Results object into
        a canonical VisionForge ImagePrediction.

        Ultralytics boxes.xyxy uses absolute coordinates
        in the original image coordinate system.
        """

        original_height, original_width = (
            backend_result.orig_shape
        )

        if (
            original_width != sample.width
            or original_height != sample.height
        ):

            raise ModelCompatibilityError(
                f"Inference image dimensions do not "
                f"match dataset metadata: "
                f"{sample.image_id}"
            )

        predictions = []
        dropped_degenerate = 0

        boxes = backend_result.boxes

        if boxes is not None:

            # Move tensors from GPU to CPU before
            # converting them into Python objects.

            coordinates = (
                boxes.xyxy.detach().cpu().tolist()
            )

            class_ids = (
                boxes.cls.detach().cpu().tolist()
            )

            confidence_scores = (
                boxes.conf.detach().cpu().tolist()
            )

            for coords, class_id, confidence in zip(
                coordinates,
                class_ids,
                confidence_scores,
                strict=True,
            ):

                if not all(
                    math.isfinite(value)
                    for value in (
                        *coords,
                        class_id,
                        confidence,
                    )
                ):

                    raise ModelAdapterError(
                        "Backend produced non-finite "
                        "prediction values"
                    )

                if not float(class_id).is_integer():

                    raise ModelAdapterError(
                        "Backend produced an invalid class ID"
                    )

                if not 0 <= confidence <= 1:
                    raise ModelAdapterError("Backend produced an invalid confidence")

                canonical_class_id = self.to_canonical_class_id(
                    model_class_id=int(class_id), artifact=artifact,
                )

                xmin, ymin, xmax, ymax = coords

                if xmax < xmin or ymax < ymin:
                    raise ModelAdapterError("Backend produced reversed bounding box coordinates")

                # Clip predictions to original image
                # boundaries after backend postprocessing.

                xmin = max(
                    0.0,
                    min(xmin, sample.width),
                )

                xmax = max(
                    0.0,
                    min(xmax, sample.width),
                )

                ymin = max(
                    0.0,
                    min(ymin, sample.height),
                )

                ymax = max(
                    0.0,
                    min(ymax, sample.height),
                )

                if xmax <= xmin or ymax <= ymin:
                    dropped_degenerate += 1
                    continue

                predictions.append(
                    DetectionPrediction(
                        class_id=canonical_class_id,

                        confidence=float(confidence),

                        bbox=BoundingBox(
                            xmin=xmin,
                            ymin=ymin,
                            xmax=xmax,
                            ymax=ymax,
                        ),
                    )
                )

        if dropped_degenerate:
            logging.getLogger(__name__).warning(
                "Dropped %d zero-area prediction(s) after clipping for image %s",
                dropped_degenerate, sample.image_id,
            )

        # Ultralytics reports per-image processing times.
        # Record inference time when available.

        speed = getattr(
            backend_result,
            "speed",
            None,
        ) or {}

        inference_time_ms = speed.get(
            "inference"
        )

        return ImagePrediction(
            image_id=sample.image_id,

            file_path=sample.file_path,

            width=sample.width,

            height=sample.height,

            predictions=tuple(predictions),

            dropped_degenerate_predictions=dropped_degenerate,

            inference_time_ms=inference_time_ms,
        )

    # ======================================================
    # 11. Prediction
    # ======================================================

    def predict(
        self,
        artifact: ModelArtifact,
        dataset: DetectionDataset,
        split: DatasetSplit,
        config: InferenceConfig,
        output_dir: str | Path,
    ) -> PredictionResult:
        """
        Run inference on a canonical dataset split.

        Predictions are generated in batches and mapped
        back to the original canonical image identifiers.
        """

        # --------------------------------------------------
        # Step 1: Validate prediction request.
        # --------------------------------------------------

        self.validate_prediction_request(
            artifact=artifact,
            dataset=dataset,
            split=split,
            config=config,
        )

        dataset_classes = {
            item.class_id: item.name
            for item in dataset.classes
        }

        if dataset_classes != artifact.class_names:

            raise ModelCompatibilityError(
                "Prediction dataset classes do not "
                "match model artifact classes"
            )

        # --------------------------------------------------
        # Step 2: Prepare backend and output directory.
        # --------------------------------------------------

        torch, YOLO = self._load_backend()

        device = _resolve_device(
            config.device,
            torch,
        )

        samples = dataset.get_split(
            split
        )

        image_paths = [
            self._resolve_image_path(
                dataset,
                sample.file_path,
            )
            for sample in samples
        ]

        output_path = _create_output_directory(
            output_dir
        )

        start_time = time.perf_counter()

        # --------------------------------------------------
        # Step 3: Load trained checkpoint.
        # --------------------------------------------------

        model = YOLO(
            artifact.checkpoint_path,
            task="detect",
        )

        # Verify that checkpoint output classes agree
        # with the stored canonical class mapping.

        expected_names = {
            model_id: artifact.class_names[canonical_id]

            for model_id, canonical_id
            in artifact.reverse_class_mapping.items()
        }

        actual_names = model.names

        if isinstance(actual_names, list):

            actual_names = dict(
                enumerate(actual_names)
            )

        else:

            actual_names = {
                int(key): value
                for key, value
                in actual_names.items()
            }

        if actual_names != expected_names:

            raise ModelCompatibilityError(
                "Checkpoint class names do not match "
                "the stored model artifact"
            )

        image_predictions = []

        # --------------------------------------------------
        # Step 4: Execute batched inference.
        # --------------------------------------------------

        for offset in range(
            0,
            len(samples),
            config.batch_size,
        ):

            batch_samples = samples[
                offset:
                offset + config.batch_size
            ]

            batch_paths = image_paths[
                offset:
                offset + config.batch_size
            ]

            backend_results = model.predict(
                source=[
                    str(path)
                    for path in batch_paths
                ],

                imgsz=config.image_size,

                batch=config.batch_size,

                conf=config.confidence_threshold,

                iou=config.nms_iou_threshold,

                max_det=config.max_detections,

                device=device,

                half=(
                    config.mixed_precision
                    and device != "cpu"
                ),

                stream=False,

                save=False,

                verbose=False,
            )

            if len(backend_results) != len(
                batch_samples
            ):

                raise ModelAdapterError(
                    "Prediction count does not match "
                    "the input batch size"
                )

            # ------------------------------------------------
            # Step 5: Convert backend outputs.
            # ------------------------------------------------

            for backend_result, sample, expected_path in zip(
                backend_results,
                batch_samples,
                batch_paths,
                strict=True,
            ):

                actual_path = Path(
                    backend_result.path
                ).resolve()

                if actual_path != expected_path:

                    raise ModelAdapterError(
                        "Backend prediction image order "
                        "does not match the input order"
                    )

                prediction = (
                    self._convert_image_prediction(
                        backend_result=backend_result,
                        sample=sample,
                        artifact=artifact,
                    )
                )

                image_predictions.append(
                    prediction
                )

        if device != "cpu":

            torch.cuda.synchronize(
                int(device)
            )

        inference_time = (
            time.perf_counter() - start_time
        )

        # --------------------------------------------------
        # Step 6: Construct canonical prediction result.
        # --------------------------------------------------

        predictions_path = (
            output_path / "predictions.json"
        )

        result = PredictionResult(
            model_artifact_id=artifact.artifact_id,

            dataset_id=dataset.dataset_id,

            config=config,

            images=tuple(image_predictions),

            inference_time_seconds=inference_time,

            predictions_path=str(predictions_path),
        )

        _write_model_json(
            result,
            predictions_path,
        )

        return result

    # ======================================================
    # 12. Evaluation Interface
    # ======================================================

    def evaluate(
        self,
        artifact: ModelArtifact,
        dataset: DetectionDataset,
        config: EvaluationConfig,
        output_dir: str | Path,
    ) -> EvaluationResult:
        """
        Evaluate a trained YOLO checkpoint using the shared
        VisionForge object detection evaluator.

        The adapter is responsible for model execution and
        canonical prediction conversion. The evaluator is
        responsible for metrics and ground truth matching.

        Evaluation uses a low prediction confidence threshold
        for AP and a separate operating threshold for P/R/F1.
        """

        # --------------------------------------------------
        # Step 1: Validate the evaluation request.
        # --------------------------------------------------

        self.validate_evaluation_request(
            artifact=artifact,
            dataset=dataset,
            config=config,
        )

        # Reject incompatible detection limits before running
        # expensive inference. The shared evaluator requires
        # an inference detection limit of at least 100.
        if config.max_detections < 100:

            raise ModelCompatibilityError(
                "Evaluation requires max_detections >= 100"
            )

        # --------------------------------------------------
        # Step 2: Create the evaluation artifact directory.
        # --------------------------------------------------

        output_path = _create_output_directory(
            output_dir
        )

        # --------------------------------------------------
        # Step 3: Convert evaluation config to inference config.
        # --------------------------------------------------

        inference_config = InferenceConfig(
            image_size=config.image_size,
            batch_size=config.batch_size,
            confidence_threshold=(
                config.prediction_confidence_threshold
            ),
            nms_iou_threshold=config.nms_iou_threshold,
            max_detections=config.max_detections,
            device=config.device,
            # Use full precision for evaluation by default.
            mixed_precision=False,
        )

        # Do not use operating_confidence_threshold here.
        # AP needs confidence-ranked predictions, including
        # low-confidence predictions. The evaluator applies
        # the operating threshold separately for P/R/F1.

        # --------------------------------------------------
        # Step 4: Generate canonical predictions.
        # --------------------------------------------------

        predictions = self.predict(
            artifact=artifact,
            dataset=dataset,
            split=config.split,
            config=inference_config,
            output_dir=output_path / "inference",
        )

        # --------------------------------------------------
        # Step 5: Delegate metric calculation.
        # --------------------------------------------------

        evaluator = DetectionEvaluator(
            config=config
        )

        # The evaluator consumes canonical predictions and
        # never needs to import YOLO or load its checkpoint.
        # It creates the metrics directory itself.

        result = evaluator.evaluate(
            dataset=dataset,
            predictions=predictions,
            output_dir=output_path / "metrics",
        )

        return result


# ==========================================================
# 13. Supported YOLO Model Specifications
# ==========================================================

def get_yolo_model_specs() -> tuple[ModelSpec, ...]:
    """
    Return supported YOLO11 model specifications.

    Multiple model variants share the same adapter
    implementation but use different architecture
    configurations and pretrained checkpoints.
    """

    variants = (
        ("yolo11n", "YOLO11 Nano"),
        ("yolo11s", "YOLO11 Small"),
        ("yolo11m", "YOLO11 Medium"),
        ("yolo11l", "YOLO11 Large"),
        ("yolo11x", "YOLO11 Extra Large"),
    )

    specs = []

    for model_id, display_name in variants:

        specs.append(
            ModelSpec(
                model_id=model_id,

                display_name=display_name,

                architecture="YOLO11",

                backend="ultralytics",

                description=(
                    f"{display_name} object detector "
                    "using the Ultralytics backend"
                ),

                pretrained_weights=(
                    f"{model_id}.pt"
                ),

                dataset_format="yolo",

                default_image_size=640,

                capabilities=ModelCapabilities(
                    supported_operations=(
                        "train",
                        "predict",
                        "evaluate",
                    ),

                    supports_pretrained_weights=True,

                    supports_mixed_precision=True,

                    supports_resume_training=False,

                    supports_multi_gpu=False,

                    supports_open_vocabulary=False,
                ),
            )
        )

    return tuple(specs)


# ==========================================================
# 14. Model Registration
# ==========================================================

def register_yolo_models(
    registry: ModelRegistry,
) -> None:
    """
    Register all supported YOLO11 variants.

    Registration stores metadata and adapter factories.
    No model weights are loaded at registration time.
    """

    for spec in get_yolo_model_specs():

        registry.register(
            spec=spec,
            adapter_factory=YOLOAdapter,
        )
