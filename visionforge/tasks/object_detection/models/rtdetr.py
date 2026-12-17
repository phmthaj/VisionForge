"""Ultralytics RT-DETR integration using the shared detection contracts."""

from .base import ModelAdapterError, ModelCompatibilityError
from .registry import ModelRegistry
from .schemas import ModelCapabilities, ModelSpec
from .yolo import YOLOAdapter


class RTDETRAdapter(YOLOAdapter):
    """Run RT-DETR through the Ultralytics training and prediction APIs."""

    architecture = "RT-DETR"

    def _load_backend(self):
        try:
            import torch
            from ultralytics import RTDETR
        except ImportError as exc:
            raise ModelAdapterError(
                "Ultralytics RT-DETR is unavailable; install visionforge[detection]"
            ) from exc

        # RTDETR already fixes its task to detection and does not accept
        # the task keyword used by the shared Ultralytics adapter.
        def create_model(path, *, task):
            if task != "detect":
                raise ModelCompatibilityError("RT-DETR supports detection only")
            return RTDETR(path)

        return torch, create_model


def get_rtdetr_model_specs() -> tuple[ModelSpec, ...]:
    return tuple(
        ModelSpec(
            model_id=f"rtdetr-{variant}",
            display_name=f"RT-DETR {name}",
            architecture="RT-DETR",
            backend="ultralytics",
            description="Ultralytics RT-DETR object detector",
            pretrained_weights=f"rtdetr-{variant}.pt",
            dataset_format="yolo",
            default_image_size=640,
            capabilities=ModelCapabilities(
                supported_operations=("train", "predict", "evaluate"),
                supports_resume_training=False,
                supports_multi_gpu=False,
                supports_open_vocabulary=False,
            ),
        )
        for variant, name in (("l", "Large"), ("x", "Extra-Large"))
    )


def register_rtdetr_models(registry: ModelRegistry) -> None:
    for spec in get_rtdetr_model_specs():
        registry.register(spec=spec, adapter_factory=RTDETRAdapter)
