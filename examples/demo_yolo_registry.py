
"""
VisionForge - YOLO Registry Demo

Verify that YOLO model variants can be registered
and instantiated without loading neural networks
or downloading pretrained weights.
"""

from visionforge.tasks.object_detection.models import (
    ModelRegistry,
    YOLOAdapter,
    register_yolo_models,
)


def main():

    registry = ModelRegistry()

    register_yolo_models(
        registry
    )

    print("=" * 60)
    print("VisionForge YOLO Model Registry")
    print("=" * 60)

    print(
        "Registered models:",
        registry.num_models,
    )

    print("\nAVAILABLE MODELS")

    for spec in registry.list_models():

        print(
            f"{spec.model_id:12s} | "
            f"{spec.display_name:20s} | "
            f"{spec.dataset_format}"
        )

    # Retrieve metadata without creating an adapter.

    spec = registry.get_spec(
        "yolo11n"
    )

    print("\nMODEL SPECIFICATION")

    print(
        spec.model_dump_json(indent=2)
    )

    # Create independent adapter instances.

    nano_adapter = registry.get_adapter(
        "yolo11n"
    )

    small_adapter = registry.get_adapter(
        "yolo11s"
    )

    assert isinstance(
        nano_adapter,
        YOLOAdapter,
    )

    assert isinstance(
        small_adapter,
        YOLOAdapter,
    )

    assert (
        nano_adapter.model_id
        == "yolo11n"
    )

    assert (
        small_adapter.model_id
        == "yolo11s"
    )

    assert nano_adapter is not small_adapter

    assert nano_adapter.supports("train")

    assert nano_adapter.supports("predict")

    assert not nano_adapter.supports("evaluate")

    assert registry.num_models == 5

    print("\nAll YOLO registry checks passed.")


if __name__ == "__main__":
    main()
