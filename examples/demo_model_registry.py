
"""
VisionForge - Model Registry Demo
=================================

Purpose
-------
Demonstrate model registration, metadata discovery,
filtering, and lazy adapter initialization.

This demo uses a test-only adapter.

No neural networks are initialized, no pretrained
weights are downloaded, and no training is performed.
"""

import json

from visionforge.tasks.object_detection.models import (
    BaseModelAdapter,
    ModelRegistry,
    ModelSpec,
    ModelCapabilities,
)


# ==========================================================
# 1. Test-only Model Adapter
# ==========================================================

class DemoAdapter(BaseModelAdapter):
    """
    Placeholder adapter used exclusively to demonstrate
    model registry behavior.
    """

    initialization_count = 0

    def __init__(self, spec):

        super().__init__(spec)

        DemoAdapter.initialization_count += 1

        print(
            f"Adapter initialized: {self.model_id}"
        )

    def train(self, *args, **kwargs):

        raise NotImplementedError(
            "Demo adapter does not support training"
        )

    def predict(self, *args, **kwargs):

        raise NotImplementedError(
            "Demo adapter does not support prediction"
        )

    def evaluate(self, *args, **kwargs):

        raise NotImplementedError(
            "Demo adapter does not support evaluation"
        )


# ==========================================================
# 2. Demo Model Specification Factory
# ==========================================================

def create_demo_spec(
    model_id: str,
    architecture: str,
    weights: str,
) -> ModelSpec:
    """
    Create illustrative model metadata.

    No real backend operations are advertised because
    DemoAdapter does not implement them.
    """

    return ModelSpec(
        model_id=model_id,

        display_name=model_id.upper(),

        architecture=architecture,

        backend="ultralytics",

        dataset_format="yolo",

        pretrained_weights=weights,

        default_image_size=640,

        description=(
            "Illustrative metadata for registry testing"
        ),

        capabilities=ModelCapabilities(
            supported_operations=(),
            supports_pretrained_weights=False,
            supports_mixed_precision=False,
        ),
    )


# ==========================================================
# 3. Main Demo
# ==========================================================

def main():

    registry = ModelRegistry()

    # ------------------------------------------------------
    # Register illustrative model specifications.
    # ------------------------------------------------------

    registry.register(
        spec=create_demo_spec(
            model_id="yolo11n",
            architecture="YOLO11",
            weights="yolo11n.pt",
        ),

        adapter_factory=DemoAdapter,
    )

    registry.register(
        spec=create_demo_spec(
            model_id="yolo11s",
            architecture="YOLO11",
            weights="yolo11s.pt",
        ),

        adapter_factory=DemoAdapter,
    )

    registry.register(
        spec=create_demo_spec(
            model_id="rtdetr-l",
            architecture="RT-DETR",
            weights="rtdetr-l.pt",
        ),

        adapter_factory=DemoAdapter,
    )

    print("=" * 60)
    print("VisionForge Model Registry")
    print("=" * 60)

    print(
        "Registered models:",
        registry.num_models,
    )

    print(
        "Initialized adapters:",
        DemoAdapter.initialization_count,
    )

    # Registration must not initialize adapters.
    assert DemoAdapter.initialization_count == 0

    # ------------------------------------------------------
    # List all registered models.
    # ------------------------------------------------------

    print("\nALL MODELS")

    for spec in registry.list_models():

        print(
            f"- {spec.model_id} | "
            f"{spec.architecture} | "
            f"{spec.dataset_format}"
        )

    # ------------------------------------------------------
    # Filter by architecture.
    # ------------------------------------------------------

    print("\nYOLO MODELS")

    yolo_models = registry.list_models(
        architecture="YOLO11"
    )

    for spec in yolo_models:

        print("-", spec.model_id)

    assert len(yolo_models) == 2

    # ------------------------------------------------------
    # Retrieve model metadata.
    # ------------------------------------------------------

    print("\nMODEL DESCRIPTION")

    description = registry.describe_model(
        "yolo11n"
    )

    print(
        json.dumps(
            description,
            indent=2,
        )
    )

    # Metadata discovery must not initialize adapters.
    assert DemoAdapter.initialization_count == 0

    # ------------------------------------------------------
    # Initialize one selected model adapter.
    # ------------------------------------------------------

    print("\nADAPTER INITIALIZATION")

    adapter = registry.get_adapter(
        "yolo11s"
    )

    print("Selected model:", adapter.model_id)

    print(
        "Initialized adapters:",
        DemoAdapter.initialization_count,
    )

    assert adapter.model_id == "yolo11s"

    assert DemoAdapter.initialization_count == 1

    # ------------------------------------------------------
    # Verify capability filtering.
    # ------------------------------------------------------

    trainable_models = registry.list_models(
        required_operations=("train",)
    )

    # Demo adapters must not be advertised as trainable.
    assert len(trainable_models) == 0

    # ------------------------------------------------------
    # Generate agent-facing registry summary.
    # ------------------------------------------------------

    print("\nAGENT OBSERVATION")

    print(
        json.dumps(
            registry.to_summary(),
            indent=2,
        )
    )

    print("\nAll model registry demo checks passed.")


if __name__ == "__main__":
    main()
