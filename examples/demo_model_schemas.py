
"""
VisionForge - Model Schemas Demo

Demonstrate model specifications, training
configuration, canonical predictions, and
evaluation result serialization.

No actual model training is performed.
All metrics in this demo are synthetic.
"""

import json

from visionforge.tasks.object_detection.data import (
    BoundingBox,
)

from visionforge.tasks.object_detection.models import (
    ModelCapabilities,
    ModelSpec,
    TrainingConfig,
    DetectionPrediction,
    ImagePrediction,
    DetectionMetrics,
    EvaluationConfig,
    EvaluationResult,
)


def main():

    # ------------------------------------------------------
    # 1. Define a model specification.
    # ------------------------------------------------------

    spec = ModelSpec(
        model_id="yolo11n",
        display_name="YOLO11 Nano",
        architecture="YOLO11",
        backend="ultralytics",
        dataset_format="yolo",
        pretrained_weights="yolo11n.pt",
        default_image_size=640,

        capabilities=ModelCapabilities(
            supported_operations=(
                "train",
                "predict",
                "evaluate",
            ),
        ),
    )

    # ------------------------------------------------------
    # 2. Define a training configuration.
    # ------------------------------------------------------

    config = TrainingConfig(
        epochs=30,
        batch_size=8,
        image_size=960,
        learning_rate=0.001,
        optimizer="AdamW",
        device="cuda:0",
        seed=42,
    )

    # ------------------------------------------------------
    # 3. Create canonical model predictions.
    # ------------------------------------------------------

    prediction = ImagePrediction(
        image_id="traffic_001",
        file_path="images/val/traffic_001.jpg",
        width=640,
        height=480,

        predictions=(
            DetectionPrediction(
                class_id=0,
                confidence=0.96,

                bbox=BoundingBox(
                    xmin=100,
                    ymin=200,
                    xmax=350,
                    ymax=400,
                ),
            ),

            DetectionPrediction(
                class_id=1,
                confidence=0.89,

                bbox=BoundingBox(
                    xmin=400,
                    ymin=100,
                    xmax=450,
                    ymax=350,
                ),
            ),
        ),
    )

    # ------------------------------------------------------
    # 4. Create a synthetic evaluation result.
    # ------------------------------------------------------

    evaluation = EvaluationResult(
        model_artifact_id="demo_model_001",
        dataset_id="traffic_v1",

        config=EvaluationConfig(
            split="val",
        ),

        evaluator_name="synthetic_demo",

        metric_protocol=(
            "Synthetic example, not measured metrics"
        ),

        metrics=DetectionMetrics(
            map50=0.75,
            map75=0.60,
            map50_95=0.52,
            precision=0.80,
            recall=0.70,
        ),

        evaluated_images=100,
        evaluation_time_seconds=12.5,
    )

    # ------------------------------------------------------
    # 5. Display standardized outputs.
    # ------------------------------------------------------

    print("=" * 60)
    print("VisionForge Model Schemas")
    print("=" * 60)

    print("\nMODEL SPECIFICATION")

    print(
        spec.model_dump_json(indent=2)
    )

    print("\nTRAINING CONFIGURATION")

    print(
        config.model_dump_json(indent=2)
    )

    print("\nCANONICAL PREDICTIONS")

    print(
        prediction.model_dump_json(indent=2)
    )

    print("\nSYNTHETIC EVALUATION")

    print(
        json.dumps(
            evaluation.to_summary(),
            indent=2,
        )
    )

    # ------------------------------------------------------
    # 6. Verify expected behavior.
    # ------------------------------------------------------

    assert spec.dataset_format == "yolo"

    assert config.image_size == 960

    assert prediction.num_predictions == 2

    assert evaluation.metrics.map50 == 0.75

    print("\nAll model schema demo checks passed.")


if __name__ == "__main__":
    main()
