
"""
VisionForge - Detection Evaluator Demo
=====================================

Purpose
-------
Evaluate an existing trained detection model using
the shared VisionForge evaluation pipeline.

This example does not retrain the model.

Usage
-----
python examples/demo_evaluator.py \
    --data datasets/coco128_vf/data.yaml \
    --artifact artifacts/exp_xxx/training/model_artifact.json \
    --device cuda:0
"""

import argparse
import json
import uuid

from pathlib import Path

from visionforge.tasks.object_detection.data import (
    load_dataset,
    validate_dataset,
)

from visionforge.tasks.object_detection.models import (
    EvaluationConfig,
    ModelArtifact,
    ModelRegistry,
    register_detection_models,
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Evaluate a trained detection model"
    )

    parser.add_argument(
        "--data",
        required=True,
        help="VisionForge dataset YAML",
    )

    parser.add_argument(
        "--artifact",
        required=True,
        help="Path to model_artifact.json",
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=320,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    print("=" * 60)
    print("VisionForge - Detection Evaluation")
    print("=" * 60)

    # ------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------

    print("\n[1/5] Loading dataset")

    dataset = load_dataset(
        args.data
    )

    print("Dataset:", dataset.name)

    print(
        "Validation images:",
        len(dataset.get_split("val")),
    )

    # ------------------------------------------------------
    # 2. Validate dataset
    # ------------------------------------------------------

    print("\n[2/5] Validating dataset")

    validation = validate_dataset(
        dataset
    )

    if not validation.is_valid:

        print(
            json.dumps(
                validation.to_summary(),
                indent=2,
            )
        )

        raise RuntimeError(
            "Dataset validation failed"
        )

    # ------------------------------------------------------
    # 3. Load trained model artifact
    # ------------------------------------------------------

    print("\n[3/5] Loading model artifact")

    artifact_path = Path(
        args.artifact
    )

    artifact = ModelArtifact.model_validate_json(
        artifact_path.read_text(
            encoding="utf-8"
        )
    )

    print("Model:", artifact.model_id)

    print(
        "Checkpoint:",
        artifact.checkpoint_path,
    )

    # ------------------------------------------------------
    # 4. Resolve model adapter
    # ------------------------------------------------------

    print("\n[4/5] Resolving model adapter")

    registry = ModelRegistry()

    register_detection_models(
        registry
    )

    adapter = registry.get_adapter(
        artifact.model_id
    )

    # ------------------------------------------------------
    # 5. Run shared evaluation
    # ------------------------------------------------------

    print("\n[5/5] Evaluating model")

    config = EvaluationConfig(
        split="val",
        image_size=args.image_size,
        batch_size=args.batch,
        prediction_confidence_threshold=0.001,
        operating_confidence_threshold=0.25,
        operating_iou_threshold=0.50,
        nms_iou_threshold=0.70,
        max_detections=300,
        device=args.device,
    )

    evaluation_id = (
        f"eval_{uuid.uuid4().hex[:12]}"
    )

    output_dir = (
        Path("artifacts")
        / evaluation_id
    )

    result = adapter.evaluate(
        artifact=artifact,
        dataset=dataset,
        config=config,
        output_dir=output_dir,
    )

    print("\n" + "=" * 60)

    print("GLOBAL EVALUATION METRICS")

    print("=" * 60)

    print(
        result.metrics.model_dump_json(
            indent=2
        )
    )

    print("\nPER-CLASS METRICS")

    for class_result in result.per_class_metrics:

        print(
            f"\nClass: {class_result.class_name}"
        )

        print(
            "Ground truth:",
            class_result.ground_truth_count,
        )

        print(
            "TP:",
            class_result.true_positives,
        )

        print(
            "FP:",
            class_result.false_positives,
        )

        print(
            "FN:",
            class_result.false_negatives,
        )

        print(
            "mAP50:",
            class_result.metrics.map50,
        )

        print(
            "Recall:",
            class_result.metrics.recall,
        )

    print("\nEvaluation artifact:", result.metrics_path)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
