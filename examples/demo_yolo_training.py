
"""
VisionForge - End-to-End YOLO Training Demo
===========================================

Purpose
-------
Verify the integration between Data Services
and Model Services using a small real dataset.

Pipeline
--------
1. Load dataset.
2. Validate dataset.
3. Profile dataset.
4. Discover and select a registered model.
5. Export dataset to the required backend format.
6. Train YOLO.
7. Generate canonical validation predictions.
8. Save experiment artifacts.

This is a smoke test, not a scientific benchmark.

A user-provided dataset YAML with separate train
and validation splits is required.
"""

import argparse
import json
import uuid

from pathlib import Path

from visionforge.tasks.object_detection.data import (
    load_dataset,
    validate_dataset,
    profile_dataset,
    export_dataset,
    ExportConfig,
)

from visionforge.tasks.object_detection.models import (
    ModelRegistry,
    TrainingConfig,
    InferenceConfig,
    register_detection_models,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        required=True,
        help="Path to VisionForge dataset YAML",
    )

    parser.add_argument(
        "--model",
        default="yolo11n",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    args = parser.parse_args()

    experiment_id = (
        f"exp_{uuid.uuid4().hex[:12]}"
    )

    experiment_root = (
        Path("artifacts")
        / experiment_id
    ).resolve()

    experiment_root.mkdir(
        parents=True,
        exist_ok=False,
    )

    # ======================================================
    # 1. Load canonical dataset.
    # ======================================================

    print("\n[1/7] Loading dataset")

    dataset = load_dataset(
        args.data
    )

    print(
        "Images:",
        dataset.num_images,
    )

    print(
        "Classes:",
        dataset.num_classes,
    )

    print(
        "Objects:",
        dataset.num_objects,
    )

    (
        experiment_root / "canonical_dataset.json"
    ).write_text(
        dataset.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # ======================================================
    # 2. Validate dataset.
    # ======================================================

    print("\n[2/7] Validating dataset")

    validation = validate_dataset(
        dataset
    )

    (
        experiment_root / "validation_report.json"
    ).write_text(
        json.dumps(
            validation.to_summary(),
            indent=2,
        ),
        encoding="utf-8",
    )

    if not validation.is_valid:

        raise RuntimeError(
            "Dataset validation failed. "
            "Inspect validation_report.json"
        )

    # ======================================================
    # 3. Profile dataset.
    # ======================================================

    print("\n[3/7] Profiling dataset")

    profile = profile_dataset(
        dataset
    )

    (
        experiment_root / "dataset_profile.json"
    ).write_text(
        profile.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # ======================================================
    # 4. Discover and select model.
    # ======================================================

    print("\n[4/7] Selecting model")

    registry = ModelRegistry()

    register_detection_models(
        registry
    )

    adapter = registry.get_adapter(
        args.model
    )

    print(
        "Selected model:",
        adapter.model_id,
    )

    print(
        "Required dataset format:",
        adapter.spec.dataset_format,
    )

    # ======================================================
    # 5. Export dataset for selected backend.
    # ======================================================

    print("\n[5/7] Exporting dataset")

    dataset_export = export_dataset(
        dataset=dataset,

        output_dir=(
            experiment_root / "dataset"
        ),

        target_format=(
            adapter.spec.dataset_format
        ),

        config=ExportConfig(
            splits=("train", "val"),
            image_mode="copy",
        ),
    )

    print(
        "Dataset config:",
        dataset_export.config_path,
    )

    # ======================================================
    # 6. Execute training.
    # ======================================================

    print("\n[6/7] Training model")

    training_config = TrainingConfig(
        epochs=args.epochs,

        batch_size=args.batch,

        image_size=args.image_size,

        learning_rate=0.001,

        optimizer="AdamW",

        workers=2,

        device=args.device,

        seed=42,

        mixed_precision=True,

        use_pretrained_weights=True,
    )

    training_result = adapter.train(
        dataset=dataset,

        dataset_export=dataset_export,

        config=training_config,

        experiment_id=experiment_id,

        output_dir=(
            experiment_root / "training"
        ),
    )

    print("\nTRAINING SUMMARY")

    print(
        json.dumps(
            training_result.to_summary(),
            indent=2,
        )
    )

    # ======================================================
    # 7. Execute canonical inference.
    # ======================================================

    print("\n[7/7] Generating predictions")

    prediction_result = adapter.predict(
        artifact=training_result.best_model,

        dataset=dataset,

        split="val",

        config=InferenceConfig(
            image_size=args.image_size,

            batch_size=args.batch,

            confidence_threshold=0.25,

            device=args.device,
        ),

        output_dir=(
            experiment_root / "predictions"
        ),
    )

    print("\nPREDICTION SUMMARY")

    print(
        json.dumps(
            prediction_result.to_summary(),
            indent=2,
        )
    )

    assert (
        prediction_result.num_images
        == len(dataset.get_split("val"))
    )

    print(
        "\nExperiment artifacts:",
        experiment_root,
    )

    print(
        "\nEnd-to-end YOLO pipeline completed."
    )


if __name__ == "__main__":
    main()
