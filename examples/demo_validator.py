
"""
VisionForge - Dataset Validator Demo
====================================

Purpose
-------
Create a small synthetic canonical dataset containing
intentional quality problems and verify that the
Dataset Validator detects them.

The demo creates its own files inside:

    datasets/demo_validation/

It does not modify external user datasets.
"""

import json
import shutil

from pathlib import Path

from PIL import Image

from visionforge.tasks.object_detection.data import (
    BoundingBox,
    Annotation,
    ClassDefinition,
    ImageSample,
    DetectionDataset,
    ValidationConfig,
    validate_dataset,
)


# ==========================================================
# 1. Demo Configuration
# ==========================================================

ROOT = Path(
    "datasets/demo_validation"
).resolve()

WIDTH = 640
HEIGHT = 480


# ==========================================================
# 2. Synthetic Image Creation
# ==========================================================

def create_image(
    relative_path: str,
    color: str,
) -> Path:
    """
    Create a synthetic image with a specified color.
    """

    path = ROOT / relative_path

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = Image.new(
        "RGB",
        (WIDTH, HEIGHT),
        color=color,
    )

    image.save(path)

    return path


# ==========================================================
# 3. Construct Demo Dataset
# ==========================================================

def create_demo_dataset() -> DetectionDataset:
    """
    Create a canonical dataset containing intentional
    validation errors and warnings.
    """

    # Create a valid training image.
    train_image = create_image(
        "images/train/001.png",
        "red",
    )

    # Create another unique training image.
    create_image(
        "images/train/002.png",
        "blue",
    )

    # Create a unique validation image.
    create_image(
        "images/val/001.png",
        "green",
    )

    # Intentional data leakage:
    # Copy a training image into validation.
    leaked_image = ROOT / "images/val/002.png"

    leaked_image.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copyfile(
        train_image,
        leaked_image,
    )

    # Intentional image corruption.
    corrupted_image = ROOT / "images/train/003.png"

    corrupted_image.write_bytes(
        b"This is not a valid PNG image"
    )

    # Define two classes.
    classes = (
        ClassDefinition(
            class_id=0,
            name="car",
        ),
        ClassDefinition(
            class_id=1,
            name="truck",
        ),
    )

    # A normal bounding box.
    normal_annotation = Annotation(
        class_id=0,
        bbox=BoundingBox(
            xmin=100,
            ymin=100,
            xmax=300,
            ymax=300,
        ),
    )

    # Intentional tiny bounding box.
    tiny_annotation = Annotation(
        class_id=0,
        bbox=BoundingBox(
            xmin=10,
            ymin=10,
            xmax=11,
            ymax=11,
        ),
    )

    # Truck annotation exists only in validation.
    truck_annotation = Annotation(
        class_id=1,
        bbox=BoundingBox(
            xmin=50,
            ymin=50,
            xmax=400,
            ymax=300,
        ),
    )

    samples = (

        # Training image with duplicate annotations.
        ImageSample(
            image_id="train_001",
            file_path="images/train/001.png",
            width=WIDTH,
            height=HEIGHT,
            split="train",
            annotations=(
                normal_annotation,
                normal_annotation,
            ),
        ),

        # Training image with a tiny object.
        ImageSample(
            image_id="train_002",
            file_path="images/train/002.png",
            width=WIDTH,
            height=HEIGHT,
            split="train",
            annotations=(
                tiny_annotation,
            ),
        ),

        # Corrupted training image.
        ImageSample(
            image_id="train_003",
            file_path="images/train/003.png",
            width=WIDTH,
            height=HEIGHT,
            split="train",
            annotations=(
                normal_annotation,
            ),
        ),

        # Validation image containing a class
        # that does not appear in training.
        ImageSample(
            image_id="val_001",
            file_path="images/val/001.png",
            width=WIDTH,
            height=HEIGHT,
            split="val",
            annotations=(
                truck_annotation,
            ),
        ),

        # Validation image duplicated from training.
        ImageSample(
            image_id="val_002",
            file_path="images/val/002.png",
            width=WIDTH,
            height=HEIGHT,
            split="val",
            annotations=(
                normal_annotation,
            ),
        ),
    )

    return DetectionDataset(
        dataset_id="validation_demo",
        name="Validation Demo Dataset",
        root_dir=str(ROOT),
        source_format="canonical",
        classes=classes,
        samples=samples,
    )


# ==========================================================
# 4. Main Demo
# ==========================================================

def main() -> None:
    """
    Create the dataset, execute validation, and
    save the resulting report.
    """

    dataset = create_demo_dataset()

    config = ValidationConfig(
        required_splits=("train", "val"),
        check_image_integrity=True,
        check_image_dimensions=True,
        check_duplicate_images=True,
        check_duplicate_annotations=True,
        min_box_width=2.0,
        min_box_height=2.0,
        min_box_area=4.0,
    )

    report = validate_dataset(
        dataset,
        config=config,
    )

    print("=" * 60)
    print("VisionForge Dataset Validation")
    print("=" * 60)

    print("Dataset:", report.dataset_name)
    print("Valid:", report.is_valid)
    print("Images:", report.statistics.total_images)
    print("Errors:", report.num_errors)
    print("Warnings:", report.num_warnings)

    print("\nERRORS:")

    for issue in report.errors:

        print(
            f"  [{issue.code}] "
            f"count={issue.count}"
        )

        for example in issue.examples:

            print(f"    - {example}")

    print("\nWARNINGS:")

    for issue in report.warnings:

        print(
            f"  [{issue.code}] "
            f"count={issue.count}"
        )

        for example in issue.examples:

            print(f"    - {example}")

    # Verify that the intentional problems were detected.
    detected_codes = {
        issue.code
        for issue in report.issues
    }

    expected_codes = {
        "data_leakage",
        "corrupted_image",
        "missing_training_class",
        "duplicate_annotation",
        "tiny_bounding_box",
    }

    assert not report.is_valid

    assert expected_codes.issubset(
        detected_codes
    )

    # Save the complete structured summary.
    report_path = ROOT / "validation_report.json"

    report_path.write_text(
        json.dumps(
            report.to_summary(),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nReport saved to:", report_path)

    print("=" * 60)
    print("All validator demo checks passed.")


if __name__ == "__main__":
    main()
