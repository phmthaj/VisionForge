
"""
VisionForge - Dataset Profiler Demo
====================================

Purpose
-------
Demonstrate the complete dataset loading, validation,
and profiling pipeline using a synthetic YOLO dataset.

The demo generates a controlled dataset with:

- Multiple image resolutions.
- Multiple object classes.
- Different bounding box sizes.
- Background images.
- Independent train and validation splits.
- An unlabeled data mining pool.

Outputs
-------
datasets/demo_profiling/
    canonical.json
    validation_report.json
    dataset_profile.json
    agent_observation.json
"""

import json

from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from visionforge.tasks.object_detection.data import (
    load_dataset,
    validate_dataset,
    profile_dataset,
    ProfileConfig,
)


# ==========================================================
# 1. Demo Configuration
# ==========================================================

ROOT = Path(
    "datasets/demo_profiling"
).resolve()

CLASS_NAMES = [
    "car",
    "person",
    "truck",
]


# ==========================================================
# 2. Synthetic Dataset Creation
# ==========================================================

def create_sample(
    split: str,
    image_name: str,
    width: int,
    height: int,
    color: str,
    annotations: list[tuple],
    is_labeled: bool = True,
) -> None:
    """
    Create an image and optional YOLO label file.

    Each annotation is represented as:

        (class_id, cx, cy, width, height)

    Bounding box coordinates are normalized.
    """

    image_path = (
        ROOT
        / "images"
        / split
        / f"{image_name}.png"
    )

    label_path = (
        ROOT
        / "labels"
        / split
        / f"{image_name}.txt"
    )

    image_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = Image.new(
        "RGB",
        (width, height),
        color=color,
    )

    draw = ImageDraw.Draw(image)

    for annotation in annotations:

        class_id, cx, cy, bw, bh = annotation

        xmin = (cx - bw / 2) * width
        ymin = (cy - bh / 2) * height
        xmax = (cx + bw / 2) * width
        ymax = (cy + bh / 2) * height

        draw.rectangle(
            (xmin, ymin, xmax, ymax),
            outline="white",
            width=2,
        )

    image.save(image_path)

    if is_labeled:

        lines = [
            " ".join(
                str(value)
                for value in annotation
            )
            for annotation in annotations
        ]

        label_path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

    elif label_path.exists():

        # Remove stale demo labels from previous runs.
        label_path.unlink()


def create_demo_dataset() -> Path:
    """
    Generate a small synthetic YOLO dataset.
    """

    # Training image 1: two cars and one person.
    create_sample(
        split="train",
        image_name="001",
        width=640,
        height=480,
        color="red",
        annotations=[
            (0, 0.25, 0.65, 0.30, 0.20),
            (0, 0.75, 0.65, 0.20, 0.15),
            (1, 0.50, 0.40, 0.05, 0.15),
        ],
    )

    # Training image 2: one small car and one person.
    create_sample(
        split="train",
        image_name="002",
        width=1280,
        height=720,
        color="blue",
        annotations=[
            (0, 0.20, 0.70, 0.08, 0.06),
            (1, 0.60, 0.50, 0.04, 0.12),
        ],
    )

    # Training image 3: one large truck.
    create_sample(
        split="train",
        image_name="003",
        width=640,
        height=640,
        color="green",
        annotations=[
            (2, 0.50, 0.60, 0.60, 0.40),
        ],
    )

    # Training image 4: background image.
    create_sample(
        split="train",
        image_name="004",
        width=800,
        height=600,
        color="yellow",
        annotations=[],
    )

    # Validation image 1.
    create_sample(
        split="val",
        image_name="001",
        width=640,
        height=480,
        color="purple",
        annotations=[
            (0, 0.50, 0.50, 0.25, 0.20),
            (1, 0.80, 0.40, 0.05, 0.10),
        ],
    )

    # Validation image 2.
    create_sample(
        split="val",
        image_name="002",
        width=1280,
        height=720,
        color="orange",
        annotations=[
            (2, 0.50, 0.60, 0.40, 0.30),
        ],
    )

    # Unlabeled source pool image.
    create_sample(
        split="pool",
        image_name="001",
        width=1920,
        height=1080,
        color="black",
        annotations=[],
        is_labeled=False,
    )

    config = {
        "format": "yolo",
        "dataset_id": "profiling_demo",
        "name": "Profiling Demo Dataset",
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "pool": "images/pool",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }

    config_path = ROOT / "data.yaml"

    config_path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    return config_path


# ==========================================================
# 3. Save JSON Artifacts
# ==========================================================

def save_json(
    path: Path,
    content: dict,
) -> None:
    """
    Save a JSON-compatible dictionary.
    """

    path.write_text(
        json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# ==========================================================
# 4. Main Pipeline
# ==========================================================

def main() -> None:

    config_path = create_demo_dataset()

    # Step 1: Load the external dataset.
    #
    # The pool intentionally contains unlabeled images.
    dataset = load_dataset(
        config_path,
        missing_label_policy="unlabeled",
    )

    save_json(
        ROOT / "canonical.json",
        dataset.model_dump(mode="json"),
    )

    # Step 2: Validate the canonical dataset.
    validation = validate_dataset(dataset)

    save_json(
        ROOT / "validation_report.json",
        validation.to_summary(),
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

    # Step 3: Profile the dataset.
    config = ProfileConfig(
        relative_small_threshold=0.02,
        relative_large_threshold=0.15,
        spatial_grid_size=3,
    )

    profile = profile_dataset(
        dataset,
        config=config,
    )

    # Step 4: Save the complete statistical artifact.
    save_json(
        ROOT / "dataset_profile.json",
        profile.model_dump(mode="json"),
    )

    # Step 5: Generate a compact training observation.
    observation = profile.to_summary(
        split="train"
    )

    save_json(
        ROOT / "agent_observation.json",
        observation,
    )

    # Step 6: Print the training profile.
    train = profile.get_split_profile("train")

    if train is None:
        raise RuntimeError(
            "Training profile is missing"
        )

    print("=" * 60)
    print("VisionForge Dataset Profiler")
    print("=" * 60)

    print("Dataset:", profile.dataset_name)

    print("Validation:", validation.is_valid)

    print(
        "Total images:",
        profile.image_profile.total_images,
    )

    print(
        "Total usable objects:",
        profile.object_profile.usable_annotations,
    )

    print("\nTRAINING PROFILE")

    print(
        "Images:",
        train.image_profile.total_images,
    )

    print(
        "Objects:",
        train.object_profile.usable_annotations,
    )

    print(
        "Background images:",
        train.image_profile.background_images,
    )

    print(
        "Background fraction:",
        train.image_profile.background_fraction,
    )

    print(
        "Mean objects/image:",
        train.object_profile.objects_per_image.mean,
    )

    print("\nCLASS DISTRIBUTION")

    for item in train.class_distribution.classes:

        print(
            f"  {item.class_name}: "
            f"objects={item.object_count}, "
            f"images={item.image_count}"
        )

    print(
        "\nImbalance ratio:",
        train.class_distribution.imbalance_ratio,
    )

    print(
        "Normalized entropy:",
        train.class_distribution.normalized_entropy,
    )

    print("\nRELATIVE OBJECT SIZE")

    size = (
        train.object_profile
        .relative_size_distribution
    )

    print("Small:", size.small)
    print("Medium:", size.medium)
    print("Large:", size.large)

    print("\nSPATIAL DISTRIBUTION")

    for row in train.spatial_profile.counts:

        print(row)

    # Step 7: Verify expected synthetic statistics.
    assert profile.image_profile.total_images == 7

    assert (
        profile.object_profile.usable_annotations
        == 9
    )

    assert train.image_profile.total_images == 4

    assert (
        train.object_profile.usable_annotations
        == 6
    )

    assert (
        train.image_profile.background_images
        == 1
    )

    assert (
        train.object_profile.objects_per_image.mean
        == 1.5
    )

    assert (
        train.class_distribution.imbalance_ratio
        == 3.0
    )

    assert size.small == 3
    assert size.medium == 2
    assert size.large == 1

    pool = profile.get_split_profile("pool")

    assert pool is not None

    assert pool.image_profile.unlabeled_images == 1

    assert pool.image_profile.background_images == 0

    assert (
        pool.object_profile.objects_per_image.mean
        is None
    )

    print("\nArtifacts saved to:", ROOT)

    print("=" * 60)

    print("All profiler demo checks passed.")


if __name__ == "__main__":
    main()
