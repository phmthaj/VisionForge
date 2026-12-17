
"""
VisionForge - COCO128 Dataset Preparation
=========================================

Purpose
-------
Prepare the original COCO128 dataset for end-to-end
VisionForge object detection integration testing.

Responsibilities
----------------
1. Discover original COCO128 images and annotations.
2. Handle missing annotation files as background images.
3. Create independent training and validation splits.
4. Ensure all observed classes are covered by training.
5. Remap class IDs into a contiguous index space.
6. Preserve image-label correspondence.
7. Generate a VisionForge-compatible dataset YAML.
8. Save dataset preparation statistics.

Important
---------
Missing labels are treated as background images only
for this COCO128 smoke test.

This assumption should not be applied automatically
to arbitrary user-provided datasets.

The original COCO128 dataset remains unchanged.
"""

import json
import random
import shutil

from pathlib import Path

import yaml


# ==========================================================
# 1. Configuration
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = PROJECT_ROOT / "datasets" / "coco128"

OUTPUT = PROJECT_ROOT / "datasets" / "coco128_vf"

IMAGE_DIR = SOURCE / "images" / "train2017"

LABEL_DIR = SOURCE / "labels" / "train2017"

SEED = 42

TRAIN_RATIO = 100 / 128

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# Standard COCO 80-class names.

COCO_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


# ==========================================================
# 2. Discover source images
# ==========================================================

def discover_images():
    """
    Discover all supported image files in the
    original COCO128 image directory.
    """

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Label directory not found: {LABEL_DIR}"
        )

    images = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(images) < 2:
        raise RuntimeError(
            "At least two images are required"
        )

    # YOLO label filenames are derived from image stems.
    # Duplicate stems would create ambiguous labels.

    stems = [image.stem for image in images]

    if len(stems) != len(set(stems)):
        raise RuntimeError(
            "Duplicate image filename stems detected"
        )

    return images


# ==========================================================
# 3. Read source annotations
# ==========================================================

def read_labels(image_path):
    """
    Read YOLO annotations for a source image.

    Missing annotation files are treated as background
    images for this specific COCO128 smoke test.

    Returns
    -------
    list[str]
        Non-empty annotation lines.
    """

    label_path = (
        LABEL_DIR / f"{image_path.stem}.txt"
    )

    # IMPORTANT:
    # COCO128 contains images without label files.
    # Return an empty annotation list instead of
    # raising FileNotFoundError.

    if not label_path.is_file():
        return []

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    return [
        line.strip()
        for line in lines
        if line.strip()
    ]


def get_image_classes(label_lines):
    """
    Extract original COCO class IDs from YOLO labels.

    Each YOLO detection annotation must contain:

        class_id center_x center_y width height
    """

    class_ids = set()

    for line in label_lines:

        fields = line.split()

        if len(fields) != 5:
            raise ValueError(
                f"Invalid YOLO annotation: {line}"
            )

        class_id = int(fields[0])

        if not 0 <= class_id < len(COCO_NAMES):
            raise ValueError(
                f"Invalid COCO class ID: {class_id}"
            )

        class_ids.add(class_id)

    return class_ids


def load_annotations(images):
    """
    Load annotations once and cache them in memory.

    This avoids repeatedly reading the same label
    files during splitting and dataset export.
    """

    annotations = {}

    missing_labels = []

    for image in images:

        label_path = (
            LABEL_DIR / f"{image.stem}.txt"
        )

        if not label_path.is_file():

            missing_labels.append(image.name)

            print(
                f"[WARNING] Missing label: "
                f"{image.name}. "
                f"Treating as background."
            )

        annotations[image] = read_labels(image)

    return annotations, missing_labels


# ==========================================================
# 4. Create independent dataset splits
# ==========================================================

def split_dataset(images, annotations):
    """
    Create deterministic training and validation splits.

    A greedy class coverage procedure first reserves
    training images that cover every observed class.

    Remaining training capacity is filled randomly
    using a fixed seed.

    All remaining images become validation samples.
    """

    shuffled_images = list(images)

    rng = random.Random(SEED)

    rng.shuffle(shuffled_images)

    image_classes = {
        image: get_image_classes(
            annotations[image]
        )
        for image in shuffled_images
    }

    observed_classes = set().union(
        *image_classes.values()
    )

    if not observed_classes:
        raise RuntimeError(
            "Dataset contains no object annotations"
        )

    uncovered = observed_classes.copy()

    remaining = shuffled_images.copy()

    train = []

    # ------------------------------------------------------
    # Step 1: Guarantee training class coverage.
    # ------------------------------------------------------

    while uncovered:

        if not remaining:
            raise RuntimeError(
                "Unable to cover all observed classes"
            )

        selected = max(
            remaining,
            key=lambda image: len(
                image_classes[image] & uncovered
            ),
        )

        newly_covered = (
            image_classes[selected] & uncovered
        )

        if not newly_covered:
            raise RuntimeError(
                "Class coverage selection failed"
            )

        train.append(selected)

        remaining.remove(selected)

        uncovered -= newly_covered

    # ------------------------------------------------------
    # Step 2: Fill remaining training capacity.
    # ------------------------------------------------------

    target_size = int(
        len(images) * TRAIN_RATIO
    )

    if len(train) > target_size:
        raise RuntimeError(
            "Training split is too small to "
            "cover every observed class"
        )

    additional = target_size - len(train)

    train.extend(
        remaining[:additional]
    )

    val = remaining[additional:]

    # ------------------------------------------------------
    # Step 3: Validate split integrity.
    # ------------------------------------------------------

    if not train:
        raise RuntimeError(
            "Training split is empty"
        )

    if not val:
        raise RuntimeError(
            "Validation split is empty"
        )

    if set(train) & set(val):
        raise RuntimeError(
            "Train/validation overlap detected"
        )

    if set(train) | set(val) != set(images):
        raise RuntimeError(
            "Some source images were lost during splitting"
        )

    train_classes = set().union(
        *(image_classes[image] for image in train)
    )

    val_classes = set().union(
        *(image_classes[image] for image in val)
    )

    if train_classes != observed_classes:
        raise RuntimeError(
            "Training split does not cover all classes"
        )

    if not val_classes.issubset(train_classes):
        raise RuntimeError(
            "Validation contains unseen training classes"
        )

    return train, val, observed_classes


# ==========================================================
# 5. Build contiguous class mapping
# ==========================================================

def build_class_mapping(observed_classes):
    """
    Map original COCO class IDs into contiguous
    VisionForge class IDs.

    Example
    -------
    Original IDs:
        0, 2, 5

    Remapped IDs:
        0, 1, 2
    """

    class_mapping = {
        old_id: new_id
        for new_id, old_id in enumerate(
            sorted(observed_classes)
        )
    }

    names = {
        new_id: COCO_NAMES[old_id]
        for old_id, new_id in class_mapping.items()
    }

    return class_mapping, names


# ==========================================================
# 6. Export dataset split
# ==========================================================

def write_split(
    images,
    split,
    class_mapping,
    annotations,
):
    """
    Copy source images and write remapped YOLO labels.

    Background images receive empty annotation files
    so that the VisionForge Dataset Loader can
    distinguish them from unlabeled images.
    """

    image_dir = (
        OUTPUT / "images" / split
    )

    label_dir = (
        OUTPUT / "labels" / split
    )

    image_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    label_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_objects = 0

    background_images = 0

    for image_path in images:

        # --------------------------------------------------
        # Copy original image.
        # --------------------------------------------------

        shutil.copy2(
            image_path,
            image_dir / image_path.name,
        )

        # --------------------------------------------------
        # Remap annotation class identifiers.
        # --------------------------------------------------

        converted_labels = []

        for line in annotations[image_path]:

            fields = line.split()

            old_class_id = int(fields[0])

            new_class_id = class_mapping[
                old_class_id
            ]

            # Preserve normalized bounding box coordinates.
            # Only the class identifier is modified.

            fields[0] = str(new_class_id)

            converted_labels.append(
                " ".join(fields)
            )

        # --------------------------------------------------
        # Record split statistics.
        # --------------------------------------------------

        total_objects += len(
            converted_labels
        )

        if not converted_labels:
            background_images += 1

        # --------------------------------------------------
        # Write label file.
        #
        # An empty list produces an empty .txt file.
        # --------------------------------------------------

        output_label = (
            label_dir / f"{image_path.stem}.txt"
        )

        content = "\n".join(
            converted_labels
        )

        if content:
            content += "\n"

        output_label.write_text(
            content,
            encoding="utf-8",
        )

    return {
        "images": len(images),
        "objects": total_objects,
        "background_images": background_images,
        "foreground_images": (
            len(images) - background_images
        ),
    }


# ==========================================================
# 7. Generate dataset configuration
# ==========================================================

def write_dataset_config(names):
    """
    Generate a dataset YAML compatible with the
    VisionForge YOLO Dataset Loader.
    """

    config = {
        "format": "yolo",

        "dataset_id": "coco128_vf",

        "name": "COCO128 VisionForge",

        "path": ".",

        "train": "images/train",

        "val": "images/val",

        "nc": len(names),

        "names": names,
    }

    config_path = OUTPUT / "data.yaml"

    config_path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    return config_path


# ==========================================================
# 8. Verify exported dataset
# ==========================================================

def verify_output(train, val):
    """
    Verify that every exported image has a
    corresponding annotation file.

    Empty annotation files are valid.
    """

    for split, images in (
        ("train", train),
        ("val", val),
    ):

        for image in images:

            image_path = (
                OUTPUT
                / "images"
                / split
                / image.name
            )

            label_path = (
                OUTPUT
                / "labels"
                / split
                / f"{image.stem}.txt"
            )

            if not image_path.is_file():
                raise FileNotFoundError(
                    image_path
                )

            if not label_path.is_file():
                raise FileNotFoundError(
                    label_path
                )


# ==========================================================
# 9. Main preparation pipeline
# ==========================================================

def main():

    print("=" * 60)
    print("VisionForge - COCO128 Preparation")
    print("=" * 60)

    # ------------------------------------------------------
    # Step 1: Protect existing dataset.
    # ------------------------------------------------------

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}. "
            f"Rename or remove it before preparing again."
        )

    # ------------------------------------------------------
    # Step 2: Discover source images.
    # ------------------------------------------------------

    print("\n[1/7] Discovering source images")

    images = discover_images()

    print(
        "Source images:",
        len(images),
    )

    # ------------------------------------------------------
    # Step 3: Load annotations.
    # ------------------------------------------------------

    print("\n[2/7] Loading annotations")

    annotations, missing_labels = (
        load_annotations(images)
    )

    print(
        "Missing annotation files:",
        len(missing_labels),
    )

    # ------------------------------------------------------
    # Step 4: Create independent splits.
    # ------------------------------------------------------

    print("\n[3/7] Creating dataset splits")

    train, val, observed_classes = (
        split_dataset(
            images,
            annotations,
        )
    )

    print("Training images:", len(train))

    print("Validation images:", len(val))

    print(
        "Observed classes:",
        len(observed_classes),
    )

    # ------------------------------------------------------
    # Step 5: Build class mapping.
    # ------------------------------------------------------

    print("\n[4/7] Building class mapping")

    class_mapping, names = (
        build_class_mapping(
            observed_classes
        )
    )

    # ------------------------------------------------------
    # Step 6: Export images and annotations.
    # ------------------------------------------------------

    print("\n[5/7] Exporting dataset")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    train_stats = write_split(
        images=train,
        split="train",
        class_mapping=class_mapping,
        annotations=annotations,
    )

    val_stats = write_split(
        images=val,
        split="val",
        class_mapping=class_mapping,
        annotations=annotations,
    )

    # ------------------------------------------------------
    # Step 7: Save dataset configuration and metadata.
    # ------------------------------------------------------

    print("\n[6/7] Saving configuration")

    config_path = write_dataset_config(
        names
    )

    mapping_path = (
        OUTPUT / "class_mapping.yaml"
    )

    mapping_path.write_text(
        yaml.safe_dump(
            class_mapping,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    report = {
        "dataset_id": "coco128_vf",

        "source": str(SOURCE),

        "seed": SEED,

        "total_images": len(images),

        "num_classes": len(names),

        "missing_label_count": len(
            missing_labels
        ),

        "missing_label_images": missing_labels,

        "missing_label_policy": "background",

        "train": train_stats,

        "val": val_stats,

        "class_mapping": class_mapping,

        "class_names": names,

        "train_image_names": [
            image.name
            for image in train
        ],

        "val_image_names": [
            image.name
            for image in val
        ],
    }

    report_path = (
        OUTPUT / "preparation_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------
    # Step 8: Verify exported dataset.
    # ------------------------------------------------------

    print("\n[7/7] Verifying output")

    verify_output(
        train,
        val,
    )

    # ------------------------------------------------------
    # Step 9: Print preparation summary.
    # ------------------------------------------------------

    print("\n" + "=" * 60)

    print("COCO128 preparation completed")

    print("=" * 60)

    print(
        "Total images:",
        len(images),
    )

    print(
        "Training images:",
        len(train),
    )

    print(
        "Validation images:",
        len(val),
    )

    print(
        "Observed classes:",
        len(names),
    )

    print(
        "Training objects:",
        train_stats["objects"],
    )

    print(
        "Validation objects:",
        val_stats["objects"],
    )

    print(
        "Background images:",
        train_stats["background_images"]
        + val_stats["background_images"],
    )

    print(
        "Missing label files:",
        len(missing_labels),
    )

    print(
        "Dataset config:",
        config_path,
    )

    print(
        "Preparation report:",
        report_path,
    )

    print("\nDataset is ready for VisionForge.")


if __name__ == "__main__":
    main()
