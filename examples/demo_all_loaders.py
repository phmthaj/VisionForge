
"""
VisionForge - Dataset Loader Integration Demo
==============================================

Create small synthetic YOLO, COCO, and Pascal VOC
datasets and verify that all three loaders produce
equivalent canonical bounding boxes.

This demo does not require downloading any datasets
or training any models.
"""

import json

from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from visionforge.tasks.object_detection.data import (
    load_dataset,
)


# ==========================================================
# 1. Shared Demo Configuration
# ==========================================================

ROOT = Path("datasets/demo_formats")

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

EXPECTED_BOX = (
    192.0,
    96.0,
    448.0,
    384.0,
)


def create_image(path: Path) -> None:
    """
    Create a synthetic image containing a red rectangle.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = Image.new(
        "RGB",
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        color="white",
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (192, 96, 447, 383),
        fill="red",
    )

    image.save(path)


def write_yaml(
    path: Path,
    config: dict,
) -> None:
    """
    Write a dataset configuration file.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
        )


# ==========================================================
# 2. Create YOLO Dataset
# ==========================================================

def create_yolo_dataset() -> Path:
    """
    Create a minimal YOLO detection dataset.
    """

    root = ROOT / "yolo"

    image_path = root / "images/train/001.jpg"
    label_path = root / "labels/train/001.txt"

    create_image(image_path)

    label_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Normalized center-based bounding box.
    label_path.write_text(
        "0 0.5 0.5 0.4 0.6\n",
        encoding="utf-8",
    )

    config_path = root / "data.yaml"

    write_yaml(
        config_path,
        {
            "format": "yolo",
            "name": "YOLO Demo",
            "path": ".",
            "train": "images/train",
            "nc": 1,
            "names": ["object"],
        },
    )

    return config_path


# ==========================================================
# 3. Create COCO Dataset
# ==========================================================

def create_coco_dataset() -> Path:
    """
    Create a minimal COCO detection dataset.

    Category ID 17 is deliberately used to verify
    that non-contiguous category IDs are remapped.
    """

    root = ROOT / "coco"

    image_path = root / "train2017/001.jpg"

    create_image(image_path)

    annotation_path = (
        root / "annotations/instances_train2017.json"
    )

    annotation_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    document = {
        "images": [
            {
                "id": 100,
                "file_name": "001.jpg",
                "width": IMAGE_WIDTH,
                "height": IMAGE_HEIGHT,
            }
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 100,
                "category_id": 17,
                "bbox": [192, 96, 256, 288],
                "area": 256 * 288,
                "iscrowd": 0,
            }
        ],
        "categories": [
            {
                "id": 17,
                "name": "object",
            }
        ],
    }

    annotation_path.write_text(
        json.dumps(document, indent=2),
        encoding="utf-8",
    )

    config_path = root / "data.yaml"

    write_yaml(
        config_path,
        {
            "format": "coco",
            "name": "COCO Demo",
            "path": ".",
            "train": {
                "images": "train2017",
                "annotations": (
                    "annotations/instances_train2017.json"
                ),
            },
        },
    )

    return config_path


# ==========================================================
# 4. Create Pascal VOC Dataset
# ==========================================================

def create_voc_dataset() -> Path:
    """
    Create a minimal Pascal VOC detection dataset.
    """

    root = ROOT / "voc"

    image_path = root / "JPEGImages/001.jpg"

    create_image(image_path)

    annotation_path = root / "Annotations/001.xml"

    annotation_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Traditional VOC uses 1-based inclusive coordinates.
    annotation_path.write_text(
        """
<annotation>
    <filename>001.jpg</filename>

    <size>
        <width>640</width>
        <height>480</height>
        <depth>3</depth>
    </size>

    <object>
        <name>object</name>
        <difficult>0</difficult>

        <bndbox>
            <xmin>193</xmin>
            <ymin>97</ymin>
            <xmax>448</xmax>
            <ymax>384</ymax>
        </bndbox>
    </object>
</annotation>
""".strip(),
        encoding="utf-8",
    )

    split_path = root / "ImageSets/Main/train.txt"

    split_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_path.write_text(
        "001\n",
        encoding="utf-8",
    )

    config_path = root / "data.yaml"

    write_yaml(
        config_path,
        {
            "format": "voc",
            "name": "VOC Demo",
            "path": ".",
            "images": "JPEGImages",
            "annotations": "Annotations",
            "one_based": True,
            "train": "ImageSets/Main/train.txt",
            "names": ["object"],
        },
    )

    return config_path


# ==========================================================
# 5. Verify Canonical Dataset
# ==========================================================

def verify_dataset(config_path: Path) -> None:
    """
    Load a dataset and verify its canonical representation.
    """

    dataset = load_dataset(config_path)

    assert len(dataset.samples) == 1
    assert len(dataset.classes) == 1

    sample = dataset.samples[0]

    assert len(sample.annotations) == 1

    annotation = sample.annotations[0]

    # All formats must produce canonical class ID zero.
    assert annotation.class_id == 0

    bbox = annotation.bbox

    actual_box = (
        bbox.xmin,
        bbox.ymin,
        bbox.xmax,
        bbox.ymax,
    )

    # Compare coordinates with numerical tolerance.
    for actual, expected in zip(
        actual_box,
        EXPECTED_BOX,
    ):

        assert abs(actual - expected) < 1e-6

    print("=" * 50)
    print("Dataset:", dataset.name)
    print("Format:", dataset.source_format)
    print("Images:", len(dataset.samples))
    print("Classes:", len(dataset.classes))
    print("Objects:", len(sample.annotations))
    print("Canonical class ID:", annotation.class_id)
    print("Canonical bounding box:", actual_box)
    print("Verification: PASSED")

    # Save canonical JSON for manual inspection.
    output_path = config_path.parent / "canonical.json"

    output_path.write_text(
        dataset.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print("Saved to:", output_path)


# ==========================================================
# 6. Main Entry Point
# ==========================================================

def main() -> None:
    """
    Generate and verify all supported dataset formats.
    """

    configs = [
        create_yolo_dataset(),
        create_coco_dataset(),
        create_voc_dataset(),
    ]

    for config_path in configs:
        verify_dataset(config_path)

    print("=" * 50)
    print("All dataset loader checks passed.")


if __name__ == "__main__":
    main()
