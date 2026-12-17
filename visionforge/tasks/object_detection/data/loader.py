
"""
VisionForge - Object Detection Dataset Loaders
==============================================

Purpose
-------
Load external object detection datasets and convert them
into VisionForge's canonical DetectionDataset schema.

Supported formats
-----------------
1. YOLO Object Detection.
2. COCO Instance Detection.
3. Pascal VOC Object Detection.

Architecture
------------
BaseDatasetLoader:
    Defines the common loader interface and provides
    reusable dataset loading utilities.

YOLODatasetLoader:
    Reads normalized bounding boxes from TXT files.

COCODatasetLoader:
    Reads images, annotations, and categories from JSON.

VOCDatasetLoader:
    Reads image annotations from XML files.

Dataset Loader Factory:
    Selects and constructs the appropriate loader.

Unified Entry Point:
    load_dataset() provides a common public interface
    for downstream modules and future agent tools.

Design principles
-----------------
- Every loader returns the same canonical schema.
- Original dataset files are never modified.
- Dataset-specific parsing logic is isolated.
- Class mappings remain consistent across dataset splits.
- Invalid annotations are rejected explicitly.
- Image pixels are not retained in memory.
- File paths are checked against the declared dataset root.

"""

import json

from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Literal

import yaml
from PIL import Image
from defusedxml import ElementTree as ET

from .converter import (
    yolo_to_xyxy,
    coco_to_xyxy,
    voc_to_xyxy,
)

from .schemas import (
    Annotation,
    ClassDefinition,
    DatasetSplit,
    DetectionDataset,
    ImageSample,
)


# ==========================================================
# 1. Abstract Base Dataset Loader
# ==========================================================

class BaseDatasetLoader(ABC):
    """
    Abstract interface for object detection dataset loaders.

    Every concrete loader must implement load() and return
    a canonical DetectionDataset.

    Common filesystem and schema construction utilities
    are implemented here to reduce code duplication.
    """

    SUPPORTED_SPLITS = (
        "train",
        "val",
        "test",
        "pool",
    )

    IMAGE_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }

    @abstractmethod
    def load(
        self,
        config_path: str | Path,
    ) -> DetectionDataset:
        """
        Load an external dataset from its configuration.

        All concrete loaders must implement this method.
        """

        raise NotImplementedError

    # ------------------------------------------------------
    # Configuration Utilities
    # ------------------------------------------------------

    @staticmethod
    def _read_config(
        config_path: str | Path,
    ) -> tuple[Path, dict]:
        """
        Read a YAML configuration and resolve its dataset root.

        Relative dataset roots are resolved against the
        directory containing the YAML configuration.
        """

        config_path = Path(
            config_path
        ).expanduser().resolve()

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Configuration not found: {config_path}"
            )

        # safe_load prevents arbitrary Python object
        # construction from YAML content.
        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError(
                "Dataset configuration must be a mapping"
            )

        raw_root = config.get("path", ".")

        if not isinstance(raw_root, str):
            raise ValueError(
                "Dataset root must be a string"
            )

        root_dir = Path(raw_root).expanduser()

        if not root_dir.is_absolute():
            root_dir = config_path.parent / root_dir

        root_dir = root_dir.resolve()

        if not root_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset root not found: {root_dir}"
            )

        return root_dir, config

    # ------------------------------------------------------
    # Filesystem Utilities
    # ------------------------------------------------------

    @staticmethod
    def _resolve_path(
        root_dir: Path,
        path: str | Path,
    ) -> Path:
        """
        Resolve a path inside the declared dataset root.

        Reject paths that escape the dataset root through
        directory traversal or symbolic links.

        This is a basic boundary check, not a complete
        filesystem security sandbox.
        """

        resolved_path = (
            root_dir / path
        ).resolve()

        if not resolved_path.is_relative_to(root_dir):
            raise ValueError(
                f"Path is outside dataset root: "
                f"{resolved_path}"
            )

        return resolved_path

    @staticmethod
    def _read_image_size(
        image_path: Path,
    ) -> tuple[int, int]:
        """
        Read image dimensions using Pillow.

        Image pixels are not retained in memory.
        Full image integrity validation is delegated
        to the Dataset Validator.
        """

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:

            with Image.open(image_path) as image:
                return image.size

        except (OSError, ValueError) as error:

            raise ValueError(
                f"Unable to read image: {image_path}"
            ) from error

    # ------------------------------------------------------
    # Class Definition Utilities
    # ------------------------------------------------------

    @staticmethod
    def _classes_from_names(
        names: list | dict,
    ) -> list[ClassDefinition]:
        """
        Convert class names into canonical class definitions.

        Supported representations:

            names: ["car", "person"]

        or:

            names:
              0: car
              1: person

        Class IDs must be contiguous and start from zero.
        """

        if isinstance(names, list):

            entries = list(enumerate(names))

        elif isinstance(names, dict):

            entries = []

            for raw_id, name in names.items():

                if type(raw_id) is int:
                    class_id = raw_id

                elif (
                    isinstance(raw_id, str)
                    and raw_id.isdecimal()
                ):
                    class_id = int(raw_id)

                else:
                    raise ValueError(
                        f"Invalid class ID: {raw_id}"
                    )

                entries.append((class_id, name))

        else:
            raise ValueError(
                "Class names must be a list or mapping"
            )

        if not entries:
            raise ValueError(
                "Dataset must contain at least one class"
            )

        # Sort class definitions by their numeric IDs.
        entries.sort(key=lambda item: item[0])

        actual_ids = [
            class_id
            for class_id, _ in entries
        ]

        expected_ids = list(range(len(entries)))

        if actual_ids != expected_ids:
            raise ValueError(
                "Class IDs must be contiguous from zero"
            )

        classes = []

        for class_id, name in entries:

            if (
                not isinstance(name, str)
                or not name.strip()
            ):
                raise ValueError(
                    f"Invalid class name: {name}"
                )

            classes.append(
                ClassDefinition(
                    class_id=class_id,
                    name=name.strip(),
                )
            )

        # Reject duplicate semantic class names.
        class_names = [
            item.name
            for item in classes
        ]

        if len(class_names) != len(set(class_names)):
            raise ValueError(
                "Duplicate class names"
            )

        return classes

    # ------------------------------------------------------
    # Canonical Schema Construction
    # ------------------------------------------------------

    @staticmethod
    def _build_sample(
        root_dir: Path,
        image_path: Path,
        width: int,
        height: int,
        split: DatasetSplit,
        annotations: list[Annotation],
        is_labeled: bool = True,
    ) -> ImageSample:
        """
        Construct a canonical image sample.

        Relative image paths are used as deterministic
        image IDs to avoid filename collisions.
        """

        relative_path = image_path.relative_to(
            root_dir
        ).as_posix()

        return ImageSample(
            image_id=relative_path,
            file_path=relative_path,
            width=width,
            height=height,
            split=split,
            annotations=tuple(annotations),
            is_labeled=is_labeled,
        )

    def _build_dataset(
        self,
        root_dir: Path,
        config: dict,
        source_format: str,
        classes: list[ClassDefinition],
        samples: list[ImageSample],
    ) -> DetectionDataset:
        """
        Construct and validate the canonical dataset.

        Detect repeated image paths and invalid class
        references before constructing DetectionDataset.

        Content-based duplicate detection is performed
        later by the Dataset Validator.
        """

        if not samples:
            raise ValueError(
                "Dataset contains no images"
            )

        seen_paths = {}

        valid_class_ids = {
            item.class_id
            for item in classes
        }

        for sample in samples:

            # Prevent one physical image path from
            # appearing in multiple dataset splits.
            resolved_path = self._resolve_path(
                root_dir,
                sample.file_path,
            )

            if resolved_path in seen_paths:
                raise ValueError(
                    f"Duplicate image path: "
                    f"{resolved_path}. "
                    f"Splits: "
                    f"{seen_paths[resolved_path]} "
                    f"and {sample.split}"
                )

            seen_paths[resolved_path] = sample.split

            # Validate all annotation class references.
            for annotation in sample.annotations:

                if annotation.class_id not in valid_class_ids:
                    raise ValueError(
                        f"Unknown class ID "
                        f"{annotation.class_id} "
                        f"in {sample.file_path}"
                    )

        return DetectionDataset(
            dataset_id=config.get(
                "dataset_id",
                root_dir.name,
            ),
            name=config.get(
                "name",
                root_dir.name,
            ),
            root_dir=str(root_dir),
            source_format=source_format,
            classes=tuple(classes),
            samples=tuple(samples),
        )


# ==========================================================
# 2. YOLO Dataset Loader
# ==========================================================

class YOLODatasetLoader(BaseDatasetLoader):
    """
    Load directory-based YOLO object detection datasets.

    Expected annotation format:

        class_id cx cy width height

    Bounding box coordinates must be normalized.

    Supported directory structure:

        dataset/
            data.yaml
            images/
                train/
                val/
                test/
                pool/
            labels/
                train/
                val/
                test/
                pool/

    Missing annotation files are handled according to
    an explicitly configured missing-label policy.
    """

    def __init__(
        self,
        missing_label_policy: Literal[
            "error",
            "background",
            "unlabeled",
        ] = "error",
    ):
        """
        Configure missing annotation handling.

        error:
            Reject images with missing label files.

        background:
            Treat missing labels as labeled negative images.

        unlabeled:
            Treat missing labels as unlabeled images.
            Only permitted in the pool split.
        """

        valid_policies = {
            "error",
            "background",
            "unlabeled",
        }

        if missing_label_policy not in valid_policies:
            raise ValueError(
                f"Invalid missing-label policy: "
                f"{missing_label_policy}"
            )

        self.missing_label_policy = missing_label_policy

    # ------------------------------------------------------
    # Main Loading Pipeline
    # ------------------------------------------------------

    def load(
        self,
        config_path: str | Path,
    ) -> DetectionDataset:
        """
        Load a YOLO dataset into the canonical schema.
        """

        # Step 1: Read configuration and dataset root.
        root_dir, config = self._read_config(
            config_path
        )

        # Step 2: Load class definitions.
        classes = self._classes_from_names(
            config.get("names")
        )

        # Verify the optional YOLO class count.
        if "nc" in config:

            if (
                type(config["nc"]) is not int
                or config["nc"] != len(classes)
            ):
                raise ValueError(
                    "nc does not match the class count"
                )

        samples = []

        # Step 3: Load all configured dataset splits.
        for split in self.SUPPORTED_SPLITS:

            split_config = config.get(split)

            if split_config is None:
                continue

            image_paths = self._discover_images(
                root_dir,
                split_config,
            )

            for image_path in image_paths:

                sample = self._load_image(
                    root_dir=root_dir,
                    image_path=image_path,
                    split=split,
                )

                samples.append(sample)

        # Step 4: Construct the canonical dataset.
        return self._build_dataset(
            root_dir=root_dir,
            config=config,
            source_format="yolo",
            classes=classes,
            samples=samples,
        )

    # ------------------------------------------------------
    # Image Discovery
    # ------------------------------------------------------

    def _discover_images(
        self,
        root_dir: Path,
        split_config: str | list[str],
    ) -> list[Path]:
        """
        Discover image files recursively.

        A split may contain a single directory or
        a list of directories.

        Text-file manifests are not supported yet.
        """

        if isinstance(split_config, str):
            directories = [split_config]

        elif isinstance(split_config, list):
            directories = split_config

        else:
            raise ValueError(
                "YOLO split must be a directory "
                "or list of directories"
            )

        image_paths = []

        for directory_name in directories:

            if not isinstance(directory_name, str):
                raise ValueError(
                    "Directory path must be a string"
                )

            directory = self._resolve_path(
                root_dir,
                directory_name,
            )

            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Image directory not found: {directory}"
                )

            discovered = []

            for path in directory.rglob("*"):

                if (
                    path.is_file()
                    and path.suffix.lower()
                    in self.IMAGE_EXTENSIONS
                ):

                    # Check symbolic link targets.
                    self._resolve_path(root_dir, path)

                    discovered.append(path)

            if not discovered:
                raise ValueError(
                    f"No images found in {directory}"
                )

            image_paths.extend(discovered)

        if not image_paths:
            raise ValueError(
                "YOLO split contains no images"
            )

        # Deterministic ordering improves reproducibility.
        return sorted(image_paths)

    # ------------------------------------------------------
    # Annotation Path Resolution
    # ------------------------------------------------------

    def _get_label_path(
        self,
        root_dir: Path,
        image_path: Path,
    ) -> Path:
        """
        Map an image path to its YOLO annotation path.

        Example:

            images/train/001.jpg

        becomes:

            labels/train/001.txt
        """

        relative_path = image_path.relative_to(
            root_dir
        )

        parts = list(relative_path.parts)

        # Find the final directory named 'images'.
        indices = [
            index
            for index, part in enumerate(parts[:-1])
            if part == "images"
        ]

        if not indices:
            raise ValueError(
                f"Cannot resolve label path: {image_path}"
            )

        parts[indices[-1]] = "labels"

        label_path = root_dir.joinpath(
            *parts
        ).with_suffix(".txt")

        return self._resolve_path(
            root_dir,
            label_path,
        )

    # ------------------------------------------------------
    # Annotation Parsing
    # ------------------------------------------------------

    def _load_annotations(
        self,
        label_path: Path,
        width: int,
        height: int,
        split: DatasetSplit,
    ) -> tuple[list[Annotation], bool]:
        """
        Parse one YOLO annotation file.

        Returns
        -------
        tuple
            List of canonical annotations and a boolean
            indicating whether the image is labeled.
        """

        # Handle missing annotation files explicitly.
        if not label_path.exists():

            if self.missing_label_policy == "background":
                return [], True

            if self.missing_label_policy == "unlabeled":

                if split != "pool":
                    raise ValueError(
                        "Unlabeled images are only "
                        "allowed in the pool split"
                    )

                return [], False

            raise FileNotFoundError(
                f"Missing label file: {label_path}"
            )

        if not label_path.is_file():
            raise ValueError(
                f"Invalid label file: {label_path}"
            )

        annotations = []

        with label_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1,
            ):

                line = line.strip()

                # Empty lines do not represent objects.
                if not line:
                    continue

                values = line.split()

                # Axis-aligned detection requires
                # exactly five values per annotation.
                if len(values) != 5:
                    raise ValueError(
                        f"Invalid YOLO annotation at "
                        f"{label_path}:{line_number}. "
                        f"Expected 5 values."
                    )

                try:

                    # Parse the class ID and normalized
                    # center-based bounding box.
                    class_id = int(values[0])

                    cx, cy, box_width, box_height = map(
                        float,
                        values[1:],
                    )

                    # Convert into canonical XYXY.
                    bbox = yolo_to_xyxy(
                        cx=cx,
                        cy=cy,
                        width=box_width,
                        height=box_height,
                        image_width=width,
                        image_height=height,
                    )

                    annotations.append(
                        Annotation(
                            class_id=class_id,
                            bbox=bbox,
                        )
                    )

                except ValueError as error:

                    raise ValueError(
                        f"{label_path}:{line_number}: "
                        f"{error}"
                    ) from error

        # An existing empty annotation file represents
        # a labeled background image.
        return annotations, True

    # ------------------------------------------------------
    # Image Sample Loading
    # ------------------------------------------------------

    def _load_image(
        self,
        root_dir: Path,
        image_path: Path,
        split: DatasetSplit,
    ) -> ImageSample:
        """
        Load image metadata and YOLO annotations.
        """

        width, height = self._read_image_size(
            image_path
        )

        label_path = self._get_label_path(
            root_dir,
            image_path,
        )

        annotations, is_labeled = (
            self._load_annotations(
                label_path=label_path,
                width=width,
                height=height,
                split=split,
            )
        )

        return self._build_sample(
            root_dir=root_dir,
            image_path=image_path,
            width=width,
            height=height,
            split=split,
            annotations=annotations,
            is_labeled=is_labeled,
        )


# ==========================================================
# 3. COCO Dataset Loader
# ==========================================================

class COCODatasetLoader(BaseDatasetLoader):
    """
    Load COCO instance detection datasets.

    COCO annotation JSON files contain:

        images:
            Image metadata and image identifiers.

        annotations:
            Object annotations linked to image IDs.

        categories:
            Category definitions.

    Original COCO category IDs may be non-contiguous.
    A global mapping converts them into contiguous
    canonical class IDs.

    Crowd and ignore flags are preserved.
    """

    def __init__(self):
        """
        Initialize the loader and its category mappings.

        These mappings can be used later when exporting
        predictions to the official COCO evaluation format.
        """

        self.category_mapping: dict[int, int] = {}
        self.reverse_category_mapping: dict[int, int] = {}

    # ------------------------------------------------------
    # Main Loading Pipeline
    # ------------------------------------------------------

    def load(
        self,
        config_path: str | Path,
    ) -> DetectionDataset:
        """
        Load all configured COCO dataset splits.
        """

        # Clear mappings from any previous dataset.
        self.category_mapping = {}
        self.reverse_category_mapping = {}

        root_dir, config = self._read_config(
            config_path
        )

        split_documents = []

        # Step 1: Read JSON documents for all splits.
        for split in self.SUPPORTED_SPLITS:

            split_config = config.get(split)

            if split_config is None:
                continue

            if not isinstance(split_config, dict):
                raise ValueError(
                    f"Invalid COCO split: {split}"
                )

            image_dir = self._resolve_path(
                root_dir,
                split_config["images"],
            )

            annotation_path = self._resolve_path(
                root_dir,
                split_config["annotations"],
            )

            if not image_dir.is_dir():
                raise FileNotFoundError(image_dir)

            document = self._read_json(
                annotation_path
            )

            is_labeled = split_config.get(
                "is_labeled",
                True,
            )

            if type(is_labeled) is not bool:
                raise ValueError(
                    "is_labeled must be a boolean"
                )

            if not is_labeled and split != "pool":
                raise ValueError(
                    "Only the pool may contain "
                    "unlabeled images"
                )

            split_documents.append(
                (
                    split,
                    image_dir,
                    document,
                    is_labeled,
                )
            )

        if not split_documents:
            raise ValueError(
                "No COCO dataset splits configured"
            )

        # Step 2: Build one consistent class mapping
        # across every dataset split.
        classes, category_mapping = self._load_classes(
            [
                document
                for _, _, document, _ in split_documents
            ]
        )

        samples = []

        # Step 3: Convert every split into canonical
        # image samples.
        for (
            split,
            image_dir,
            document,
            is_labeled,
        ) in split_documents:

            samples.extend(
                self._load_split(
                    root_dir=root_dir,
                    image_dir=image_dir,
                    document=document,
                    split=split,
                    category_mapping=category_mapping,
                    is_labeled=is_labeled,
                )
            )

        # Step 4: Construct the canonical dataset.
        dataset = self._build_dataset(
            root_dir=root_dir,
            config=config,
            source_format="coco",
            classes=classes,
            samples=samples,
        )

        # Publish mappings only after successful loading.
        self.category_mapping = category_mapping

        self.reverse_category_mapping = {
            canonical_id: original_id
            for original_id, canonical_id
            in category_mapping.items()
        }

        return dataset

    # ------------------------------------------------------
    # JSON Parsing
    # ------------------------------------------------------

    @staticmethod
    def _read_json(
        annotation_path: Path,
    ) -> dict:
        """
        Read a COCO annotation JSON document.
        """

        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)

        with annotation_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            document = json.load(file)

        if not isinstance(document, dict):
            raise ValueError(
                "COCO document must be a JSON object"
            )

        if not isinstance(document.get("images"), list):
            raise ValueError(
                "COCO document must contain an images list"
            )

        for field in ("annotations", "categories"):

            if field in document:

                if not isinstance(document[field], list):
                    raise ValueError(
                        f"COCO field '{field}' "
                        f"must be a list"
                    )

        return document

    # ------------------------------------------------------
    # Category Mapping
    # ------------------------------------------------------

    def _load_classes(
        self,
        documents: list[dict],
    ) -> tuple[
        list[ClassDefinition],
        dict[int, int],
    ]:
        """
        Build a global COCO category mapping.

        Example:

            Original IDs:  [1, 3, 17]
            Canonical IDs: [0, 1, 2]

        Sorting the original IDs ensures deterministic
        class assignment for the same category set.
        """

        categories = {}

        for document in documents:

            local_ids = set()

            for category in document.get(
                "categories",
                [],
            ):

                category_id = category["id"]
                category_name = category["name"]

                if (
                    type(category_id) is not int
                    or category_id < 0
                ):
                    raise ValueError(
                        f"Invalid COCO category ID: "
                        f"{category_id}"
                    )

                if (
                    not isinstance(category_name, str)
                    or not category_name.strip()
                ):
                    raise ValueError(
                        "Invalid COCO category name"
                    )

                category_name = category_name.strip()

                if category_id in local_ids:
                    raise ValueError(
                        f"Duplicate COCO category ID: "
                        f"{category_id}"
                    )

                local_ids.add(category_id)

                # Verify that the same category ID has
                # the same semantic meaning across splits.
                if category_id in categories:

                    if categories[category_id] != category_name:
                        raise ValueError(
                            f"Inconsistent category ID: "
                            f"{category_id}"
                        )

                categories[category_id] = category_name

        if not categories:
            raise ValueError(
                "COCO dataset contains no categories"
            )

        original_ids = sorted(categories)

        names = [
            categories[category_id]
            for category_id in original_ids
        ]

        classes = self._classes_from_names(names)

        category_mapping = {
            original_id: canonical_id
            for canonical_id, original_id
            in enumerate(original_ids)
        }

        return classes, category_mapping

    # ------------------------------------------------------
    # Annotation Indexing
    # ------------------------------------------------------

    @staticmethod
    def _index_annotations(
        document: dict,
        image_index: dict,
        category_mapping: dict[int, int],
        is_labeled: bool,
    ) -> dict:
        """
        Group annotations by their corresponding image IDs.

        Index construction requires O(M) time for M
        annotations and avoids repeatedly scanning the
        complete annotation list for every image.
        """

        if is_labeled and "annotations" not in document:
            raise ValueError(
                "Labeled COCO split is missing annotations"
            )

        raw_annotations = document.get(
            "annotations",
            [],
        )

        if not is_labeled and raw_annotations:
            raise ValueError(
                "Unlabeled split contains annotations"
            )

        annotations_by_image = defaultdict(list)

        seen_annotation_ids = set()

        # Use local category definitions when available.
        # This catches references missing from the current
        # document even if they exist in another split.
        local_categories = {
            category["id"]
            for category in document.get("categories", [])
        }

        for annotation in raw_annotations:

            annotation_id = annotation["id"]
            image_id = annotation["image_id"]
            category_id = annotation["category_id"]

            if not all(
                type(value) is int
                for value in (
                    annotation_id,
                    image_id,
                    category_id,
                )
            ):
                raise ValueError(
                    "COCO annotation IDs must be integers"
                )

            if annotation_id in seen_annotation_ids:
                raise ValueError(
                    f"Duplicate annotation ID: "
                    f"{annotation_id}"
                )

            seen_annotation_ids.add(annotation_id)

            if image_id not in image_index:
                raise ValueError(
                    f"Unknown COCO image ID: {image_id}"
                )

            if category_id not in category_mapping:
                raise ValueError(
                    f"Unknown COCO category ID: "
                    f"{category_id}"
                )

            if (
                local_categories
                and category_id not in local_categories
            ):
                raise ValueError(
                    f"Category {category_id} is missing "
                    f"from the current COCO document"
                )

            annotations_by_image[image_id].append(
                annotation
            )

        return annotations_by_image

    # ------------------------------------------------------
    # Individual Annotation Conversion
    # ------------------------------------------------------

    @staticmethod
    def _convert_annotation(
        raw_annotation: dict,
        width: int,
        height: int,
        category_mapping: dict[int, int],
    ) -> Annotation:
        """
        Convert a COCO annotation into canonical format.
        """

        bbox_values = raw_annotation["bbox"]

        if (
            not isinstance(bbox_values, list)
            or len(bbox_values) != 4
        ):
            raise ValueError(
                "COCO bbox must contain four values"
            )

        x, y, box_width, box_height = bbox_values

        bbox = coco_to_xyxy(
            x=x,
            y=y,
            width=box_width,
            height=box_height,
            image_width=width,
            image_height=height,
        )

        class_id = category_mapping[
            raw_annotation["category_id"]
        ]

        # Preserve metadata required by detection evaluators.
        iscrowd = raw_annotation.get("iscrowd", 0)
        ignore = raw_annotation.get("ignore", 0)

        for flag in (iscrowd, ignore):

            if (
                type(flag) not in (int, bool)
                or flag not in (0, 1)
            ):
                raise ValueError(
                    "COCO flags must be boolean or 0/1"
                )

        return Annotation(
            class_id=class_id,
            bbox=bbox,
            iscrowd=bool(iscrowd),
            ignore=bool(ignore),
        )

    # ------------------------------------------------------
    # Split Loading
    # ------------------------------------------------------

    def _load_split(
        self,
        root_dir: Path,
        image_dir: Path,
        document: dict,
        split: DatasetSplit,
        category_mapping: dict[int, int],
        is_labeled: bool,
    ) -> list[ImageSample]:
        """
        Convert a COCO dataset split into canonical samples.
        """

        # Step 1: Index image metadata by original image ID.
        image_index = {}

        for image_info in document["images"]:

            image_id = image_info["id"]

            if type(image_id) is not int:
                raise ValueError(
                    "COCO image ID must be an integer"
                )

            if image_id in image_index:
                raise ValueError(
                    f"Duplicate COCO image ID: {image_id}"
                )

            image_index[image_id] = image_info

        # Step 2: Associate annotations with images.
        annotations_by_image = self._index_annotations(
            document=document,
            image_index=image_index,
            category_mapping=category_mapping,
            is_labeled=is_labeled,
        )

        samples = []

        # Step 3: Construct one sample per image.
        for image_id in sorted(image_index):

            image_info = image_index[image_id]

            image_path = self._resolve_path(
                root_dir,
                image_dir / image_info["file_name"],
            )

            if not image_path.is_relative_to(image_dir):
                raise ValueError(
                    f"Image outside split directory: "
                    f"{image_path}"
                )

            # Read actual image dimensions.
            width, height = self._read_image_size(
                image_path
            )

            # Compare actual dimensions with COCO metadata.
            if (
                type(image_info["width"]) is not int
                or type(image_info["height"]) is not int
                or image_info["width"] != width
                or image_info["height"] != height
            ):
                raise ValueError(
                    f"COCO image dimension mismatch: "
                    f"{image_path}"
                )

            annotations = []

            # Step 4: Convert annotations for this image.
            for raw_annotation in annotations_by_image[
                image_id
            ]:

                try:

                    annotation = self._convert_annotation(
                        raw_annotation=raw_annotation,
                        width=width,
                        height=height,
                        category_mapping=category_mapping,
                    )

                except ValueError as error:

                    raise ValueError(
                        f"COCO annotation "
                        f"{raw_annotation['id']} "
                        f"in {image_path}: {error}"
                    ) from error

                annotations.append(annotation)

            # Step 5: Construct the canonical sample.
            samples.append(
                self._build_sample(
                    root_dir=root_dir,
                    image_path=image_path,
                    width=width,
                    height=height,
                    split=split,
                    annotations=annotations,
                    is_labeled=is_labeled,
                )
            )

        if not samples:
            raise ValueError(
                f"Empty COCO split: {split}"
            )

        return samples


# ==========================================================
# 4. Pascal VOC Dataset Loader
# ==========================================================

class VOCDatasetLoader(BaseDatasetLoader):
    """
    Load Pascal VOC object detection datasets.

    Standard directory structure:

        VOC2007/
            JPEGImages/
            Annotations/
            ImageSets/
                Main/
                    train.txt
                    val.txt
                    test.txt

    Each image has a corresponding XML annotation file.

    VOC uses semantic class names rather than numeric
    class IDs. Class definitions are therefore provided
    explicitly through the VisionForge YAML configuration.

    Difficult objects are preserved using the canonical
    annotation ignore flag.
    """

    # ------------------------------------------------------
    # Main Loading Pipeline
    # ------------------------------------------------------

    def load(
        self,
        config_path: str | Path,
    ) -> DetectionDataset:
        """
        Load a Pascal VOC dataset into canonical format.
        """

        root_dir, config = self._read_config(
            config_path
        )

        # Step 1: Resolve dataset directories.
        image_dir = self._resolve_path(
            root_dir,
            config.get("images", "JPEGImages"),
        )

        annotation_dir = self._resolve_path(
            root_dir,
            config.get("annotations", "Annotations"),
        )

        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)

        if not annotation_dir.is_dir():
            raise FileNotFoundError(annotation_dir)

        # Step 2: Build a consistent class-name mapping.
        classes = self._classes_from_names(
            config.get("names")
        )

        class_mapping = {
            item.name: item.class_id
            for item in classes
        }

        # Step 3: Read the source coordinate convention.
        one_based = config.get("one_based", True)

        if type(one_based) is not bool:
            raise ValueError(
                "one_based must be a boolean"
            )

        samples = []

        # Step 4: Load every configured dataset split.
        for split in self.SUPPORTED_SPLITS:

            split_file = config.get(split)

            if split_file is None:
                continue

            split_path = self._resolve_path(
                root_dir,
                split_file,
            )

            samples.extend(
                self._load_split(
                    root_dir=root_dir,
                    image_dir=image_dir,
                    annotation_dir=annotation_dir,
                    split_path=split_path,
                    split=split,
                    class_mapping=class_mapping,
                    one_based=one_based,
                )
            )

        # Step 5: Construct the canonical dataset.
        return self._build_dataset(
            root_dir=root_dir,
            config=config,
            source_format="voc",
            classes=classes,
            samples=samples,
        )

    # ------------------------------------------------------
    # Split Manifest Parsing
    # ------------------------------------------------------

    @staticmethod
    def _read_split_ids(
        split_path: Path,
    ) -> list[str]:
        """
        Read image IDs from a VOC split manifest.

        Example:

            000001
            000002
            000003

        Class-specific manifests containing additional
        presence flags are not supported.
        """

        if not split_path.is_file():
            raise FileNotFoundError(split_path)

        image_ids = []

        with split_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1,
            ):

                values = line.strip().split()

                if not values:
                    continue

                if len(values) != 1:
                    raise ValueError(
                        f"Invalid VOC split entry at "
                        f"{split_path}:{line_number}"
                    )

                image_id = values[0]

                # Reject path traversal and nested paths.
                if (
                    Path(image_id).name != image_id
                    or image_id in (".", "..")
                    or "\\" in image_id
                ):
                    raise ValueError(
                        f"Invalid VOC image ID: {image_id}"
                    )

                image_ids.append(image_id)

        if not image_ids:
            raise ValueError(
                f"Empty VOC split file: {split_path}"
            )

        if len(image_ids) != len(set(image_ids)):
            raise ValueError(
                f"Duplicate image IDs: {split_path}"
            )

        return image_ids

    # ------------------------------------------------------
    # XML Utilities
    # ------------------------------------------------------

    @staticmethod
    def _required_text(
        element,
        field: str,
    ) -> str:
        """
        Read a required XML field.

        Missing or empty fields are rejected explicitly.
        """

        value = element.findtext(field)

        if value is None or not value.strip():
            raise ValueError(
                f"Missing VOC XML field: {field}"
            )

        return value.strip()

    # ------------------------------------------------------
    # Object Annotation Conversion
    # ------------------------------------------------------

    def _parse_object(
        self,
        object_element,
        width: int,
        height: int,
        class_mapping: dict[str, int],
        one_based: bool,
    ) -> Annotation:
        """
        Convert one VOC object element into an Annotation.
        """

        # Step 1: Read the semantic class name.
        class_name = self._required_text(
            object_element,
            "name",
        )

        if class_name not in class_mapping:
            raise ValueError(
                f"Unknown VOC class: {class_name}"
            )

        # Step 2: Read the bounding box coordinates.
        xmin = float(
            self._required_text(
                object_element,
                "bndbox/xmin",
            )
        )

        ymin = float(
            self._required_text(
                object_element,
                "bndbox/ymin",
            )
        )

        xmax = float(
            self._required_text(
                object_element,
                "bndbox/xmax",
            )
        )

        ymax = float(
            self._required_text(
                object_element,
                "bndbox/ymax",
            )
        )

        # Step 3: Convert into canonical coordinates.
        bbox = voc_to_xyxy(
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
            image_width=width,
            image_height=height,
            one_based=one_based,
        )

        # Step 4: Preserve difficult-object metadata.
        difficult = object_element.findtext(
            "difficult",
            default="0",
        ).strip()

        if difficult not in ("0", "1"):
            raise ValueError(
                f"Invalid VOC difficult flag: {difficult}"
            )

        return Annotation(
            class_id=class_mapping[class_name],
            bbox=bbox,
            iscrowd=False,
            ignore=(difficult == "1"),
        )

    # ------------------------------------------------------
    # XML Annotation Loading
    # ------------------------------------------------------

    def _parse_annotation(
        self,
        root_dir: Path,
        image_dir: Path,
        annotation_path: Path,
        split: DatasetSplit,
        class_mapping: dict[str, int],
        one_based: bool,
    ) -> ImageSample:
        """
        Parse a complete Pascal VOC XML annotation file.
        """

        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)

        # Step 1: Parse XML using defusedxml.
        # This reduces exposure to malicious XML constructs.
        tree = ET.parse(
            annotation_path,
            forbid_dtd=True,
        )

        xml_root = tree.getroot()

        if xml_root.tag != "annotation":
            raise ValueError(
                f"Invalid VOC XML root: {annotation_path}"
            )

        # Step 2: Resolve the corresponding image.
        filename = self._required_text(
            xml_root,
            "filename",
        )

        image_path = self._resolve_path(
            root_dir,
            image_dir / filename,
        )

        if not image_path.is_relative_to(image_dir):
            raise ValueError(
                f"Image outside image directory: "
                f"{image_path}"
            )

        # Step 3: Read image dimensions from XML.
        xml_width = int(
            self._required_text(
                xml_root,
                "size/width",
            )
        )

        xml_height = int(
            self._required_text(
                xml_root,
                "size/height",
            )
        )

        # Verify metadata against the actual image.
        width, height = self._read_image_size(
            image_path
        )

        if (
            xml_width != width
            or xml_height != height
        ):
            raise ValueError(
                f"VOC image dimension mismatch: "
                f"{image_path}"
            )

        annotations = []

        # Step 4: Convert each annotated object.
        for object_element in xml_root.findall(
            "object"
        ):

            try:

                annotation = self._parse_object(
                    object_element=object_element,
                    width=width,
                    height=height,
                    class_mapping=class_mapping,
                    one_based=one_based,
                )

            except ValueError as error:

                raise ValueError(
                    f"{annotation_path}: {error}"
                ) from error

            annotations.append(annotation)

        # Step 5: Construct the canonical image sample.
        return self._build_sample(
            root_dir=root_dir,
            image_path=image_path,
            width=width,
            height=height,
            split=split,
            annotations=annotations,
            is_labeled=True,
        )

    # ------------------------------------------------------
    # Split Loading
    # ------------------------------------------------------

    def _load_split(
        self,
        root_dir: Path,
        image_dir: Path,
        annotation_dir: Path,
        split_path: Path,
        split: DatasetSplit,
        class_mapping: dict[str, int],
        one_based: bool,
    ) -> list[ImageSample]:
        """
        Load all images referenced by a VOC split manifest.
        """

        image_ids = self._read_split_ids(
            split_path
        )

        samples = []

        for image_id in image_ids:

            annotation_path = self._resolve_path(
                root_dir,
                annotation_dir / f"{image_id}.xml",
            )

            if not annotation_path.is_relative_to(
                annotation_dir
            ):
                raise ValueError(
                    "XML file outside annotation directory"
                )

            sample = self._parse_annotation(
                root_dir=root_dir,
                image_dir=image_dir,
                annotation_path=annotation_path,
                split=split,
                class_mapping=class_mapping,
                one_based=one_based,
            )

            samples.append(sample)

        return samples


# ==========================================================
# 5. Dataset Loader Factory
# ==========================================================

def get_dataset_loader(
    dataset_format: str,
    **kwargs,
) -> BaseDatasetLoader:
    """
    Construct the appropriate dataset loader.

    This implements the Simple Factory Pattern.

    Supported formats:
        yolo
        coco
        voc

    Example:
        loader = get_dataset_loader("coco")

    Future versions may replace this static factory
    with a dynamic plugin registry.
    """

    if not isinstance(dataset_format, str):
        raise ValueError(
            "Dataset format must be a string"
        )

    dataset_format = dataset_format.strip().lower()

    # Map external format names to concrete loader classes.
    loaders = {
        "yolo": YOLODatasetLoader,
        "coco": COCODatasetLoader,
        "voc": VOCDatasetLoader,
        "pascal_voc": VOCDatasetLoader,
    }

    if dataset_format not in loaders:
        raise ValueError(
            f"Unsupported dataset format: {dataset_format}. "
            f"Supported formats: {list(loaders)}"
        )

    loader_class = loaders[dataset_format]

    return loader_class(**kwargs)


# ==========================================================
# 6. Unified Public Loading Interface
# ==========================================================

def load_dataset(
    config_path: str | Path,
    dataset_format: str | None = None,
    **loader_kwargs,
) -> DetectionDataset:
    """
    Unified public entry point for dataset loading.

    The format may be supplied explicitly or read from
    the 'format' field in the dataset YAML configuration.

    Example 1:
        dataset = load_dataset(
            "datasets/coco/data.yaml"
        )

    Example 2:
        dataset = load_dataset(
            "datasets/yolo/data.yaml",
            dataset_format="yolo",
            missing_label_policy="background",
        )

    Downstream modules and future agent tools should
    use this function when they do not need access to
    format-specific loader metadata.
    """

    config_path = Path(
        config_path
    ).expanduser().resolve()

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    # Read the dataset format from YAML if the caller
    # has not explicitly supplied it.
    if dataset_format is None:

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError(
                "Invalid dataset configuration"
            )

        dataset_format = config.get("format")

    if (
        not isinstance(dataset_format, str)
        or not dataset_format.strip()
    ):
        raise ValueError(
            "Dataset format must be explicitly specified "
            "or declared in the YAML configuration"
        )

    # Select and instantiate the appropriate loader.
    loader = get_dataset_loader(
        dataset_format,
        **loader_kwargs,
    )

    # Execute the format-specific loading pipeline.
    return loader.load(config_path)
