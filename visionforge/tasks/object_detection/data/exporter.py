
"""
VisionForge - Object Detection Dataset Exporter
================================================

Purpose
-------
Export canonical object detection datasets into
external formats required by model training backends.

Supported formats
-----------------
1. YOLO
2. COCO
3. Pascal VOC

Responsibilities
----------------
- Select dataset splits for export.
- Materialize image files using copy or filesystem links.
- Convert canonical bounding boxes into target formats.
- Remap class identifiers into contiguous identifiers.
- Generate target-specific annotation files.
- Generate dataset configuration files.
- Record source-to-exported image mappings.
- Preserve supported annotation flags.
- Report unsupported annotation conversions.
- Generate structured export manifests and reports.

Design principles
-----------------
- Never modify original dataset files.
- Never silently overwrite an existing export.
- Never silently discard unsupported annotations.
- Keep test and pool splits excluded by default.
- Use temporary staging directories.
- Return structured outputs for future agent tools.

The exporter assumes that dataset validation has
already been performed by the calling workflow.

This module does not train models or repair datasets.
"""

import json
import os
import shutil
import tempfile

from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

import yaml

from PIL import Image

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from .schemas import (
    Annotation,
    DetectionDataset,
    ImageSample,
)

from .converter import (
    xyxy_to_yolo,
    xyxy_to_coco,
    xyxy_to_voc,
)


# ==========================================================
# 1. Export Types
# ==========================================================

ExportFormat = Literal["yolo", "coco", "voc"]

ImageMode = Literal["copy", "symlink", "hardlink"]

ExportSplit = Literal["train", "val", "test"]

UnsupportedAnnotationPolicy = Literal["error", "drop"]


# ==========================================================
# 2. Export Configuration
# ==========================================================

class ExportConfig(BaseModel):
    """
    Configure dataset export behavior.

    Only supervised splits can be exported by this
    implementation. Unlabeled pool images must first
    be labeled and assigned to an appropriate split.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    # Export training and validation data by default.
    splits: tuple[ExportSplit, ...] = (
        "train",
        "val",
    )

    # Copy is the safest and most portable default.
    image_mode: ImageMode = "copy"

    # Control how unsupported annotation flags
    # are handled by the target format.
    unsupported_annotation_policy: (
        UnsupportedAnnotationPolicy
    ) = "error"

    @model_validator(mode="after")
    def validate_splits(self):

        if not self.splits:

            raise ValueError(
                "At least one split must be selected"
            )

        if len(set(self.splits)) != len(self.splits):

            raise ValueError(
                "Export splits must be unique"
            )

        return self


# ==========================================================
# 3. Export Manifest Schemas
# ==========================================================

class ExportedImage(BaseModel):
    """
    Map a canonical image to its exported image.

    This mapping allows downstream prediction results
    to be associated with the original dataset.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    source_image_id: str

    source_file_path: str

    exported_image_id: str

    exported_file_path: str

    split: ExportSplit

    exported_annotations: int = Field(ge=0)

    dropped_annotations: int = Field(ge=0)


class ExportManifest(BaseModel):
    """
    Record the dataset transformation performed
    during an export operation.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    dataset_id: str

    source_format: str

    target_format: ExportFormat

    config: ExportConfig

    # Canonical class ID -> exported class ID.
    class_mapping: dict[int, int]

    # Exported class ID -> canonical class ID.
    reverse_class_mapping: dict[int, int]

    # Exported class ID -> class name.
    class_names: dict[int, str]

    images: tuple[ExportedImage, ...]


# ==========================================================
# 4. Export Report Schema
# ==========================================================

class ExportReport(BaseModel):
    """
    Structured result of a successful dataset export.

    Failed exports raise an exception and do not
    return a successful ExportReport.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    status: Literal["success"] = "success"

    dataset_id: str

    target_format: ExportFormat

    output_dir: str

    config_path: str

    manifest_path: str

    image_mode: ImageMode

    total_images: int = Field(ge=0)

    total_annotations: int = Field(ge=0)

    dropped_annotations: int = Field(ge=0)

    split_counts: dict[str, int]

    class_mapping: dict[int, int]

    reverse_class_mapping: dict[int, int]

    warnings: tuple[str, ...] = ()

    def to_summary(self) -> dict:
        """
        Return a JSON-compatible agent observation.
        """

        return self.model_dump(mode="json")


# ==========================================================
# 5. Base Dataset Exporter
# ==========================================================

class BaseDatasetExporter(ABC):
    """
    Shared implementation for all export formats.

    Subclasses implement target-specific dataset
    writing and annotation compatibility checks.
    """

    target_format: ExportFormat

    def __init__(
        self,
        config: ExportConfig | None = None,
    ):

        self.config = config or ExportConfig()

    # ------------------------------------------------------
    # Main Export Pipeline
    # ------------------------------------------------------

    def export(
        self,
        dataset: DetectionDataset,
        output_dir: str | Path,
    ) -> ExportReport:
        """
        Export a canonical dataset.

        The output directory must not already exist.

        Files are written into a temporary directory
        first. The completed directory is then moved
        to its final destination.
        """

        root_dir = Path(
            dataset.root_dir
        ).expanduser().resolve()

        destination = Path(
            output_dir
        ).expanduser().absolute()

        # Reject existing directories, files, and links.
        if os.path.lexists(destination):

            raise FileExistsError(
                f"Export destination already exists: "
                f"{destination}"
            )

        destination = destination.resolve()

        # Select only the requested supervised splits.
        samples = self._select_samples(dataset)

        # Build deterministic class mappings.
        sorted_classes = sorted(
            dataset.classes,
            key=lambda item: item.class_id,
        )

        class_mapping = {
            item.class_id: index
            for index, item in enumerate(sorted_classes)
        }

        reverse_class_mapping = {
            exported_id: canonical_id
            for canonical_id, exported_id
            in class_mapping.items()
        }

        class_names = {
            index: item.name
            for index, item in enumerate(sorted_classes)
        }

        # Check annotation compatibility before writing.
        prepared_samples = []

        for sample in samples:

            source_path = self._resolve_source_image(
                root_dir,
                sample,
            )

            annotations, dropped_count = (
                self._prepare_annotations(sample)
            )

            prepared_samples.append(
                (
                    sample,
                    source_path,
                    annotations,
                    dropped_count,
                )
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Stage the export on the same filesystem
        # as the final destination.
        with tempfile.TemporaryDirectory(
            prefix=".visionforge_export_",
            dir=destination.parent,
        ) as temporary_dir:

            staging_dir = (
                Path(temporary_dir) / "dataset"
            )

            staging_dir.mkdir()

            # Write target-specific dataset files.
            records = self.write_dataset(
                staging_dir=staging_dir,
                final_dir=destination,
                prepared_samples=prepared_samples,
                class_mapping=class_mapping,
                class_names=class_names,
            )

            # Create the full provenance manifest.
            manifest = ExportManifest(
                dataset_id=dataset.dataset_id,
                source_format=dataset.source_format,
                target_format=self.target_format,
                config=self.config,
                class_mapping=class_mapping,
                reverse_class_mapping=(
                    reverse_class_mapping
                ),
                class_names=class_names,
                images=tuple(records),
            )

            manifest_path = (
                staging_dir / "export_manifest.json"
            )

            manifest_path.write_text(
                manifest.model_dump_json(indent=2),
                encoding="utf-8",
            )

            split_counts = Counter(
                record.split
                for record in records
            )

            dropped_annotations = sum(
                record.dropped_annotations
                for record in records
            )

            warnings = []

            if dropped_annotations:

                warnings.append(
                    f"{dropped_annotations} unsupported "
                    f"annotations were explicitly dropped. "
                    f"These regions may be treated as "
                    f"background during training."
                )

            if self.config.image_mode != "copy":

                warnings.append(
                    "Exported images reference original "
                    "image data. Do not modify them."
                )

            report = ExportReport(
                dataset_id=dataset.dataset_id,
                target_format=self.target_format,
                output_dir=str(destination),

                config_path=str(
                    destination / "data.yaml"
                ),

                manifest_path=str(
                    destination / "export_manifest.json"
                ),

                image_mode=self.config.image_mode,

                total_images=len(records),

                total_annotations=sum(
                    record.exported_annotations
                    for record in records
                ),

                dropped_annotations=dropped_annotations,

                split_counts=dict(split_counts),

                class_mapping=class_mapping,

                reverse_class_mapping=(
                    reverse_class_mapping
                ),

                warnings=tuple(warnings),
            )

            # Save the compact export report.
            report_path = (
                staging_dir / "export_report.json"
            )

            report_path.write_text(
                report.model_dump_json(indent=2),
                encoding="utf-8",
            )

            # Verify essential artifacts exist.
            if not (staging_dir / "data.yaml").is_file():

                raise RuntimeError(
                    "Exporter did not create data.yaml"
                )

            for record in records:

                image_path = (
                    staging_dir
                    / record.exported_file_path
                )

                if not image_path.is_file():

                    raise RuntimeError(
                        f"Missing exported image: "
                        f"{image_path}"
                    )

            # Recheck the destination before publishing.
            if os.path.lexists(destination):

                raise FileExistsError(
                    f"Export destination appeared during "
                    f"execution: {destination}"
                )

            # Publish the completed export.
            staging_dir.rename(destination)

        return report

    # ------------------------------------------------------
    # Sample Selection
    # ------------------------------------------------------

    def _select_samples(
        self,
        dataset: DetectionDataset,
    ) -> tuple[ImageSample, ...]:
        """
        Select requested splits and reject unlabeled
        images in supervised export operations.
        """

        samples = tuple(
            sample
            for sample in dataset.samples
            if sample.split in self.config.splits
        )

        split_counts = Counter(
            sample.split
            for sample in samples
        )

        for split in self.config.splits:

            if split_counts[split] == 0:

                raise ValueError(
                    f"Requested split is empty or missing: "
                    f"{split}"
                )

        for sample in samples:

            if not sample.is_labeled:

                raise ValueError(
                    f"Cannot export unlabeled image: "
                    f"{sample.image_id}"
                )

        # Stable ordering produces deterministic
        # exported image identifiers.
        return tuple(
            sorted(
                samples,
                key=lambda sample: (
                    self.config.splits.index(
                        sample.split
                    ),
                    sample.image_id,
                ),
            )
        )

    # ------------------------------------------------------
    # Source Image Resolution
    # ------------------------------------------------------

    @staticmethod
    def _resolve_source_image(
        root_dir: Path,
        sample: ImageSample,
    ) -> Path:
        """
        Resolve the source image and verify that it
        remains inside the declared dataset root.
        """

        source_path = (
            root_dir / sample.file_path
        ).resolve()

        if not source_path.is_relative_to(root_dir):

            raise ValueError(
                f"Image path escapes dataset root: "
                f"{sample.file_path}"
            )

        if not source_path.is_file():

            raise FileNotFoundError(
                f"Source image does not exist: "
                f"{source_path}"
            )

        return source_path

    # ------------------------------------------------------
    # Annotation Compatibility
    # ------------------------------------------------------

    def _prepare_annotations(
        self,
        sample: ImageSample,
    ) -> tuple[tuple[Annotation, ...], int]:
        """
        Preserve compatible annotations and handle
        unsupported annotations according to policy.
        """

        annotations = []

        dropped_count = 0

        for annotation in sample.annotations:

            if self.supports_annotation(annotation):

                annotations.append(annotation)

            elif (
                self.config.unsupported_annotation_policy
                == "drop"
            ):

                dropped_count += 1

            else:

                raise ValueError(
                    f"Format '{self.target_format}' cannot "
                    f"preserve annotation flags for image "
                    f"'{sample.image_id}'. "
                    f"ignore={annotation.ignore}, "
                    f"iscrowd={annotation.iscrowd}"
                )

        return tuple(annotations), dropped_count

    @abstractmethod
    def supports_annotation(
        self,
        annotation: Annotation,
    ) -> bool:
        """
        Determine whether the target format can
        represent the annotation.
        """

        raise NotImplementedError

    # ------------------------------------------------------
    # Image Materialization
    # ------------------------------------------------------

    def materialize_image(
        self,
        source_path: Path,
        destination_path: Path,
    ) -> None:
        """
        Copy or link an image into the exported dataset.

        No image resizing, compression, augmentation,
        or pixel transformation is performed.
        """

        destination_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if os.path.lexists(destination_path):

            raise FileExistsError(
                f"Exported image already exists: "
                f"{destination_path}"
            )

        mode = self.config.image_mode

        if mode == "copy":

            shutil.copy2(
                source_path,
                destination_path,
            )

        elif mode == "symlink":

            # Absolute source links remain valid
            # when the staging directory is renamed.
            destination_path.symlink_to(
                source_path.resolve()
            )

        elif mode == "hardlink":

            # May fail if source and destination are
            # located on different filesystems.
            os.link(
                source_path,
                destination_path,
            )

        else:

            raise ValueError(
                f"Unsupported image mode: {mode}"
            )

    # ------------------------------------------------------
    # Serialization Utilities
    # ------------------------------------------------------

    @staticmethod
    def write_yaml(
        path: Path,
        content: dict,
    ) -> None:
        """
        Write a YAML dataset configuration file.
        """

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            yaml.safe_dump(
                content,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def write_json(
        path: Path,
        content: dict,
    ) -> None:
        """
        Write a JSON annotation document.
        """

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                content,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    # ------------------------------------------------------
    # Target-Specific Export Interface
    # ------------------------------------------------------

    @abstractmethod
    def write_dataset(
        self,
        staging_dir: Path,
        final_dir: Path,
        prepared_samples: list,
        class_mapping: dict[int, int],
        class_names: dict[int, str],
    ) -> list[ExportedImage]:
        """
        Write target-specific dataset files and
        return image provenance records.
        """

        raise NotImplementedError


# ==========================================================
# 6. YOLO Dataset Exporter
# ==========================================================

class YOLODatasetExporter(BaseDatasetExporter):
    """
    Export canonical datasets into YOLO format.

    Directory structure:

        dataset/
            data.yaml
            images/
                train/
                val/
            labels/
                train/
                val/

    Annotation format:

        class_id center_x center_y width height

    Coordinates are normalized to [0, 1].
    """

    target_format = "yolo"

    def supports_annotation(
        self,
        annotation: Annotation,
    ) -> bool:

        # Standard YOLO detection labels do not
        # represent ignore or crowd flags.
        return (
            not annotation.ignore
            and not annotation.iscrowd
        )

    def write_dataset(
        self,
        staging_dir: Path,
        final_dir: Path,
        prepared_samples: list,
        class_mapping: dict[int, int],
        class_names: dict[int, str],
    ) -> list[ExportedImage]:

        records = []

        # Create the dataset configuration.
        #
        # The final absolute path is used instead of
        # the temporary staging path.
        config = {
            "format": "yolo",
            "name": final_dir.name,
            "path": str(final_dir),
            "nc": len(class_names),
            "names": class_names,
        }

        for split in self.config.splits:

            config[split] = f"images/{split}"

            (
                staging_dir / "images" / split
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

            (
                staging_dir / "labels" / split
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

        for index, item in enumerate(
            prepared_samples,
            start=1,
        ):

            (
                sample,
                source_path,
                annotations,
                dropped_count,
            ) = item

            # Generate unique names instead of relying
            # on potentially conflicting source names.
            image_id = f"{index:08d}"

            image_name = (
                image_id + source_path.suffix.lower()
            )

            relative_image_path = (
                Path("images")
                / sample.split
                / image_name
            )

            relative_label_path = (
                Path("labels")
                / sample.split
                / f"{image_id}.txt"
            )

            self.materialize_image(
                source_path,
                staging_dir / relative_image_path,
            )

            lines = []

            for annotation in annotations:

                # Convert canonical coordinates
                # into normalized YOLO coordinates.
                cx, cy, width, height = xyxy_to_yolo(
                    bbox=annotation.bbox,
                    image_width=sample.width,
                    image_height=sample.height,
                )

                exported_class_id = class_mapping[
                    annotation.class_id
                ]

                line = (
                    f"{exported_class_id} "
                    f"{cx:.17g} "
                    f"{cy:.17g} "
                    f"{width:.17g} "
                    f"{height:.17g}"
                )

                lines.append(line)

            # A labeled background image receives
            # an empty label file.
            label_content = "\n".join(lines)

            if lines:
                label_content += "\n"

            (
                staging_dir / relative_label_path
            ).write_text(
                label_content,
                encoding="utf-8",
            )

            records.append(
                ExportedImage(
                    source_image_id=sample.image_id,

                    source_file_path=sample.file_path,

                    exported_image_id=image_id,

                    exported_file_path=(
                        relative_image_path.as_posix()
                    ),

                    split=sample.split,

                    exported_annotations=len(
                        annotations
                    ),

                    dropped_annotations=dropped_count,
                )
            )

        self.write_yaml(
            staging_dir / "data.yaml",
            config,
        )

        return records


# ==========================================================
# 7. COCO Dataset Exporter
# ==========================================================

class COCODatasetExporter(BaseDatasetExporter):
    """
    Export canonical datasets into COCO detection format.

    Directory structure:

        dataset/
            data.yaml
            images/
                train/
                val/
            annotations/
                instances_train.json
                instances_val.json

    Bounding box format:

        [xmin, ymin, width, height]

    Coordinates are absolute image pixels.
    """

    target_format = "coco"

    def supports_annotation(
        self,
        annotation: Annotation,
    ) -> bool:

        # Both flags can be serialized into the
        # exported COCO annotation document.
        #
        # Actual ignore handling depends on the
        # downstream evaluator or training backend.
        return True

    def write_dataset(
        self,
        staging_dir: Path,
        final_dir: Path,
        prepared_samples: list,
        class_mapping: dict[int, int],
        class_names: dict[int, str],
    ) -> list[ExportedImage]:

        records = []

        categories = [
            {
                "id": class_id,
                "name": class_name,
                "supercategory": "",
            }
            for class_id, class_name
            in class_names.items()
        ]

        documents = {
            split: {
                "images": [],
                "annotations": [],
                "categories": categories,
            }
            for split in self.config.splits
        }

        config = {
            "format": "coco",
            "name": final_dir.name,
            "path": ".",
        }

        for split in self.config.splits:

            config[split] = {
                "images": f"images/{split}",
                "annotations": (
                    f"annotations/instances_{split}.json"
                ),
            }

        annotation_id = 1

        for image_id, item in enumerate(
            prepared_samples,
            start=1,
        ):

            (
                sample,
                source_path,
                annotations,
                dropped_count,
            ) = item

            image_name = (
                f"{image_id:08d}"
                + source_path.suffix.lower()
            )

            relative_image_path = (
                Path("images")
                / sample.split
                / image_name
            )

            self.materialize_image(
                source_path,
                staging_dir / relative_image_path,
            )

            document = documents[sample.split]

            document["images"].append(
                {
                    "id": image_id,
                    "file_name": image_name,
                    "width": sample.width,
                    "height": sample.height,
                }
            )

            for annotation in annotations:

                x, y, width, height = xyxy_to_coco(
                    bbox=annotation.bbox,
                    image_width=sample.width,
                    image_height=sample.height,
                )

                document["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,

                        "category_id": class_mapping[
                            annotation.class_id
                        ],

                        "bbox": [
                            x,
                            y,
                            width,
                            height,
                        ],

                        # Bounding box area, not
                        # segmentation mask area.
                        "area": width * height,

                        "iscrowd": int(
                            annotation.iscrowd
                        ),

                        "ignore": int(
                            annotation.ignore
                        ),
                    }
                )

                annotation_id += 1

            records.append(
                ExportedImage(
                    source_image_id=sample.image_id,

                    source_file_path=sample.file_path,

                    exported_image_id=str(image_id),

                    exported_file_path=(
                        relative_image_path.as_posix()
                    ),

                    split=sample.split,

                    exported_annotations=len(
                        annotations
                    ),

                    dropped_annotations=dropped_count,
                )
            )

        for split, document in documents.items():

            annotation_path = (
                staging_dir
                / "annotations"
                / f"instances_{split}.json"
            )

            self.write_json(
                annotation_path,
                document,
            )

        self.write_yaml(
            staging_dir / "data.yaml",
            config,
        )

        return records


# ==========================================================
# 8. Pascal VOC Dataset Exporter
# ==========================================================

class VOCDatasetExporter(BaseDatasetExporter):
    """
    Export canonical datasets into Pascal VOC format.

    Directory structure:

        dataset/
            data.yaml
            JPEGImages/
            Annotations/
            ImageSets/
                Main/
                    train.txt
                    val.txt

    Bounding boxes use traditional one-based,
    inclusive integer corner coordinates.

    Fractional canonical coordinates are rounded
    outward by the coordinate converter.
    """

    target_format = "voc"

    def supports_annotation(
        self,
        annotation: Annotation,
    ) -> bool:

        # Canonical ignore can be mapped to difficult
        # under VisionForge's VOC convention.
        #
        # Crowd annotations have no direct equivalent.
        return not annotation.iscrowd

    def write_dataset(
        self,
        staging_dir: Path,
        final_dir: Path,
        prepared_samples: list,
        class_mapping: dict[int, int],
        class_names: dict[int, str],
    ) -> list[ExportedImage]:

        records = []

        split_ids = {
            split: []
            for split in self.config.splits
        }

        annotation_dir = (
            staging_dir / "Annotations"
        )

        annotation_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        config = {
            "format": "voc",
            "name": final_dir.name,
            "path": ".",
            "images": "JPEGImages",
            "annotations": "Annotations",
            "one_based": True,
            "names": class_names,
        }

        for index, item in enumerate(
            prepared_samples,
            start=1,
        ):

            (
                sample,
                source_path,
                annotations,
                dropped_count,
            ) = item

            image_id = f"{index:08d}"

            image_name = (
                image_id + source_path.suffix.lower()
            )

            relative_image_path = (
                Path("JPEGImages") / image_name
            )

            self.materialize_image(
                source_path,
                staging_dir / relative_image_path,
            )

            # Determine the number of image channels
            # for the VOC size metadata.
            with Image.open(source_path) as image:

                depth = len(image.getbands())

            # Create the XML annotation document.
            root = ET.Element("annotation")

            ET.SubElement(
                root,
                "folder",
            ).text = "JPEGImages"

            ET.SubElement(
                root,
                "filename",
            ).text = image_name

            size = ET.SubElement(
                root,
                "size",
            )

            ET.SubElement(
                size,
                "width",
            ).text = str(sample.width)

            ET.SubElement(
                size,
                "height",
            ).text = str(sample.height)

            ET.SubElement(
                size,
                "depth",
            ).text = str(depth)

            ET.SubElement(
                root,
                "segmented",
            ).text = "0"

            for annotation in annotations:

                exported_class_id = class_mapping[
                    annotation.class_id
                ]

                class_name = class_names[
                    exported_class_id
                ]

                xmin, ymin, xmax, ymax = xyxy_to_voc(
                    bbox=annotation.bbox,
                    image_width=sample.width,
                    image_height=sample.height,
                    one_based=True,
                )

                obj = ET.SubElement(
                    root,
                    "object",
                )

                ET.SubElement(
                    obj,
                    "name",
                ).text = class_name

                ET.SubElement(
                    obj,
                    "pose",
                ).text = "Unspecified"

                ET.SubElement(
                    obj,
                    "truncated",
                ).text = "0"

                ET.SubElement(
                    obj,
                    "difficult",
                ).text = str(
                    int(annotation.ignore)
                )

                bbox = ET.SubElement(
                    obj,
                    "bndbox",
                )

                for name, value in (
                    ("xmin", xmin),
                    ("ymin", ymin),
                    ("xmax", xmax),
                    ("ymax", ymax),
                ):

                    ET.SubElement(
                        bbox,
                        name,
                    ).text = str(int(value))

            tree = ET.ElementTree(root)

            ET.indent(
                tree,
                space="  ",
            )

            tree.write(
                annotation_dir / f"{image_id}.xml",
                encoding="utf-8",
                xml_declaration=True,
            )

            split_ids[sample.split].append(
                image_id
            )

            records.append(
                ExportedImage(
                    source_image_id=sample.image_id,

                    source_file_path=sample.file_path,

                    exported_image_id=image_id,

                    exported_file_path=(
                        relative_image_path.as_posix()
                    ),

                    split=sample.split,

                    exported_annotations=len(
                        annotations
                    ),

                    dropped_annotations=dropped_count,
                )
            )

        # Create Pascal VOC split manifests.
        split_dir = (
            staging_dir
            / "ImageSets"
            / "Main"
        )

        split_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for split, image_ids in split_ids.items():

            relative_path = (
                Path("ImageSets")
                / "Main"
                / f"{split}.txt"
            )

            (
                staging_dir / relative_path
            ).write_text(
                "\n".join(image_ids) + "\n",
                encoding="utf-8",
            )

            config[split] = (
                relative_path.as_posix()
            )

        self.write_yaml(
            staging_dir / "data.yaml",
            config,
        )

        return records


# ==========================================================
# 9. Exporter Factory
# ==========================================================

def get_dataset_exporter(
    target_format: str,
    config: ExportConfig | None = None,
) -> BaseDatasetExporter:
    """
    Instantiate the exporter for the requested format.

    The caller does not need to know the concrete
    exporter class.
    """

    normalized_format = (
        target_format.strip().lower()
    )

    exporters = {
        "yolo": YOLODatasetExporter,
        "coco": COCODatasetExporter,
        "voc": VOCDatasetExporter,
        "pascal_voc": VOCDatasetExporter,
    }

    if normalized_format not in exporters:

        raise ValueError(
            f"Unsupported export format: "
            f"{target_format}"
        )

    exporter_class = exporters[
        normalized_format
    ]

    return exporter_class(config=config)


# ==========================================================
# 10. Unified Public Interface
# ==========================================================

def export_dataset(
    dataset: DetectionDataset,
    output_dir: str | Path,
    target_format: str,
    config: ExportConfig | None = None,
) -> ExportReport:
    """
    Export a canonical object detection dataset.

    This is the public entry point for downstream
    model adapters and future agent-facing tools.

    Example
    -------
    dataset = load_dataset("datasets/data.yaml")

    report = export_dataset(
        dataset=dataset,
        output_dir="artifacts/dataset_yolo",
        target_format="yolo",
        config=ExportConfig(
            splits=("train", "val"),
            image_mode="copy",
        ),
    )

    print(report.config_path)
    """

    exporter = get_dataset_exporter(
        target_format=target_format,
        config=config,
    )

    return exporter.export(
        dataset=dataset,
        output_dir=output_dir,
    )
