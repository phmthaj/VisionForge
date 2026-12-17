
"""
VisionForge - Object Detection Dataset Validator
================================================

Purpose
-------
Validate the quality, integrity, and training readiness
of a canonical object detection dataset.

The validator operates on DetectionDataset objects,
independently of the original dataset format.

Responsibilities
----------------
1. Verify image paths and file existence.
2. Detect corrupted or unreadable images.
3. Verify image dimensions against canonical metadata.
4. Validate bounding box geometry.
5. Detect duplicate annotations.
6. Detect unusually small bounding boxes.
7. Detect exact duplicate images using SHA-256 hashing.
8. Detect data leakage across dataset splits.
9. Validate training and evaluation split availability.
10. Check class coverage in training and validation sets.
11. Detect unlabeled images in supervised dataset splits.

Output
------
A structured ValidationReport containing:

- Dataset identifier.
- Overall validation status.
- Validation statistics.
- Critical errors.
- Non-critical warnings.
- Examples of affected samples.

Design principles
-----------------
- Format-independent validation.
- Deterministic validation rules.
- Configurable validation thresholds.
- Read-only access to the original dataset.
- Structured and serializable reports.
- Bounded diagnostic output for future agent tools.

This module does not modify, delete, repair, augment,
or redistribute dataset samples.

Limitations
-----------
SHA-256 detects byte-identical files, not visually
similar images or re-encoded copies.

Passing validation does not guarantee annotation
correctness, model performance, or absence of every
possible form of data leakage.
"""

import hashlib
import math

from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .schemas import DetectionDataset, ImageSample


# ==========================================================
# 1. Validation Types
# ==========================================================

Severity = Literal["error", "warning"]

ValidationCode = Literal[
    "path_outside_root",
    "missing_image",
    "corrupted_image",
    "image_dimension_mismatch",
    "invalid_bounding_box",
    "unknown_class_id",
    "duplicate_annotation",
    "tiny_bounding_box",
    "duplicate_image",
    "data_leakage",
    "missing_split",
    "unlabeled_supervised_image",
    "unassigned_image",
    "missing_training_class",
    "missing_validation_class",
    "empty_training_annotations",
    "empty_validation_annotations",
    "image_hash_failed",
]


# ==========================================================
# 2. Validation Configuration
# ==========================================================

class ValidationConfig(BaseModel):
    """
    Configure dataset validation behavior.

    Thresholds are expressed in original image pixels
    unless explicitly documented otherwise.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    # Require supervised training and validation splits.
    required_splits: tuple[
        Literal["train", "val", "test"], ...
    ] = ("train", "val")

    # Decode image pixels to detect corrupted files.
    check_image_integrity: bool = True

    # Compare actual image dimensions with metadata.
    check_image_dimensions: bool = True

    # Calculate SHA-256 hashes for duplicate detection.
    check_duplicate_images: bool = True

    # Detect repeated bounding boxes and class labels.
    check_duplicate_annotations: bool = True

    # Bounding boxes smaller than these thresholds
    # generate warnings, not automatic deletion.
    min_box_width: float = Field(
        default=2.0,
        gt=0,
    )

    min_box_height: float = Field(
        default=2.0,
        gt=0,
    )

    min_box_area: float = Field(
        default=4.0,
        gt=0,
    )

    # Maximum number of example records retained
    # for each validation issue type.
    #
    # All occurrences are still counted.
    max_examples_per_issue: int = Field(
        default=10,
        ge=1,
        le=1000,
    )

    # Number of bytes read per hashing operation.
    # Chunked hashing avoids loading large files
    # entirely into memory.
    hash_chunk_size: int = Field(
        default=1024 * 1024,
        ge=4096,
    )


# ==========================================================
# 3. Validation Issue Schema
# ==========================================================

class ValidationIssue(BaseModel):
    """
    Represent an aggregated validation issue.

    Multiple occurrences of the same issue type
    are grouped together to keep reports compact.

    Example:

        code = "missing_image"
        severity = "error"
        count = 12
        examples = ["images/train/001.jpg", ...]
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    code: ValidationCode

    severity: Severity

    message: str

    # Total number of occurrences.
    count: int = Field(ge=1)

    # A bounded list of diagnostic examples.
    examples: tuple[str, ...] = ()


# ==========================================================
# 4. Validation Statistics Schema
# ==========================================================

class ValidationStatistics(BaseModel):
    """
    Store dataset-level validation statistics.

    These statistics describe the validation process.
    Detailed dataset distributions will be handled
    separately by the Dataset Profiler.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    total_images: int = Field(ge=0)

    total_annotations: int = Field(ge=0)

    total_classes: int = Field(ge=0)

    # Number of images whose pixel data was
    # successfully decoded.
    decoded_images: int = Field(default=0, ge=0)

    # Number of image files successfully hashed.
    hashed_images: int = Field(default=0, ge=0)

    # Number of groups containing identical files.
    duplicate_image_groups: int = Field(
        default=0,
        ge=0,
    )

    # Number of duplicate groups spanning
    # more than one protected dataset split.
    leakage_groups: int = Field(default=0, ge=0)

    # Number of images in each dataset split.
    split_counts: dict[str, int] = Field(
        default_factory=dict
    )


# ==========================================================
# 5. Validation Report Schema
# ==========================================================

class ValidationReport(BaseModel):
    """
    Final structured output of dataset validation.

    A dataset is considered valid when no critical
    validation errors have been detected.

    Warnings do not invalidate the dataset.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    dataset_id: str

    dataset_name: str

    config: ValidationConfig

    statistics: ValidationStatistics

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """
        Return all critical validation issue types.
        """

        return tuple(
            issue
            for issue in self.issues
            if issue.severity == "error"
        )

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """
        Return all non-critical validation issue types.
        """

        return tuple(
            issue
            for issue in self.issues
            if issue.severity == "warning"
        )

    @property
    def is_valid(self) -> bool:
        """
        A dataset passes validation if no errors exist.
        """

        return len(self.errors) == 0

    @property
    def num_errors(self) -> int:
        """
        Return the total number of error occurrences.

        This is not necessarily the number of affected
        images because one image may contain multiple
        independent validation errors.
        """

        return sum(
            issue.count
            for issue in self.errors
        )

    @property
    def num_warnings(self) -> int:
        """
        Return the total number of warning occurrences.
        """

        return sum(
            issue.count
            for issue in self.warnings
        )

    def to_summary(self) -> dict:
        """
        Generate a compact, JSON-compatible report.

        This method is intended for CLI output and
        future agent-facing tool observations.
        """

        return {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "is_valid": self.is_valid,
            "num_errors": self.num_errors,
            "num_warnings": self.num_warnings,
            "statistics": self.statistics.model_dump(
                mode="json"
            ),
            "config": self.config.model_dump(
                mode="json"
            ),
            "errors": [
                issue.model_dump(mode="json")
                for issue in self.errors
            ],
            "warnings": [
                issue.model_dump(mode="json")
                for issue in self.warnings
            ],
        }


# ==========================================================
# 6. Internal Issue Collector
# ==========================================================

class _IssueCollector:
    """
    Internal utility for aggregating validation issues.

    Instead of creating thousands of separate error
    objects, occurrences are grouped by severity
    and validation code.

    Only a limited number of examples are retained,
    while the complete occurrence count is preserved.
    """

    def __init__(self, max_examples: int):

        self.max_examples = max_examples

        self._issues = {}

    def add(
        self,
        code: ValidationCode,
        severity: Severity,
        message: str,
        example: str | None = None,
    ) -> None:
        """
        Record one occurrence of a validation issue.
        """

        key = (severity, code)

        if key not in self._issues:

            self._issues[key] = {
                "code": code,
                "severity": severity,
                "message": message,
                "count": 0,
                "examples": [],
            }

        issue = self._issues[key]

        issue["count"] += 1

        # Keep diagnostic examples bounded.
        if (
            example is not None
            and len(issue["examples"])
            < self.max_examples
        ):

            issue["examples"].append(example)

    def build(self) -> tuple[ValidationIssue, ...]:
        """
        Convert collected issues into immutable schemas.
        """

        issues = []

        for raw_issue in self._issues.values():

            issues.append(
                ValidationIssue(
                    code=raw_issue["code"],
                    severity=raw_issue["severity"],
                    message=raw_issue["message"],
                    count=raw_issue["count"],
                    examples=tuple(
                        raw_issue["examples"]
                    ),
                )
            )

        # Return errors first, followed by warnings.
        # Sorting makes report ordering deterministic.
        issues.sort(
            key=lambda issue: (
                issue.severity != "error",
                issue.code,
            )
        )

        return tuple(issues)


# ==========================================================
# 7. Dataset Validator
# ==========================================================

class DatasetValidator:
    """
    Validate a canonical object detection dataset.

    The validator is independent of YOLO, COCO, VOC,
    and future external dataset formats.

    All mutable validation state is local to validate().
    A validator instance can therefore be reused for
    multiple datasets without mixing their results.
    """

    SUPERVISED_SPLITS = {
        "train",
        "val",
        "test",
    }

    PROTECTED_SPLITS = {
        "train",
        "val",
        "test",
        "pool",
    }

    def __init__(
        self,
        config: ValidationConfig | None = None,
    ):

        self.config = config or ValidationConfig()

    # ------------------------------------------------------
    # Main Validation Pipeline
    # ------------------------------------------------------

    def validate(
        self,
        dataset: DetectionDataset,
    ) -> ValidationReport:
        """
        Execute the complete validation pipeline.

        Validation collects independent issues instead
        of stopping at the first invalid sample.
        """

        collector = _IssueCollector(
            self.config.max_examples_per_issue
        )

        root_dir = Path(
            dataset.root_dir
        ).expanduser().resolve()

        # Collect all declared canonical class IDs.
        valid_class_ids = {
            item.class_id
            for item in dataset.classes
        }

        # Count images in each dataset split.
        split_counts = Counter(
            sample.split
            for sample in dataset.samples
        )

        # Store image hashes for duplicate detection.
        #
        # SHA-256 digest -> list of image samples.
        hash_index = defaultdict(list)

        decoded_images = 0
        hashed_images = 0

        # Step 1: Validate required dataset splits.
        self._validate_splits(
            split_counts,
            collector,
        )

        # Step 2: Validate individual image samples.
        for sample in dataset.samples:

            # Check whether labeling status matches
            # the intended dataset split.
            self._validate_label_status(
                sample,
                collector,
            )

            # Validate annotations independently
            # of image file availability.
            self._validate_annotations(
                sample=sample,
                valid_class_ids=valid_class_ids,
                collector=collector,
            )

            # Resolve and validate the image path.
            image_path = self._validate_image_path(
                root_dir=root_dir,
                sample=sample,
                collector=collector,
            )

            # Missing or unsafe paths cannot be
            # decoded or hashed.
            if image_path is None:
                continue

            # Verify image integrity and metadata.
            if (
                self.config.check_image_integrity
                or self.config.check_image_dimensions
            ):

                decoded = self._validate_image(
                    image_path=image_path,
                    sample=sample,
                    collector=collector,
                )

                if decoded:
                    decoded_images += 1

            # Calculate file hashes for duplicate
            # detection and cross-split leakage checks.
            if self.config.check_duplicate_images:

                try:

                    digest = self._calculate_sha256(
                        image_path
                    )

                    hash_index[digest].append(sample)

                    hashed_images += 1

                except OSError as error:

                    collector.add(
                        code="image_hash_failed",
                        severity="error",
                        message=(
                            "Unable to hash image file"
                        ),
                        example=(
                            f"{sample.file_path}: "
                            f"{error}"
                        ),
                    )

        # Step 3: Detect duplicate image groups.
        duplicate_groups, leakage_groups = (
            self._validate_duplicates(
                hash_index,
                collector,
            )
        )

        # Step 4: Validate class coverage.
        self._validate_class_coverage(
            dataset,
            collector,
        )

        # Step 5: Build validation statistics.
        statistics = ValidationStatistics(
            total_images=len(dataset.samples),
            total_annotations=sum(
                len(sample.annotations)
                for sample in dataset.samples
            ),
            total_classes=len(dataset.classes),
            decoded_images=decoded_images,
            hashed_images=hashed_images,
            duplicate_image_groups=duplicate_groups,
            leakage_groups=leakage_groups,
            split_counts=dict(
                sorted(split_counts.items())
            ),
        )

        # Step 6: Return the structured report.
        return ValidationReport(
            dataset_id=dataset.dataset_id,
            dataset_name=dataset.name,
            config=self.config,
            statistics=statistics,
            issues=collector.build(),
        )

    # ------------------------------------------------------
    # Split Validation
    # ------------------------------------------------------

    def _validate_splits(
        self,
        split_counts: Counter,
        collector: _IssueCollector,
    ) -> None:
        """
        Ensure that required dataset splits contain images.
        """

        for split in self.config.required_splits:

            if split_counts.get(split, 0) == 0:

                collector.add(
                    code="missing_split",
                    severity="error",
                    message=(
                        "Required dataset split is missing"
                    ),
                    example=split,
                )

    # ------------------------------------------------------
    # Label Status Validation
    # ------------------------------------------------------

    def _validate_label_status(
        self,
        sample: ImageSample,
        collector: _IssueCollector,
    ) -> None:
        """
        Ensure that supervised splits contain labeled
        images.

        Unlabeled pool images are permitted because
        they may be used for future data mining.

        A labeled image with zero annotations is a
        valid background image, not an unlabeled image.
        """

        if (
            sample.split in self.SUPERVISED_SPLITS
            and not sample.is_labeled
        ):

            collector.add(
                code="unlabeled_supervised_image",
                severity="error",
                message=(
                    "Supervised split contains "
                    "an unlabeled image"
                ),
                example=(
                    f"{sample.split}: "
                    f"{sample.file_path}"
                ),
            )

        if sample.split == "unassigned":

            collector.add(
                code="unassigned_image",
                severity="warning",
                message=(
                    "Image has not been assigned "
                    "to a dataset split"
                ),
                example=sample.file_path,
            )

    # ------------------------------------------------------
    # File Path Validation
    # ------------------------------------------------------

    @staticmethod
    def _validate_image_path(
        root_dir: Path,
        sample: ImageSample,
        collector: _IssueCollector,
    ) -> Path | None:
        """
        Resolve the image path and verify that it remains
        inside the declared dataset root.

        Symbolic links are resolved before checking
        the dataset boundary.
        """

        try:

            image_path = (
                root_dir / sample.file_path
            ).resolve()

            if not image_path.is_relative_to(root_dir):

                collector.add(
                    code="path_outside_root",
                    severity="error",
                    message=(
                        "Image path escapes dataset root"
                    ),
                    example=sample.file_path,
                )

                return None

            if not image_path.is_file():

                collector.add(
                    code="missing_image",
                    severity="error",
                    message=(
                        "Image file does not exist"
                    ),
                    example=sample.file_path,
                )

                return None

        except (OSError, RuntimeError, ValueError) as error:

            collector.add(
                code="missing_image",
                severity="error",
                message=(
                    "Image path could not be resolved"
                ),
                example=(
                    f"{sample.file_path}: {error}"
                ),
            )

            return None

        return image_path

    # ------------------------------------------------------
    # Image Integrity Validation
    # ------------------------------------------------------

    def _validate_image(
        self,
        image_path: Path,
        sample: ImageSample,
        collector: _IssueCollector,
    ) -> bool:
        """
        Open the image, verify dimensions, and optionally
        decode its pixel data.

        Reading only the image header is insufficient
        for detecting every corrupted image.

        Returns True only if pixel decoding succeeds.
        """

        decoded = False

        try:

            with Image.open(image_path) as image:

                actual_width, actual_height = image.size

                # Compare real image dimensions with
                # the canonical dataset metadata.
                if self.config.check_image_dimensions:

                    if (
                        actual_width != sample.width
                        or actual_height != sample.height
                    ):

                        collector.add(
                            code=(
                                "image_dimension_mismatch"
                            ),
                            severity="error",
                            message=(
                                "Image dimensions do not "
                                "match canonical metadata"
                            ),
                            example=(
                                f"{sample.file_path}: "
                                f"expected "
                                f"{sample.width}x"
                                f"{sample.height}, "
                                f"actual "
                                f"{actual_width}x"
                                f"{actual_height}"
                            ),
                        )

                # Decode image pixels to detect
                # unreadable or truncated image data.
                if self.config.check_image_integrity:

                    image.load()

                    decoded = True

        except (
            OSError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as error:

            collector.add(
                code="corrupted_image",
                severity="error",
                message=(
                    "Image cannot be safely opened "
                    "or decoded"
                ),
                example=(
                    f"{sample.file_path}: {error}"
                ),
            )

        return decoded

    # ------------------------------------------------------
    # Annotation Validation
    # ------------------------------------------------------

    def _validate_annotations(
        self,
        sample: ImageSample,
        valid_class_ids: set[int],
        collector: _IssueCollector,
    ) -> None:
        """
        Validate every annotation associated with an image.

        Checks:
        - Known class identifiers.
        - Finite bounding box coordinates.
        - Positive bounding box area.
        - Image boundary constraints.
        - Duplicate annotations.
        - Tiny bounding boxes.

        Some geometry checks overlap with the canonical
        schema intentionally as defensive validation.
        """

        seen_annotations = set()

        for index, annotation in enumerate(
            sample.annotations
        ):

            bbox = annotation.bbox

            example = (
                f"{sample.file_path}, "
                f"annotation={index}, "
                f"class_id={annotation.class_id}"
            )

            # Step 1: Verify class references.
            if annotation.class_id not in valid_class_ids:

                collector.add(
                    code="unknown_class_id",
                    severity="error",
                    message=(
                        "Annotation references "
                        "an unknown class"
                    ),
                    example=example,
                )

            # Step 2: Validate bounding box geometry.
            coordinates = (
                bbox.xmin,
                bbox.ymin,
                bbox.xmax,
                bbox.ymax,
            )

            is_finite = all(
                math.isfinite(value)
                for value in coordinates
            )

            box_width = bbox.xmax - bbox.xmin

            box_height = bbox.ymax - bbox.ymin

            if (
                not is_finite
                or bbox.xmin < 0
                or bbox.ymin < 0
                or bbox.xmax > sample.width
                or bbox.ymax > sample.height
                or box_width <= 0
                or box_height <= 0
            ):

                collector.add(
                    code="invalid_bounding_box",
                    severity="error",
                    message=(
                        "Bounding box geometry is invalid"
                    ),
                    example=(
                        f"{example}, bbox={coordinates}"
                    ),
                )

                # Do not calculate additional quality
                # metrics for invalid geometry.
                continue

            # Step 3: Detect duplicate annotations.
            #
            # Annotations are considered identical when
            # their class, coordinates, and semantic
            # flags are exactly the same.
            if self.config.check_duplicate_annotations:

                annotation_key = (
                    annotation.class_id,
                    *coordinates,
                    annotation.iscrowd,
                    annotation.ignore,
                )

                if annotation_key in seen_annotations:

                    collector.add(
                        code="duplicate_annotation",
                        severity="warning",
                        message=(
                            "Repeated identical annotation"
                        ),
                        example=(
                            f"{example}, "
                            f"bbox={coordinates}"
                        ),
                    )

                seen_annotations.add(annotation_key)

            # Ignore crowd and ignored objects when
            # checking trainable object size.
            if annotation.ignore or annotation.iscrowd:
                continue

            # Step 4: Detect tiny bounding boxes.
            box_area = box_width * box_height

            if (
                box_width < self.config.min_box_width
                or box_height < self.config.min_box_height
                or box_area < self.config.min_box_area
            ):

                collector.add(
                    code="tiny_bounding_box",
                    severity="warning",
                    message=(
                        "Bounding box is smaller than "
                        "the configured pixel thresholds"
                    ),
                    example=(
                        f"{example}, "
                        f"width={box_width:.4f}, "
                        f"height={box_height:.4f}, "
                        f"area={box_area:.4f}"
                    ),
                )

    # ------------------------------------------------------
    # Image Hashing
    # ------------------------------------------------------

    def _calculate_sha256(
        self,
        image_path: Path,
    ) -> str:
        """
        Calculate a SHA-256 hash of the image file.

        Files with identical byte content produce
        identical hashes, regardless of their names.

        Chunked reading avoids storing the complete
        image file in memory.
        """

        hasher = hashlib.sha256()

        with image_path.open("rb") as file:

            while True:

                chunk = file.read(
                    self.config.hash_chunk_size
                )

                if not chunk:
                    break

                hasher.update(chunk)

        return hasher.hexdigest()

    # ------------------------------------------------------
    # Duplicate and Leakage Detection
    # ------------------------------------------------------

    def _validate_duplicates(
        self,
        hash_index: dict[str, list[ImageSample]],
        collector: _IssueCollector,
    ) -> tuple[int, int]:
        """
        Detect exact duplicate image files.

        Same-split duplicates:
            Generate warnings because they may bias
            the training distribution.

        Cross-split duplicates:
            Generate errors because they violate
            dataset split isolation.

        Pool images are included because future mining
        may introduce evaluation images into training.

        Returns
        -------
        tuple
            Number of duplicate groups and number
            of cross-split leakage groups.
        """

        duplicate_groups = 0
        leakage_groups = 0

        for digest, samples in hash_index.items():

            # Unique image content is not a duplicate.
            if len(samples) <= 1:
                continue

            duplicate_groups += 1

            protected_splits = {
                sample.split
                for sample in samples
                if sample.split in self.PROTECTED_SPLITS
            }

            # Bound the size of each diagnostic example.
            visible_samples = samples[
                :self.config.max_examples_per_issue
            ]

            sample_description = ", ".join(
                f"{sample.split}:{sample.file_path}"
                for sample in visible_samples
            )

            if len(samples) > len(visible_samples):

                remaining = (
                    len(samples) - len(visible_samples)
                )

                sample_description += (
                    f", ... and {remaining} more"
                )

            example = (
                f"sha256={digest}, "
                f"group_size={len(samples)}, "
                f"samples=[{sample_description}]"
            )

            # Identical files across protected splits
            # are considered split contamination.
            if len(protected_splits) > 1:

                leakage_groups += 1

                collector.add(
                    code="data_leakage",
                    severity="error",
                    message=(
                        "Identical image content appears "
                        "across protected dataset splits"
                    ),
                    example=example,
                )

            else:

                collector.add(
                    code="duplicate_image",
                    severity="warning",
                    message=(
                        "Dataset contains repeated "
                        "identical image content"
                    ),
                    example=example,
                )

        return duplicate_groups, leakage_groups

    # ------------------------------------------------------
    # Class Coverage Validation
    # ------------------------------------------------------

    def _validate_class_coverage(
        self,
        dataset: DetectionDataset,
        collector: _IssueCollector,
    ) -> None:
        """
        Verify that declared classes are represented
        in supervised dataset splits.

        Ignored and crowd annotations are excluded
        from ordinary trainable object counts.

        The exact treatment of crowd annotations
        may later depend on the selected model backend.
        """

        train_counts = Counter()
        val_counts = Counter()

        has_train = False
        has_val = False

        valid_class_ids = {
            item.class_id
            for item in dataset.classes
        }

        for sample in dataset.samples:

            if sample.split == "train":
                has_train = True

            elif sample.split == "val":
                has_val = True

            else:
                continue

            if not sample.is_labeled:
                continue

            for annotation in sample.annotations:

                # Do not count ignored or crowd regions
                # as ordinary supervised objects.
                if annotation.ignore or annotation.iscrowd:
                    continue

                if annotation.class_id not in valid_class_ids:
                    continue

                bbox = annotation.bbox

                # Only count geometrically valid objects.
                if not (
                    0 <= bbox.xmin < bbox.xmax <= sample.width
                    and
                    0 <= bbox.ymin < bbox.ymax <= sample.height
                ):
                    continue

                if sample.split == "train":

                    train_counts[
                        annotation.class_id
                    ] += 1

                elif sample.split == "val":

                    val_counts[
                        annotation.class_id
                    ] += 1

        # An existing training split must contain
        # at least one usable object annotation.
        if has_train and sum(train_counts.values()) == 0:

            collector.add(
                code="empty_training_annotations",
                severity="error",
                message=(
                    "Training split contains no "
                    "usable object annotations"
                ),
            )

        # Validation without any positive objects
        # cannot support normal detection mAP evaluation.
        if has_val and sum(val_counts.values()) == 0:

            collector.add(
                code="empty_validation_annotations",
                severity="error",
                message=(
                    "Validation split contains no "
                    "usable object annotations"
                ),
            )

        # Check coverage for every declared class.
        for class_definition in dataset.classes:

            class_id = class_definition.class_id

            class_name = class_definition.name

            if has_train and train_counts[class_id] == 0:

                collector.add(
                    code="missing_training_class",
                    severity="error",
                    message=(
                        "Declared class has no usable "
                        "training annotations"
                    ),
                    example=(
                        f"class_id={class_id}, "
                        f"name={class_name}"
                    ),
                )

            if has_val and val_counts[class_id] == 0:

                collector.add(
                    code="missing_validation_class",
                    severity="warning",
                    message=(
                        "Declared class has no usable "
                        "validation annotations"
                    ),
                    example=(
                        f"class_id={class_id}, "
                        f"name={class_name}"
                    ),
                )


# ==========================================================
# 8. Unified Public Validation Interface
# ==========================================================

def validate_dataset(
    dataset: DetectionDataset,
    config: ValidationConfig | None = None,
) -> ValidationReport:
    """
    Validate a canonical object detection dataset.

    This is the public entry point intended for
    downstream services and future agent tools.

    Example
    -------
    dataset = load_dataset("datasets/traffic/data.yaml")

    report = validate_dataset(dataset)

    if report.is_valid:
        print("Validation passed")
    else:
        print(report.to_summary())
    """

    validator = DatasetValidator(config=config)

    return validator.validate(dataset)
