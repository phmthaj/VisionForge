
"""
VisionForge - Object Detection Dataset Profiler
================================================

Purpose
-------
Analyze the statistical characteristics of a canonical
object detection dataset and generate structured
information for downstream services and AI agents.

Responsibilities
----------------
1. Analyze image and annotation counts.
2. Measure class distribution and class imbalance.
3. Analyze image resolution and aspect ratios.
4. Analyze absolute and relative bounding box sizes.
5. Analyze bounding box aspect ratios.
6. Measure object density per labeled image.
7. Analyze spatial distribution of object centers.
8. Measure background and unlabeled image counts.
9. Analyze annotation flags.
10. Generate independent profiles for dataset splits.
11. Generate per-class object size statistics.

Design principles
-----------------
- Format-independent analysis.
- Deterministic statistical computation.
- Configurable profiling thresholds.
- Read-only operation.
- Structured and serializable output.
- Compact observations for AI agents.
- Separation of statistical analysis and decisions.

This module operates on canonical metadata and does
not open, decode, or modify the original image files.

Ignored and crowd annotations are counted separately
and excluded from ordinary object statistics.

The profiler assumes that the dataset has already
passed the appropriate validation checks.
"""

import math
import statistics

from collections import Counter
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from .schemas import (
    Annotation,
    ClassDefinition,
    DetectionDataset,
    ImageSample,
)


# ==========================================================
# 1. Common Profile Schema
# ==========================================================

class ProfileModel(BaseModel):
    """
    Base schema for structured profiling outputs.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )


# ==========================================================
# 2. Profiling Configuration
# ==========================================================

class ProfileConfig(ProfileModel):
    """
    Configure statistical profiling thresholds.

    Relative area thresholds are custom heuristics.

    Absolute area thresholds follow COCO-style
    object size boundaries using bounding box area.
    """

    # Relative object area boundaries.
    relative_small_threshold: float = Field(
        default=0.02,
        gt=0,
        lt=1,
    )

    relative_large_threshold: float = Field(
        default=0.15,
        gt=0,
        le=1,
    )

    # Absolute bounding box area boundaries.
    absolute_small_threshold: float = Field(
        default=32 ** 2,
        gt=0,
    )

    absolute_large_threshold: float = Field(
        default=96 ** 2,
        gt=0,
    )

    # Number of spatial grid cells along each axis.
    spatial_grid_size: int = Field(
        default=3,
        ge=1,
        le=20,
    )

    # Aspect ratio boundaries.
    #
    # ratio < 0.5: tall
    # ratio > 2.0: wide
    # otherwise: balanced
    tall_aspect_ratio_threshold: float = Field(
        default=0.5,
        gt=0,
        lt=1,
    )

    wide_aspect_ratio_threshold: float = Field(
        default=2.0,
        gt=1,
    )

    @model_validator(mode="after")
    def validate_thresholds(self):

        if (
            self.relative_small_threshold
            >= self.relative_large_threshold
        ):
            raise ValueError(
                "Relative size thresholds must be ordered"
            )

        if (
            self.absolute_small_threshold
            >= self.absolute_large_threshold
        ):
            raise ValueError(
                "Absolute size thresholds must be ordered"
            )

        return self


# ==========================================================
# 3. Numerical Statistics
# ==========================================================

class NumericStatistics(ProfileModel):
    """
    Describe a one-dimensional numerical distribution.

    Empty distributions use None instead of zero for
    undefined statistics.

    This prevents confusing missing observations with
    actual zero-valued measurements.
    """

    count: int = Field(ge=0)

    minimum: float | None = None

    maximum: float | None = None

    mean: float | None = None

    median: float | None = None

    std: float | None = None

    p10: float | None = None

    p25: float | None = None

    p75: float | None = None

    p90: float | None = None

    p95: float | None = None


# ==========================================================
# 4. Distribution Schemas
# ==========================================================

class SizeDistribution(ProfileModel):
    """
    Count objects in small, medium, and large categories.
    """

    total: int = Field(ge=0)

    small: int = Field(ge=0)

    medium: int = Field(ge=0)

    large: int = Field(ge=0)

    small_fraction: float | None = None

    medium_fraction: float | None = None

    large_fraction: float | None = None


class AspectRatioDistribution(ProfileModel):
    """
    Count observations by width-to-height ratio.
    """

    total: int = Field(ge=0)

    tall: int = Field(ge=0)

    balanced: int = Field(ge=0)

    wide: int = Field(ge=0)

    tall_fraction: float | None = None

    balanced_fraction: float | None = None

    wide_fraction: float | None = None


# ==========================================================
# 5. Image Profile
# ==========================================================

class ImageProfile(ProfileModel):
    """
    Statistical characteristics of image metadata.

    All dimensions refer to original image resolution,
    before model-specific resizing or augmentation.
    """

    total_images: int = Field(ge=0)

    labeled_images: int = Field(ge=0)

    unlabeled_images: int = Field(ge=0)

    # Labeled images with no annotations at all.
    background_images: int = Field(ge=0)

    # Labeled images containing annotations, but only
    # ignored or crowd annotations.
    ignored_only_images: int = Field(ge=0)

    # Labeled images containing at least one ordinary
    # usable object annotation.
    foreground_images: int = Field(ge=0)

    # Background fraction among labeled images only.
    background_fraction: float | None = None

    width: NumericStatistics

    height: NumericStatistics

    area: NumericStatistics

    aspect_ratio: NumericStatistics

    aspect_ratio_distribution: AspectRatioDistribution

    # Number of distinct image resolutions.
    unique_resolutions: int = Field(ge=0)

    # Most frequently observed image resolutions.
    #
    # Example:
    # {"640x480": 1500, "1920x1080": 800}
    top_resolutions: dict[str, int]


# ==========================================================
# 6. Object Profile
# ==========================================================

class ObjectProfile(ProfileModel):
    """
    Statistical characteristics of ordinary object
    annotations.

    Ignored and crowd annotations are excluded from
    bounding box statistics and counted separately.
    """

    total_annotations: int = Field(ge=0)

    usable_annotations: int = Field(ge=0)

    ignored_annotations: int = Field(ge=0)

    crowd_annotations: int = Field(ge=0)

    # An annotation may have both flags.
    ignored_and_crowd_annotations: int = Field(ge=0)

    # Number of objects per labeled image.
    # Background images contribute zero.
    objects_per_image: NumericStatistics

    # Number of objects per foreground image.
    objects_per_foreground_image: NumericStatistics

    bbox_width: NumericStatistics

    bbox_height: NumericStatistics

    bbox_area: NumericStatistics

    bbox_aspect_ratio: NumericStatistics

    relative_bbox_width: NumericStatistics

    relative_bbox_height: NumericStatistics

    relative_bbox_area: NumericStatistics

    absolute_size_distribution: SizeDistribution

    relative_size_distribution: SizeDistribution

    aspect_ratio_distribution: AspectRatioDistribution


# ==========================================================
# 7. Class Profile
# ==========================================================

class ClassProfile(ProfileModel):
    """
    Statistical characteristics of a single class.

    Object counts and image counts are different:

    - object_count: number of usable annotations.
    - image_count: number of distinct labeled images
      containing at least one object of this class.
    """

    class_id: int

    class_name: str

    object_count: int = Field(ge=0)

    image_count: int = Field(ge=0)

    # Fraction of all usable object annotations.
    object_fraction: float | None = None

    # Fraction of labeled images containing this class.
    image_fraction: float | None = None

    bbox_area: NumericStatistics

    relative_bbox_area: NumericStatistics

    relative_size_distribution: SizeDistribution


class ClassDistributionProfile(ProfileModel):
    """
    Dataset-level class distribution and imbalance.
    """

    total_classes: int = Field(ge=0)

    observed_classes: int = Field(ge=0)

    zero_count_classes: tuple[str, ...]

    most_frequent_class: str | None = None

    least_frequent_observed_class: str | None = None

    # Largest positive class count divided by the
    # smallest positive class count.
    imbalance_ratio: float | None = None

    # Normalized Shannon entropy in [0, 1].
    #
    # 1 means a uniform distribution over all
    # declared classes.
    normalized_entropy: float | None = None

    classes: tuple[ClassProfile, ...]


# ==========================================================
# 8. Spatial Profile
# ==========================================================

class SpatialProfile(ProfileModel):
    """
    Distribution of normalized object centers.

    Rows correspond to the vertical image axis.
    Columns correspond to the horizontal image axis.

    Row zero is the top of the image.
    Column zero is the left of the image.
    """

    grid_size: int = Field(ge=1)

    total_objects: int = Field(ge=0)

    counts: tuple[tuple[int, ...], ...]

    # None if there are no usable object annotations.
    fractions: tuple[tuple[float, ...], ...] | None

    center_x: NumericStatistics

    center_y: NumericStatistics


# ==========================================================
# 9. Split Profile
# ==========================================================

class SplitProfile(ProfileModel):
    """
    Statistical profile of a single dataset split.
    """

    split: Literal[
        "train",
        "val",
        "test",
        "pool",
        "unassigned",
    ]

    image_profile: ImageProfile

    object_profile: ObjectProfile

    class_distribution: ClassDistributionProfile

    spatial_profile: SpatialProfile


# ==========================================================
# 10. Complete Dataset Profile
# ==========================================================

class DatasetProfile(ProfileModel):
    """
    Complete structured output of dataset profiling.

    Contains global descriptive statistics and
    independent statistics for each observed split.
    """

    dataset_id: str

    dataset_name: str

    source_format: str

    config: ProfileConfig

    image_profile: ImageProfile

    object_profile: ObjectProfile

    class_distribution: ClassDistributionProfile

    spatial_profile: SpatialProfile

    split_profiles: tuple[SplitProfile, ...]

    def get_split_profile(
        self,
        split: str,
    ) -> SplitProfile | None:
        """
        Retrieve the statistical profile of a split.
        """

        for profile in self.split_profiles:

            if profile.split == split:
                return profile

        return None

    def to_summary(
        self,
        split: str = "train",
        max_classes: int = 20,
    ) -> dict:
        """
        Generate a compact agent-facing observation.

        Training statistics are used by default to
        avoid exposing held-out evaluation statistics
        during model selection.

        Missing splits raise an explicit error rather
        than silently falling back to global statistics.
        """

        if max_classes < 1:
            raise ValueError(
                "max_classes must be at least 1"
            )

        profile = self.get_split_profile(split)

        if profile is None:
            raise ValueError(
                f"Split does not exist: {split}"
            )

        images = profile.image_profile
        objects = profile.object_profile
        classes = profile.class_distribution

        # Sort classes by decreasing object count.
        sorted_classes = sorted(
            classes.classes,
            key=lambda item: (
                -item.object_count,
                item.class_id,
            ),
        )

        visible_classes = sorted_classes[:max_classes]

        return {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "profile_scope": split,

            "image_count": images.total_images,
            "labeled_images": images.labeled_images,
            "unlabeled_images": images.unlabeled_images,
            "background_fraction": (
                images.background_fraction
            ),

            "object_count": objects.usable_annotations,
            "ignored_annotations": (
                objects.ignored_annotations
            ),
            "crowd_annotations": (
                objects.crowd_annotations
            ),

            "class_count": classes.total_classes,
            "observed_classes": (
                classes.observed_classes
            ),
            "zero_count_class_count": len(
                classes.zero_count_classes
            ),
            "zero_count_classes": list(
                classes.zero_count_classes[:max_classes]
            ),

            "class_imbalance_ratio": (
                classes.imbalance_ratio
            ),
            "normalized_class_entropy": (
                classes.normalized_entropy
            ),

            "class_distribution": [
                {
                    "class_id": item.class_id,
                    "class_name": item.class_name,
                    "object_count": item.object_count,
                    "image_count": item.image_count,
                    "object_fraction": item.object_fraction,
                    "relative_size_distribution": (
                        item.relative_size_distribution
                        .model_dump(mode="json")
                    ),
                }
                for item in visible_classes
            ],

            "omitted_class_count": (
                len(sorted_classes)
                - len(visible_classes)
            ),

            "image_resolution": {
                "width": images.width.model_dump(
                    mode="json"
                ),
                "height": images.height.model_dump(
                    mode="json"
                ),
                "top_resolutions": (
                    images.top_resolutions
                ),
            },

            "objects_per_image": (
                objects.objects_per_image.model_dump(
                    mode="json"
                )
            ),

            "relative_bbox_area": (
                objects.relative_bbox_area.model_dump(
                    mode="json"
                )
            ),

            "absolute_size_distribution": (
                objects.absolute_size_distribution
                .model_dump(mode="json")
            ),

            "relative_size_distribution": (
                objects.relative_size_distribution
                .model_dump(mode="json")
            ),

            "object_aspect_ratio_distribution": (
                objects.aspect_ratio_distribution
                .model_dump(mode="json")
            ),

            "spatial_distribution": (
                profile.spatial_profile.fractions
            ),

            "profiling_config": (
                self.config.model_dump(mode="json")
            ),
        }


# ==========================================================
# 11. Statistical Utility Functions
# ==========================================================

def _fraction(
    numerator: int,
    denominator: int,
) -> float | None:
    """
    Calculate a fraction safely.

    A zero denominator represents an undefined
    statistic rather than a zero-valued fraction.
    """

    if denominator == 0:
        return None

    return numerator / denominator


def _percentile(
    sorted_values: list[float],
    q: float,
) -> float:
    """
    Calculate a percentile using linear interpolation.

    q must be between 0 and 1.

    The input must already be sorted and non-empty.
    """

    if not sorted_values:
        raise ValueError(
            "Cannot calculate percentile of empty data"
        )

    if not 0 <= q <= 1:
        raise ValueError(
            "Percentile must be between 0 and 1"
        )

    position = q * (len(sorted_values) - 1)

    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    weight = position - lower_index

    return (
        lower_value
        + weight * (upper_value - lower_value)
    )


def _numeric_statistics(
    values: list[float],
) -> NumericStatistics:
    """
    Calculate descriptive statistics.

    Population standard deviation is used because
    the profiler describes the complete provided
    dataset rather than estimating a population
    from a random sample.
    """

    if not values:
        return NumericStatistics(count=0)

    ordered = sorted(values)

    return NumericStatistics(
        count=len(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=statistics.fmean(ordered),
        median=_percentile(ordered, 0.5),
        std=statistics.pstdev(ordered),
        p10=_percentile(ordered, 0.10),
        p25=_percentile(ordered, 0.25),
        p75=_percentile(ordered, 0.75),
        p90=_percentile(ordered, 0.90),
        p95=_percentile(ordered, 0.95),
    )


def _size_distribution(
    values: list[float],
    small_threshold: float,
    large_threshold: float,
) -> SizeDistribution:
    """
    Categorize area values into three size groups.
    """

    small = 0
    medium = 0
    large = 0

    for value in values:

        if value < small_threshold:
            small += 1

        elif value < large_threshold:
            medium += 1

        else:
            large += 1

    total = len(values)

    return SizeDistribution(
        total=total,
        small=small,
        medium=medium,
        large=large,
        small_fraction=_fraction(small, total),
        medium_fraction=_fraction(medium, total),
        large_fraction=_fraction(large, total),
    )


def _aspect_ratio_distribution(
    values: list[float],
    tall_threshold: float,
    wide_threshold: float,
) -> AspectRatioDistribution:
    """
    Categorize width-to-height ratios.
    """

    tall = 0
    balanced = 0
    wide = 0

    for ratio in values:

        if ratio < tall_threshold:
            tall += 1

        elif ratio > wide_threshold:
            wide += 1

        else:
            balanced += 1

    total = len(values)

    return AspectRatioDistribution(
        total=total,
        tall=tall,
        balanced=balanced,
        wide=wide,
        tall_fraction=_fraction(tall, total),
        balanced_fraction=_fraction(
            balanced,
            total,
        ),
        wide_fraction=_fraction(wide, total),
    )


def _usable_annotations(
    sample: ImageSample,
) -> tuple[Annotation, ...]:
    """
    Return ordinary object annotations.

    Unlabeled images, ignored regions, and crowd
    annotations are excluded from object statistics.
    """

    if not sample.is_labeled:
        return ()

    return tuple(
        annotation
        for annotation in sample.annotations
        if not annotation.ignore
        and not annotation.iscrowd
    )


# ==========================================================
# 12. Dataset Profiler
# ==========================================================

class DatasetProfiler:
    """
    Generate descriptive profiles from canonical
    object detection datasets.

    This class does not select models, modify data,
    recommend hyperparameters, or perform training.
    """

    SPLIT_ORDER = (
        "train",
        "val",
        "test",
        "pool",
        "unassigned",
    )

    def __init__(
        self,
        config: ProfileConfig | None = None,
    ):

        self.config = config or ProfileConfig()

    # ------------------------------------------------------
    # Main Profiling Pipeline
    # ------------------------------------------------------

    def profile(
        self,
        dataset: DetectionDataset,
    ) -> DatasetProfile:
        """
        Generate global and split-level profiles.
        """

        global_profile = self._profile_samples(
            samples=dataset.samples,
            classes=dataset.classes,
            split="unassigned",
        )

        split_profiles = []

        for split in self.SPLIT_ORDER:

            samples = tuple(
                sample
                for sample in dataset.samples
                if sample.split == split
            )

            # Only create profiles for existing splits.
            if not samples:
                continue

            split_profile = self._profile_samples(
                samples=samples,
                classes=dataset.classes,
                split=split,
            )

            split_profiles.append(split_profile)

        return DatasetProfile(
            dataset_id=dataset.dataset_id,
            dataset_name=dataset.name,
            source_format=dataset.source_format,
            config=self.config,

            image_profile=(
                global_profile.image_profile
            ),

            object_profile=(
                global_profile.object_profile
            ),

            class_distribution=(
                global_profile.class_distribution
            ),

            spatial_profile=(
                global_profile.spatial_profile
            ),

            split_profiles=tuple(split_profiles),
        )

    # ------------------------------------------------------
    # Profile a Collection of Samples
    # ------------------------------------------------------

    def _profile_samples(
        self,
        samples: tuple[ImageSample, ...],
        classes: tuple[ClassDefinition, ...],
        split: str,
    ) -> SplitProfile:
        """
        Run all statistical analyses on a sample group.

        The same implementation is used for global
        statistics and individual dataset splits.
        """

        return SplitProfile(
            split=split,

            image_profile=self._profile_images(
                samples
            ),

            object_profile=self._profile_objects(
                samples
            ),

            class_distribution=self._profile_classes(
                samples,
                classes,
            ),

            spatial_profile=self._profile_spatial(
                samples
            ),
        )

    # ------------------------------------------------------
    # Image Statistics
    # ------------------------------------------------------

    def _profile_images(
        self,
        samples: tuple[ImageSample, ...],
    ) -> ImageProfile:
        """
        Analyze image dimensions and labeling status.
        """

        widths = []
        heights = []
        areas = []
        aspect_ratios = []

        resolution_counts = Counter()

        labeled_images = 0
        unlabeled_images = 0
        background_images = 0
        foreground_images = 0
        ignored_only_images = 0

        for sample in samples:

            width = sample.width
            height = sample.height

            widths.append(float(width))
            heights.append(float(height))

            areas.append(float(width * height))

            aspect_ratios.append(width / height)

            resolution_counts[
                f"{width}x{height}"
            ] += 1

            if not sample.is_labeled:

                unlabeled_images += 1
                continue

            labeled_images += 1

            # A true background image has no annotations.
            if not sample.annotations:

                background_images += 1

            elif _usable_annotations(sample):

                foreground_images += 1

            else:

                ignored_only_images += 1

        # Deterministic ordering for equal frequencies.
        top_resolutions = dict(
            sorted(
                resolution_counts.items(),
                key=lambda item: (
                    -item[1],
                    item[0],
                ),
            )[:10]
        )

        return ImageProfile(
            total_images=len(samples),
            labeled_images=labeled_images,
            unlabeled_images=unlabeled_images,
            background_images=background_images,
            foreground_images=foreground_images,
            ignored_only_images=ignored_only_images,

            background_fraction=_fraction(
                background_images,
                labeled_images,
            ),

            width=_numeric_statistics(widths),

            height=_numeric_statistics(heights),

            area=_numeric_statistics(areas),

            aspect_ratio=_numeric_statistics(
                aspect_ratios
            ),

            aspect_ratio_distribution=(
                _aspect_ratio_distribution(
                    aspect_ratios,
                    self.config.tall_aspect_ratio_threshold,
                    self.config.wide_aspect_ratio_threshold,
                )
            ),

            unique_resolutions=len(
                resolution_counts
            ),

            top_resolutions=top_resolutions,
        )

    # ------------------------------------------------------
    # Object Statistics
    # ------------------------------------------------------

    def _profile_objects(
        self,
        samples: tuple[ImageSample, ...],
    ) -> ObjectProfile:
        """
        Analyze bounding box geometry and object density.
        """

        total_annotations = 0
        ignored_annotations = 0
        crowd_annotations = 0
        ignored_and_crowd_annotations = 0

        widths = []
        heights = []
        areas = []
        aspect_ratios = []

        relative_widths = []
        relative_heights = []
        relative_areas = []

        objects_per_image = []
        objects_per_foreground_image = []

        for sample in samples:

            total_annotations += len(
                sample.annotations
            )

            # Count annotation flags independently.
            for annotation in sample.annotations:

                if annotation.ignore:
                    ignored_annotations += 1

                if annotation.iscrowd:
                    crowd_annotations += 1

                if annotation.ignore and annotation.iscrowd:

                    ignored_and_crowd_annotations += 1

            # Unlabeled images must not contribute
            # artificial zero-object observations.
            if not sample.is_labeled:
                continue

            annotations = _usable_annotations(
                sample
            )

            object_count = len(annotations)

            objects_per_image.append(
                float(object_count)
            )

            if object_count > 0:

                objects_per_foreground_image.append(
                    float(object_count)
                )

            image_area = (
                sample.width * sample.height
            )

            for annotation in annotations:

                bbox = annotation.bbox

                width = bbox.xmax - bbox.xmin
                height = bbox.ymax - bbox.ymin
                area = width * height

                widths.append(width)
                heights.append(height)
                areas.append(area)

                aspect_ratios.append(
                    width / height
                )

                relative_widths.append(
                    width / sample.width
                )

                relative_heights.append(
                    height / sample.height
                )

                relative_areas.append(
                    area / image_area
                )

        return ObjectProfile(
            total_annotations=total_annotations,

            usable_annotations=len(areas),

            ignored_annotations=ignored_annotations,

            crowd_annotations=crowd_annotations,

            ignored_and_crowd_annotations=(
                ignored_and_crowd_annotations
            ),

            objects_per_image=_numeric_statistics(
                objects_per_image
            ),

            objects_per_foreground_image=(
                _numeric_statistics(
                    objects_per_foreground_image
                )
            ),

            bbox_width=_numeric_statistics(widths),

            bbox_height=_numeric_statistics(heights),

            bbox_area=_numeric_statistics(areas),

            bbox_aspect_ratio=_numeric_statistics(
                aspect_ratios
            ),

            relative_bbox_width=_numeric_statistics(
                relative_widths
            ),

            relative_bbox_height=_numeric_statistics(
                relative_heights
            ),

            relative_bbox_area=_numeric_statistics(
                relative_areas
            ),

            absolute_size_distribution=(
                _size_distribution(
                    areas,
                    self.config.absolute_small_threshold,
                    self.config.absolute_large_threshold,
                )
            ),

            relative_size_distribution=(
                _size_distribution(
                    relative_areas,
                    self.config.relative_small_threshold,
                    self.config.relative_large_threshold,
                )
            ),

            aspect_ratio_distribution=(
                _aspect_ratio_distribution(
                    aspect_ratios,
                    self.config.tall_aspect_ratio_threshold,
                    self.config.wide_aspect_ratio_threshold,
                )
            ),
        )

    # ------------------------------------------------------
    # Class Distribution
    # ------------------------------------------------------

    def _profile_classes(
        self,
        samples: tuple[ImageSample, ...],
        classes: tuple[ClassDefinition, ...],
    ) -> ClassDistributionProfile:
        """
        Analyze class frequency, coverage, imbalance,
        and per-class object size distributions.
        """

        object_counts = Counter()
        image_counts = Counter()

        class_areas = {
            item.class_id: []
            for item in classes
        }

        class_relative_areas = {
            item.class_id: []
            for item in classes
        }

        labeled_images = 0

        for sample in samples:

            if not sample.is_labeled:
                continue

            labeled_images += 1

            present_classes = set()

            image_area = (
                sample.width * sample.height
            )

            for annotation in _usable_annotations(
                sample
            ):

                class_id = annotation.class_id

                bbox = annotation.bbox

                area = (
                    (bbox.xmax - bbox.xmin)
                    * (bbox.ymax - bbox.ymin)
                )

                object_counts[class_id] += 1

                present_classes.add(class_id)

                class_areas[class_id].append(area)

                class_relative_areas[class_id].append(
                    area / image_area
                )

            # Count each class at most once per image.
            for class_id in present_classes:

                image_counts[class_id] += 1

        total_objects = sum(
            object_counts.values()
        )

        class_profiles = []

        for item in sorted(
            classes,
            key=lambda item: item.class_id,
        ):

            class_id = item.class_id

            count = object_counts[class_id]

            image_count = image_counts[class_id]

            areas = class_areas[class_id]

            relative_areas = (
                class_relative_areas[class_id]
            )

            class_profiles.append(
                ClassProfile(
                    class_id=class_id,
                    class_name=item.name,
                    object_count=count,
                    image_count=image_count,

                    object_fraction=_fraction(
                        count,
                        total_objects,
                    ),

                    image_fraction=_fraction(
                        image_count,
                        labeled_images,
                    ),

                    bbox_area=_numeric_statistics(
                        areas
                    ),

                    relative_bbox_area=(
                        _numeric_statistics(
                            relative_areas
                        )
                    ),

                    relative_size_distribution=(
                        _size_distribution(
                            relative_areas,
                            self.config.relative_small_threshold,
                            self.config.relative_large_threshold,
                        )
                    ),
                )
            )

        observed = [
            item
            for item in class_profiles
            if item.object_count > 0
        ]

        zero_count_classes = tuple(
            item.class_name
            for item in class_profiles
            if item.object_count == 0
        )

        most_frequent = None
        least_frequent = None
        imbalance_ratio = None

        if observed:

            most_frequent = max(
                observed,
                key=lambda item: item.object_count,
            )

            least_frequent = min(
                observed,
                key=lambda item: item.object_count,
            )

            imbalance_ratio = (
                most_frequent.object_count
                / least_frequent.object_count
            )

        entropy = self._normalized_class_entropy(
            object_counts=object_counts,
            total_classes=len(classes),
        )

        return ClassDistributionProfile(
            total_classes=len(classes),

            observed_classes=len(observed),

            zero_count_classes=zero_count_classes,

            most_frequent_class=(
                most_frequent.class_name
                if most_frequent is not None
                else None
            ),

            least_frequent_observed_class=(
                least_frequent.class_name
                if least_frequent is not None
                else None
            ),

            imbalance_ratio=imbalance_ratio,

            normalized_entropy=entropy,

            classes=tuple(class_profiles),
        )

    # ------------------------------------------------------
    # Normalized Shannon Entropy
    # ------------------------------------------------------

    @staticmethod
    def _normalized_class_entropy(
        object_counts: Counter,
        total_classes: int,
    ) -> float | None:
        """
        Measure class distribution uniformity.

        H = -sum(p_c * log(p_c)) / log(C)

        C is the number of declared classes.

        Zero-count classes contribute zero entropy.
        """

        total_objects = sum(
            object_counts.values()
        )

        if total_objects == 0:
            return None

        # A single observed class in a single-class
        # dataset is trivially balanced.
        if total_classes == 1:
            return 1.0

        probabilities = [
            count / total_objects
            for count in object_counts.values()
            if count > 0
        ]

        entropy = -sum(
            probability * math.log(probability)
            for probability in probabilities
        )

        normalized = (
            entropy / math.log(total_classes)
        )

        # Clamp negligible floating-point errors.
        return min(
            1.0,
            max(0.0, normalized),
        )

    # ------------------------------------------------------
    # Spatial Distribution
    # ------------------------------------------------------

    def _profile_spatial(
        self,
        samples: tuple[ImageSample, ...],
    ) -> SpatialProfile:
        """
        Analyze normalized bounding box center locations.

        Every usable object contributes one count to
        exactly one spatial grid cell.
        """

        grid_size = self.config.spatial_grid_size

        counts = [
            [0 for _ in range(grid_size)]
            for _ in range(grid_size)
        ]

        center_x_values = []
        center_y_values = []

        total_objects = 0

        for sample in samples:

            for annotation in _usable_annotations(
                sample
            ):

                bbox = annotation.bbox

                center_x = (
                    (bbox.xmin + bbox.xmax)
                    / (2 * sample.width)
                )

                center_y = (
                    (bbox.ymin + bbox.ymax)
                    / (2 * sample.height)
                )

                center_x_values.append(center_x)
                center_y_values.append(center_y)

                column = min(
                    grid_size - 1,
                    max(
                        0,
                        int(center_x * grid_size),
                    ),
                )

                row = min(
                    grid_size - 1,
                    max(
                        0,
                        int(center_y * grid_size),
                    ),
                )

                counts[row][column] += 1

                total_objects += 1

        fractions = None

        if total_objects > 0:

            fractions = tuple(
                tuple(
                    count / total_objects
                    for count in row
                )
                for row in counts
            )

        return SpatialProfile(
            grid_size=grid_size,

            total_objects=total_objects,

            counts=tuple(
                tuple(row)
                for row in counts
            ),

            fractions=fractions,

            center_x=_numeric_statistics(
                center_x_values
            ),

            center_y=_numeric_statistics(
                center_y_values
            ),
        )


# ==========================================================
# 13. Unified Public Interface
# ==========================================================

def profile_dataset(
    dataset: DetectionDataset,
    config: ProfileConfig | None = None,
) -> DatasetProfile:
    """
    Generate a statistical profile of a canonical
    object detection dataset.

    Example
    -------
    dataset = load_dataset("datasets/traffic/data.yaml")

    validation = validate_dataset(dataset)

    if validation.is_valid:

        profile = profile_dataset(dataset)

        observation = profile.to_summary(
            split="train"
        )
    """

    profiler = DatasetProfiler(
        config=config
    )

    return profiler.profile(dataset)
