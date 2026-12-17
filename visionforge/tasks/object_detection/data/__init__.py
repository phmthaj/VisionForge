
"""
VisionForge - Object Detection Data Services
============================================

Public interface for object detection dataset schemas,
bounding box converters, and dataset loaders.

Downstream modules should import public components
from this package instead of depending directly on
internal implementation details.
"""

from .schemas import (
    BoundingBox,
    Annotation,
    ClassDefinition,
    ImageSample,
    DetectionDataset,
    DatasetSplit,
)

from .converter import (
    yolo_to_xyxy,
    xyxy_to_yolo,
    coco_to_xyxy,
    xyxy_to_coco,
    voc_to_xyxy,
    xyxy_to_voc,
)

from .loader import (
    BaseDatasetLoader,
    YOLODatasetLoader,
    COCODatasetLoader,
    VOCDatasetLoader,
    get_dataset_loader,
    load_dataset,
)


# Explicitly define the public API of this package.
__all__ = [
    # Canonical schemas
    "BoundingBox",
    "Annotation",
    "ClassDefinition",
    "ImageSample",
    "DetectionDataset",
    "DatasetSplit",

    # Coordinate converters
    "yolo_to_xyxy",
    "xyxy_to_yolo",
    "coco_to_xyxy",
    "xyxy_to_coco",
    "voc_to_xyxy",
    "xyxy_to_voc",

    # Dataset loaders
    "BaseDatasetLoader",
    "YOLODatasetLoader",
    "COCODatasetLoader",
    "VOCDatasetLoader",

    # Public loading interfaces
    "get_dataset_loader",
    "load_dataset",
]

# Dataset validation public interface.
from .validator import (
    ValidationConfig,
    ValidationIssue,
    ValidationStatistics,
    ValidationReport,
    DatasetValidator,
    validate_dataset,
)

__all__ += [
    "ValidationConfig",
    "ValidationIssue",
    "ValidationStatistics",
    "ValidationReport",
    "DatasetValidator",
    "validate_dataset",
]

# Dataset profiling public interface.
from .profiler import (
    ProfileConfig,
    NumericStatistics,
    SizeDistribution,
    AspectRatioDistribution,
    ImageProfile,
    ObjectProfile,
    ClassProfile,
    ClassDistributionProfile,
    SpatialProfile,
    SplitProfile,
    DatasetProfile,
    DatasetProfiler,
    profile_dataset,
)

__all__ += [
    "ProfileConfig",
    "NumericStatistics",
    "SizeDistribution",
    "AspectRatioDistribution",
    "ImageProfile",
    "ObjectProfile",
    "ClassProfile",
    "ClassDistributionProfile",
    "SpatialProfile",
    "SplitProfile",
    "DatasetProfile",
    "DatasetProfiler",
    "profile_dataset",
]

# Dataset export public interface.
from .exporter import (
    ExportConfig,
    ExportedImage,
    ExportManifest,
    ExportReport,
    BaseDatasetExporter,
    YOLODatasetExporter,
    COCODatasetExporter,
    VOCDatasetExporter,
    get_dataset_exporter,
    export_dataset,
)

__all__ += [
    "ExportConfig",
    "ExportedImage",
    "ExportManifest",
    "ExportReport",
    "BaseDatasetExporter",
    "YOLODatasetExporter",
    "COCODatasetExporter",
    "VOCDatasetExporter",
    "get_dataset_exporter",
    "export_dataset",
]