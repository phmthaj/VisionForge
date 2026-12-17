
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


# Base Schema

class CanonicalModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )


# Bounding Box

class BoundingBox(CanonicalModel):
    """
    Absolute XYXY coordinates in pixels.
    Origin: top-left corner of the image.
    """

    xmin: float = Field(ge=0)
    ymin: float = Field(ge=0)
    xmax: float = Field(gt=0)
    ymax: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_coordinates(self) -> Self:
        if self.xmax <= self.xmin:
            raise ValueError("xmax must be greater than xmin")

        if self.ymax <= self.ymin:
            raise ValueError("ymax must be greater than ymin")

        return self

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.xmin + self.xmax) / 2,
            (self.ymin + self.ymax) / 2,
        )


#  Class Definition

class ClassDefinition(CanonicalModel):
    class_id: int = Field(ge=0)
    name: str = Field(min_length=1)


#Annotation

class Annotation(CanonicalModel):
    class_id: int = Field(ge=0)
    bbox: BoundingBox

    iscrowd: bool = False
    ignore: bool = False


# Image Sample

DatasetSplit = Literal[
    "train",
    "val",
    "test",
    "pool",
    "unassigned",
]


class ImageSample(CanonicalModel):
    image_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)

    width: int = Field(gt=0)
    height: int = Field(gt=0)

    split: DatasetSplit = "unassigned"

    annotations: tuple[Annotation, ...] = ()
    is_labeled: bool = True

    @model_validator(mode="after")
    def validate_annotations(self) -> Self:

        if not self.is_labeled and self.annotations:
            raise ValueError(
                "Unlabeled image cannot contain annotations"
            )

        for annotation in self.annotations:
            bbox = annotation.bbox

            if bbox.xmax > self.width:
                raise ValueError(
                    "Bounding box exceeds image width"
                )

            if bbox.ymax > self.height:
                raise ValueError(
                    "Bounding box exceeds image height"
                )

        return self

    @property
    def num_objects(self) -> int:
        return len(self.annotations)


# 6. Detection Dataset

class DetectionDataset(CanonicalModel):
    dataset_id: str = Field(min_length=1)
    name: str = Field(min_length=1)

    schema_version: Literal["1.0"] = "1.0"

    root_dir: str = Field(min_length=1)

    source_format: Literal[
        "yolo",
        "coco",
        "voc",
        "canonical",
    ]

    classes: tuple[ClassDefinition, ...] = Field(
        min_length=1
    )

    samples: tuple[ImageSample, ...] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_dataset(self) -> Self:

        class_ids = [c.class_id for c in self.classes]
        class_names = [c.name for c in self.classes]

        if len(class_ids) != len(set(class_ids)):
            raise ValueError("Duplicate class IDs")

        if len(class_names) != len(set(class_names)):
            raise ValueError("Duplicate class names")

        image_ids = [s.image_id for s in self.samples]

        if len(image_ids) != len(set(image_ids)):
            raise ValueError("Duplicate image IDs")

        valid_class_ids = set(class_ids)

        for sample in self.samples:
            for annotation in sample.annotations:

                if annotation.class_id not in valid_class_ids:
                    raise ValueError(
                        f"Unknown class ID "
                        f"{annotation.class_id} "
                        f"in image {sample.image_id}"
                    )

        return self

    @property
    def num_images(self) -> int:
        return len(self.samples)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def num_objects(self) -> int:
        return sum(
            sample.num_objects
            for sample in self.samples
        )

    def get_split(
        self,
        split: DatasetSplit,
    ) -> tuple[ImageSample, ...]:

        return tuple(
            sample
            for sample in self.samples
            if sample.split == split
        )
