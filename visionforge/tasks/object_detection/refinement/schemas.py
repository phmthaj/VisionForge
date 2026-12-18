"""Review, augmentation and dataset-version contracts."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from ..data.schemas import Annotation


class RefinementModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class AnnotationReview(RefinementModel):
    image_id: str
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer: str = Field(min_length=1)
    verdict: Literal["approved", "rejected"]
    annotations: tuple[Annotation, ...] = ()
    confirmed_background: bool = False

    @model_validator(mode="after")
    def verify_review(self):
        if not self.reviewer.strip():
            raise ValueError("Reviewer must not be blank")
        if self.verdict == "approved" and not self.annotations and not self.confirmed_background:
            raise ValueError("Empty approved annotations require confirmed_background")
        if self.confirmed_background and self.annotations:
            raise ValueError("Background image cannot have annotations")
        return self


class AutomaticDecision(RefinementModel):
    image_id: str
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    annotations_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verdict: Literal["approved", "rejected"]
    annotations: tuple[Annotation, ...] = ()
    policy_version: Literal["model_agreement_v1", "trusted_ground_truth_v1"] = "model_agreement_v1"



class AugmentationConfig(RefinementModel):
    operations: tuple[Literal["brightness", "contrast", "gamma", "gaussian_blur", "horizontal_flip", "scale_down"], ...] = ()
    target_class_ids: tuple[int, ...] = ()
    target_min_class_counts: dict[int, int] = Field(default_factory=dict)
    brightness_factor: float = Field(default=0.7, gt=0, le=2)
    contrast_factor: float = Field(default=0.8, gt=0, le=2)
    gamma: float = Field(default=1.3, gt=0, le=5)
    blur_radius: float = Field(default=1.0, gt=0, le=10)
    scale_factor: float = Field(default=0.8, gt=0, lt=1)
    max_augmented_images: int = Field(default=100, ge=0)

    @field_validator("target_min_class_counts")
    @classmethod
    def validate_targets(cls, values):
        if any(key < 0 or value < 0 for key, value in values.items()):
            raise ValueError("Class IDs and target counts must be nonnegative")
        return values

    @model_validator(mode="after")
    def check_operations(self):
        if len(set(self.operations)) != len(self.operations):
            raise ValueError("Augmentation operations must be unique")
        if len(set(self.target_class_ids)) != len(self.target_class_ids) or any(i < 0 for i in self.target_class_ids):
            raise ValueError("Target class IDs must be unique and nonnegative")
        return self


class RefinementConfig(RefinementModel):
    dataset_id: str = Field(min_length=1)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    near_duplicate_hamming: int = Field(default=2, ge=0, le=64)


class RefinementResult(RefinementModel):
    dataset_id: str
    parent_dataset_id: str
    pool_dataset_id: str
    version_dir: str
    canonical_path: str
    manifest_path: str
    added_images: int
    augmented_images: int
    rejected_images: int
    class_counts_before: dict[int, int]
    class_counts_after: dict[int, int]
    limitations: tuple[str, ...]
