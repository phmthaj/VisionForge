"""Contracts for review-only, gap-driven candidate mining."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from ..data.schemas import BoundingBox


class MiningModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class MiningConfig(MiningModel):
    budget: int = Field(default=20, ge=1)
    max_queries: int = Field(default=20, ge=1)
    query_mode: Literal["image", "object"] = "image"
    diversity_weight: float = Field(default=0.3, ge=0, le=1)
    near_duplicate_hamming: int = Field(default=2, ge=0, le=64)
    min_similarity: float = Field(default=-1, ge=-1, le=1)
    embedding_batch_size: int = Field(default=8, ge=1, le=256)


class MiningQuery(MiningModel):
    query_id: str
    image_id: str
    file_path: str
    bbox: BoundingBox | None = None
    evidence: str
    weak_score: float = Field(ge=0, le=1)


class Candidate(MiningModel):
    image_id: str
    file_path: str
    split: Literal["pool", "unassigned"]
    is_labeled: bool
    image_sha256: str | None = None
    annotations_sha256: str | None = None
    similarity: float = Field(ge=-1, le=1)
    query_id: str
    query_image_id: str
    query_evidence: str
    diversity_similarity: float | None = None
    selection_score: float
    reason: str
    requires_annotation_review: Literal[True] = True


class ExcludedCandidate(MiningModel):
    image_id: str
    reason: str
    reference_image_id: str | None = None
    reference_split: str | None = None
    hamming_distance: int | None = None


class MiningResult(MiningModel):
    dataset_id: str
    pool_dataset_id: str
    reference_root_dir: str
    pool_root_dir: str
    embedding_model: str
    config: MiningConfig
    queries: tuple[MiningQuery, ...]
    selected: tuple[Candidate, ...]
    excluded: tuple[ExcludedCandidate, ...]
    candidate_count: int
    limitations: tuple[str, ...]
