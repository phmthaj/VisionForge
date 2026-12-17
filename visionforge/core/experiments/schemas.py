"""Task-independent experiment tracking contracts."""

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def now_utc():
    return datetime.now(timezone.utc)


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Objective(Schema):
    metric: str = Field(min_length=1)
    operator: Literal[">=", "<=", ">", "<", "=="]
    target: float


class Budget(Schema):
    max_rounds: int | None = Field(default=None, ge=0)
    max_epochs_per_round: int | None = Field(default=None, ge=1)


class Session(Schema):
    session_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    name: str = Field(min_length=1)
    task: str = Field(min_length=1)
    objectives: tuple[Objective, ...] = ()
    budget: Budget = Field(default_factory=Budget)
    status: Literal["active", "completed", "cancelled"] = "active"
    created_at: datetime = Field(default_factory=now_utc)


class Experiment(Schema):
    experiment_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    session_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    task: str = Field(min_length=1)
    parent_experiment_id: str | None = None
    round: int = Field(default=0, ge=0)
    is_baseline: bool = False
    dataset_id: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    config: dict[str, Any] = Field(default_factory=dict)
    status: Literal["pending", "running", "completed", "failed", "cancelled"] = "pending"
    created_at: datetime = Field(default_factory=now_utc)


class Run(Schema):
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    experiment_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    config: dict[str, Any] = Field(default_factory=dict)
    status: Literal["pending", "running", "completed", "failed", "cancelled"] = "pending"
    created_at: datetime = Field(default_factory=now_utc)


class Artifact(Schema):
    artifact_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    run_id: str | None = None
    kind: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=now_utc)


class EvaluationContext(Schema):
    """Fingerprints must identify actual evaluated content, not just dataset names."""
    evaluation_set_fingerprint: str | None = None
    class_mapping_fingerprint: str | None = None
    metric_protocol: str | None = None
    confidence_threshold: float | Literal["not_applicable"] | None = None
    iou_threshold: float | Literal["not_applicable"] | None = None
    image_count: int | None = Field(default=None, ge=1)
    parameters: dict[str, Any] | None = None

    @field_validator("evaluation_set_fingerprint", "class_mapping_fingerprint", "metric_protocol")
    @classmethod
    def nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Evaluation provenance must not be blank")
        return value


class MetricResult(Schema):
    metric: str
    operator: str
    target: float
    value: float | None
    status: Literal["passed", "failed", "unknown"]


class KPICheck(Schema):
    status: Literal["passed", "failed", "unknown"]
    results: tuple[MetricResult, ...]


class Comparison(Schema):
    left_run_id: str
    right_run_id: str
    comparable: bool
    reasons: tuple[str, ...]
    metrics: dict[str, dict[str, float | None]]
