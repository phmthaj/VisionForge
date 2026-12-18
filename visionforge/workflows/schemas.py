"""Contracts for a controlled, resumable DEFT workflow."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class WorkflowModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class WorkflowConfig(WorkflowModel):
    dataset_path: str = Field(min_length=1)
    pool_path: str | None = None
    review_mode: Literal["manual", "autonomous", "hybrid"] = "manual"
    trusted_labeled_pool: bool = False
    auto_confidence: float = Field(default=0.8, gt=0, le=1)
    auto_iou: float = Field(default=0.5, gt=0, le=1)
    model_name: str = "yolo11n"
    model_family: str = "yolo"
    max_agent_calls: int = Field(default=20, ge=0)
    max_rounds: int = Field(default=1, ge=0)
    max_epochs_per_round: int = Field(default=10, ge=1)
    baseline_epochs: int = Field(default=1, ge=1)
    max_mining_candidates: int = Field(default=20, ge=1)
    max_augmented_images_per_round: int = Field(default=100, ge=0)
    max_training_attempts_per_round: int = Field(default=1, ge=1)
    metric: str = "map50"
    direction: Literal["min", "max"] = "max"
    training: dict[str, Any] = Field(default_factory=dict, description="TrainingConfig fields, e.g. batch_size, device, patience; do not use backend-specific batch.")
    evaluation: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_limits(self):
        if self.review_mode != "manual" and self.max_rounds > 0 and (not self.pool_path or not self.trusted_labeled_pool):
            raise ValueError("Autonomous and hybrid refinement require an explicitly trusted labeled pool")
        if self.baseline_epochs > self.max_epochs_per_round:
            raise ValueError("Baseline epochs exceed the per-round budget")
        if self.evaluation.get("split", "val") != "val":
            raise ValueError("DEFT improvement loop may evaluate only the validation split")
        if "epochs" in self.training:
            raise ValueError("Set epochs using baseline_epochs or the refinement plan")
        return self


class RefinementPlan(WorkflowModel):
    target_class_ids: tuple[int, ...] = ()
    mining_budget: int = Field(ge=1)
    augmentation: tuple[Literal["brightness", "contrast", "gamma", "gaussian_blur", "horizontal_flip", "scale_down"], ...] = ()
    epochs: int = Field(ge=1)
    max_augmented_images: int = Field(default=100, ge=0)

    @model_validator(mode="after")
    def validate_plan(self):
        if len(set(self.target_class_ids)) != len(self.target_class_ids) or any(i < 0 for i in self.target_class_ids):
            raise ValueError("Target class IDs must be unique and nonnegative")
        if len(set(self.augmentation)) != len(self.augmentation):
            raise ValueError("Augmentation operations must be unique")
        return self


class WorkflowState(WorkflowModel):
    workflow_id: str
    session_id: str
    experiment_id: str
    config: WorkflowConfig
    stage: Literal["initialized", "data_prepared", "evaluating", "analyzing_gaps", "planning",
                   "mining", "validating_candidates", "awaiting_review", "refining", "completed", "budget_exhausted", "failed", "paused"] = "initialized"
    round: int = Field(default=0, ge=0)
    revision: int = Field(default=0, ge=0)
    in_progress: bool = False
    active_run_id: str | None = None
    training_attempts: int = Field(default=0, ge=0)
    dataset_path: str
    dataset_id: str
    validated_fingerprint: str | None = None
    prepared_dataset_path: str | None = None
    export_report_path: str | None = None
    export_fingerprint: str | None = None
    model_artifact_path: str | None = None
    evaluation_run_id: str | None = None
    predictions_path: str | None = None
    baseline_run_id: str | None = None
    gap_dir: str | None = None
    mining_result_path: str | None = None
    plan: RefinementPlan | None = None
    auto_validation_path: str | None = None
    auto_validation_sha256: str | None = None
    reviews_path: str | None = None
    reviews_sha256: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    failed_stage: str | None = None


class WorkflowResult(WorkflowModel):
    state: WorkflowState
    best_experiment: dict[str, Any] | None = None
    kpi: dict[str, Any] | None = None
