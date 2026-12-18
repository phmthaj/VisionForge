"""Job metadata; progress is reported only when measured."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class Job(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    job_id: str
    workflow_id: str
    session_id: str | None = None
    experiment_id: str | None = None
    operation: Literal["advance_workflow", "run_until_blocked", "run_with_planner", "prepare_dataset", "inspect_dataset", "prepare_and_run"]
    inputs: dict[str, Any] = Field(default_factory=dict)
    status: Literal["queued", "running", "cancelling", "orphaned", "completed", "failed", "cancelled", "interrupted"]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    pid: int | None = Field(default=None, gt=0)
    process_start_token: str | None = None
    log_path: str
    error: str | None = None
    result: dict[str, Any] | None = None
