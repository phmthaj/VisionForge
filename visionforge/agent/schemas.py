"""Small, serializable agent-facing workflow context."""

from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class AgentContext(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    workflow_id: str
    session_id: str
    experiment_id: str
    stage: str
    round: int = Field(ge=0)
    review_mode: str = "manual"
    validation_summary: dict[str, Any] | None = None
    in_progress: bool
    dataset_id: str
    kpi: dict[str, Any] | None = None
    gap_summary: dict[str, Any] | None = None
    mining_summary: dict[str, Any] | None = None
    active_job: dict[str, Any] | None = None
    next_action: str
    stop_reason: str | None = None
    error: str | None = None
