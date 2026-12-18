"""Local stdio MCP server exposing only controlled workflow operations."""

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from visionforge.core.experiments import Objective
from visionforge.workflows import RefinementPlan, WorkflowConfig
from visionforge.tasks.object_detection.data.preparation import DatasetPreparationConfig
from .telemetry import identifiers, record

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE = str(Path(os.environ.get("VISIONFORGE_DB", PROJECT_ROOT / "artifacts" / "visionforge.db")).expanduser().resolve())

mcp = FastMCP("visionforge-detection", instructions=(
    "Operate object-detection workflows through the state machine. Use submit_job for long-running execution; "
    "check job status occasionally without continuous polling. "
    "Use prepare_dataset to validate and split an input dataset before creating a workflow; no custom scripts are needed. "
    "Read state and gap evidence before proposing a plan. Never fabricate human annotation reviews. "
    "If the user has not chosen a review mode, ask them to select manual, hybrid or autonomous before creating a workflow. "
    "Hybrid and autonomous need an explicitly trusted labeled pool; do not assume trust. "
    "Unknown KPI or incomparable evaluation is not success. Recover only after the prior worker has stopped."
))


def _call(tool, **arguments):
    call_id = uuid.uuid4().hex
    started = time.monotonic()
    workflow_id, job_id = arguments.get("workflow_id"), arguments.get("job_id")
    Path(DATABASE).parent.mkdir(parents=True, exist_ok=True)
    record(DATABASE, call_id=call_id, phase="started", tool=tool, workflow_id=workflow_id, job_id=job_id)
    try:
        request = {"database_path": DATABASE, "tool": tool, "arguments": arguments}
        process = subprocess.run([sys.executable, "-m", "visionforge.agent.worker"],
                                 input=json.dumps(request, ensure_ascii=False, allow_nan=False),
                                 text=True, stdout=subprocess.PIPE, stderr=None, cwd=str(PROJECT_ROOT), check=False)
        try:
            response = json.loads(process.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Workflow worker did not return a valid response; inspect server stderr") from exc
        if process.returncode != 0 or not response.get("ok"):
            raise RuntimeError(response.get("error", "Workflow worker failed"))
        result = response["result"]
        wf, job, stage, status = identifiers(result)
        record(DATABASE, call_id=call_id, phase="finished", tool=tool,
               workflow_id=workflow_id or wf, job_id=job_id or job,
               stage=stage, outcome=status or "success", elapsed_ms=round((time.monotonic() - started) * 1000, 1))
        return result
    except Exception as exc:
        record(DATABASE, call_id=call_id, phase="failed", tool=tool, workflow_id=workflow_id,
               job_id=job_id, elapsed_ms=round((time.monotonic() - started) * 1000, 1), error_type=type(exc).__name__)
        raise


@mcp.tool()
def start_event_runner(workflow_id: str) -> dict[str, Any]:
    """Start an opt-in event runner for an idle workflow; does not resume interrupted operations."""
    return _call("start_event_runner", workflow_id=workflow_id)


@mcp.tool()
def list_orchestration_events(workflow_id: str, limit: int = 100) -> dict[str, Any]:
    """List durable event delivery states and reconciliation errors for a workflow."""
    return _call("list_orchestration_events", workflow_id=workflow_id, limit=limit)


@mcp.tool()
def get_system_capabilities() -> dict[str, Any]:
    """Discover available GPUs, CUDA, registered models and dataset formats."""
    return _call("get_system_capabilities")


@mcp.tool()
def submit_experiment(preparation: DatasetPreparationConfig, name: str, workflow_config: dict[str, Any],
                      objectives: list[Objective]) -> dict[str, Any]:
    """Start one background job for dataset preparation, workflow creation and automatic execution.

    Workflow config is validated before launch. Its dataset and pool paths are supplied by preparation.
    """
    return _call("submit_experiment", preparation=preparation.model_dump(mode="json"), name=name,
                 workflow_config=workflow_config, objectives=[item.model_dump(mode="json") for item in objectives])


@mcp.tool()
def submit_dataset_inspection(config: DatasetPreparationConfig) -> dict[str, Any]:
    """Inspect split and class statistics and validate annotations as a background job."""
    return _call("submit_dataset_inspection", config=config.model_dump(mode="json"))


@mcp.tool()
def submit_dataset_preparation(config: DatasetPreparationConfig) -> dict[str, Any]:
    """Start dataset validation and preparation as a tracked background job."""
    return _call("submit_dataset_preparation", config=config.model_dump(mode="json"))


@mcp.tool()
def wait_for_job(job_id: str, timeout_seconds: int = 30) -> dict[str, Any]:
    """Wait up to 60 seconds for a job; return its current status on timeout."""
    return _call("wait_for_job", job_id=job_id, timeout_seconds=timeout_seconds)


@mcp.tool()
def prepare_dataset(config: DatasetPreparationConfig) -> dict[str, Any]:
    """Validate a dataset and create deterministic canonical train/pool inputs while preserving val/test.

    Can take several minutes for large datasets. Does not copy images or change source files.
    """
    return _call("prepare_dataset", config=config.model_dump(mode="json"))


@mcp.tool()
def create_workflow(name: str, config: WorkflowConfig, objectives: list[Objective], session_id: str | None = None) -> dict[str, Any]:
    """Create a persisted object-detection workflow with explicit budgets and KPI objectives."""
    return _call("create_workflow", name=name, config=config.model_dump(mode="json"),
                 objectives=[o.model_dump(mode="json") for o in objectives], session_id=session_id)


@mcp.tool()
def get_workflow_state(workflow_id: str) -> dict[str, Any]:
    """Read the exact saved state of a workflow."""
    return _call("get_workflow_state", workflow_id=workflow_id)


@mcp.tool()
def get_workflow_context(workflow_id: str, limit: int = 10) -> dict[str, Any]:
    """Read bounded state, KPI, gap and candidate evidence for the next decision."""
    return _call("get_workflow_context", workflow_id=workflow_id, limit=limit)


@mcp.tool()
def advance_workflow(workflow_id: str) -> dict[str, Any]:
    """Execute one permitted workflow step; may train, evaluate or mine on local resources."""
    return _call("advance_workflow", workflow_id=workflow_id)


@mcp.tool()
def run_until_blocked(workflow_id: str) -> dict[str, Any]:
    """Execute workflow steps until planning, annotation review, failure or a terminal state."""
    return _call("run_until_blocked", workflow_id=workflow_id)


@mcp.tool()
def get_gap_report(workflow_id: str, limit: int = 10) -> dict[str, Any]:
    """Read weak classes and ranked weak images; limit is between 1 and 100."""
    return _call("get_gap_report", workflow_id=workflow_id, limit=limit)


@mcp.tool()
def submit_refinement_plan(workflow_id: str, plan: RefinementPlan) -> dict[str, Any]:
    """Submit a plan for policy validation; this does not approve annotations."""
    return _call("submit_refinement_plan", workflow_id=workflow_id, plan=plan.model_dump(mode="json"))


@mcp.tool()
def create_review_template(workflow_id: str, output_path: str) -> dict[str, Any]:
    """Create a reject-by-default review template for a human to inspect."""
    return _call("create_review_template", workflow_id=workflow_id, output_path=output_path)


@mcp.tool()
def submit_annotation_reviews(workflow_id: str, reviews_path: str) -> dict[str, Any]:
    """Submit an existing human-reviewed annotation file; do not fabricate approvals."""
    return _call("submit_annotation_reviews", workflow_id=workflow_id, reviews_path=reviews_path)


@mcp.tool()
def export_workflow_report(workflow_id: str) -> dict[str, Any]:
    """Create a managed JSON report with evaluation metrics per experiment and verified best checkpoint."""
    return _call("export_workflow_report", workflow_id=workflow_id)


@mcp.tool()
def compare_experiments(left_run_id: str, right_run_id: str) -> dict[str, Any]:
    """Compare two completed evaluation runs and report protocol incompatibilities."""
    return _call("compare_experiments", left_run_id=left_run_id, right_run_id=right_run_id)


@mcp.tool()
def get_workflow_result(workflow_id: str) -> dict[str, Any]:
    """Get KPI state and the verified selected checkpoint, if available."""
    return _call("get_workflow_result", workflow_id=workflow_id)


@mcp.tool()
def resume_workflow(workflow_id: str | None = None, run_id: str | None = None) -> dict[str, Any]:
    """Verify and resume an idle, failed or interrupted workflow without rewinding completed steps.

    Supply exactly one workflow ID or its latest run ID. Active or orphaned workers block resume.
    Existing checkpoint, dataset and reports must verify. This prepares state; start the event runner afterwards.
    """
    return _call("resume_workflow", workflow_id=workflow_id, run_id=run_id)


@mcp.tool()
def retry_workflow(workflow_id: str) -> dict[str, Any]:
    """Request a retry of a failed or paused step, subject to workflow budgets."""
    return _call("retry_workflow", workflow_id=workflow_id)


@mcp.tool()
def recover_workflow(workflow_id: str, worker_stopped: bool) -> dict[str, Any]:
    """Mark an interrupted operation failed only after the prior worker has actually stopped."""
    return _call("recover_workflow", workflow_id=workflow_id, worker_stopped=worker_stopped)


@mcp.tool()
def submit_job(workflow_id: str, operation: Literal["advance_workflow", "run_until_blocked", "run_with_planner"] = "run_until_blocked") -> dict[str, Any]:
    """Start a detached job; run_with_planner invokes Codex at planning and continues until review or terminal state."""
    return _call("submit_job", workflow_id=workflow_id, operation=operation)


@mcp.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Read persisted job state and measured progress; unavailable measurements are null."""
    return _call("get_job_status", job_id=job_id)


@mcp.tool()
def get_job_logs(job_id: str, max_bytes: int = 8192) -> dict[str, Any]:
    """Read up to 65536 bytes from the end of the job log."""
    return _call("get_job_logs", job_id=job_id, max_bytes=max_bytes)


@mcp.tool()
def get_job_result(job_id: str) -> dict[str, Any]:
    """Retrieve a completed job's workflow result."""
    return _call("get_job_result", job_id=job_id)


@mcp.tool()
def cancel_job(job_id: str, force: bool = False) -> dict[str, Any]:
    """Request SIGTERM; force=true sends SIGKILL and may require workflow recovery."""
    return _call("cancel_job", job_id=job_id, force=force)


@mcp.tool()
def list_jobs(workflow_id: str | None = None, limit: int = 50) -> dict[str, Any]:
    """List persisted jobs, optionally filtered by workflow."""
    return _call("list_jobs", workflow_id=workflow_id, limit=limit)


if __name__ == "__main__":
    mcp.run(transport="stdio")
