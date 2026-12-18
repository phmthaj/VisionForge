"""Produce bounded observations from workflow state and stored reports."""

import json
from pathlib import Path
from .schemas import AgentContext


def gap_summary(state, limit=10):
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    if not state.gap_dir:
        raise ValueError("No gap report is available for the current round")
    folder = Path(state.gap_dir)
    report = json.loads((folder / "gap_report.json").read_text(encoding="utf-8"))
    weak = json.loads((folder / "weak_images.json").read_text(encoding="utf-8"))
    if report.get("dataset_id") != state.dataset_id:
        raise ValueError("Gap report dataset does not match workflow")
    classes = [x for x in report["classes"] if x.get("meets_kpi") is False
               or x.get("meets_precision_kpi") is False or x.get("meets_recall_kpi") is False]
    return {"dataset_id": report["dataset_id"], "num_images": report["num_images"],
            "num_weak_images": report["num_weak_images"], "tp": report["tp"], "fp": report["fp"],
            "fn": report["fn"], "weak_classes": classes[:limit], "weak_images": weak[:limit],
            "weak_images_returned": min(len(weak), limit), "path": str(folder)}


def workflow_context(workflow, workflow_id, limit=10):
    state = workflow.get(workflow_id)
    kpi = workflow.manager.check_kpi(state.session_id, state.evaluation_run_id).model_dump(mode="json") if state.evaluation_run_id else None
    gap = gap_summary(state, limit) if state.gap_dir else None
    mining = None
    if state.mining_result_path:
        result = json.loads(Path(state.mining_result_path).read_text(encoding="utf-8"))
        mining = {"selected_count": len(result["selected"]), "excluded_count": len(result["excluded"]),
                  "candidates": result["selected"][:limit], "path": state.mining_result_path}
    validation = None
    if state.auto_validation_path:
        report = json.loads(Path(state.auto_validation_path).read_text(encoding="utf-8"))
        validation = {"path": state.auto_validation_path, "counts": {kind: sum(e["decision"] == kind for e in report["entries"])
                      for kind in ("approved", "rejected", "needs_review")},
                      "needs_review": [e for e in report["entries"] if e["decision"] == "needs_review"][:limit]}
    actions = {"planning": "submit_refinement_plan", "awaiting_review": "create_review_template and obtain human review",
               "failed": "inspect error; retry only if safe", "paused": "investigate KPI or comparability",
               "completed": "get_workflow_result", "budget_exhausted": "get_workflow_result"}
    action = "wait for the active operation" if state.in_progress else actions.get(state.stage, "advance_workflow or run_until_blocked")
    return AgentContext(workflow_id=state.workflow_id, session_id=state.session_id,
                        experiment_id=state.experiment_id, stage=state.stage, round=state.round,
                        in_progress=state.in_progress, dataset_id=state.dataset_id, kpi=kpi,
                        review_mode=state.config.review_mode, validation_summary=validation,
                        gap_summary=gap, mining_summary=mining, next_action=action,
                        stop_reason=state.stop_reason, error=state.error)
