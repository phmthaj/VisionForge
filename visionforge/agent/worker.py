"""Isolated worker keeps ML-library stdout away from MCP's stdio transport."""

import contextlib
import json
import os
import sys
import traceback

from .tools import WorkflowTools

ALLOWED = frozenset({"start_event_runner", "list_orchestration_events", "submit_experiment", "export_workflow_report", "compare_experiments", "get_system_capabilities", "submit_dataset_inspection", "submit_dataset_preparation", "wait_for_job", "prepare_dataset", "create_workflow", "get_workflow_state", "get_workflow_context", "advance_workflow",
                     "run_until_blocked", "get_gap_report", "submit_refinement_plan", "create_review_template",
                     "submit_annotation_reviews", "get_workflow_result", "resume_workflow", "retry_workflow", "recover_workflow",
                     "submit_job", "get_job_status", "get_job_logs", "get_job_result", "cancel_job", "list_jobs"})


def main():
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    try:
        request = json.load(sys.stdin)
        name = request["tool"]
        if name not in ALLOWED:
            raise ValueError("Unknown workflow tool")
        with contextlib.redirect_stdout(sys.stderr):
            service = WorkflowTools(request["database_path"])
            result = getattr(service, name)(**request.get("arguments", {}))
        protocol.write(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False) + "\n")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        protocol.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n")
        sys.exit(1)
    finally:
        protocol.close()


if __name__ == "__main__":
    main()
