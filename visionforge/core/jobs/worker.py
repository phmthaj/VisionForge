"""Detached worker entry point; never accepts arbitrary commands."""

import os
import signal
import sys
import traceback

from .manager import process_identity
from .store import JobStore, now


class JobCancelled(Exception):
    pass


def _cancel(signum, frame):
    raise JobCancelled("Cancellation requested")


def run(database_path, job_id):
    signal.signal(signal.SIGTERM, _cancel)
    store = JobStore(database_path)
    with store.store.transaction() as db:
        job = store.read(db, job_id)
        if job.status != "queued":
            return
        token = process_identity(os.getpid())
        if token is None:
            raise RuntimeError("Cannot establish worker process identity")
        job = job.model_copy(update={"status": "running", "started_at": now(), "pid": os.getpid(), "process_start_token": token})
        store.write(db, job)
    try:
        if job.operation == "prepare_and_run":
            from pathlib import Path
            from visionforge.tasks.object_detection.data.preparation import prepare_dataset
            from visionforge.core.experiments import ExperimentManager
            from visionforge.workflows import DEFTWorkflow
            from .planner import CodexPlanner, run_with_planner
            print("Preparing dataset for automatic workflow", flush=True)
            prepared = prepare_dataset(job.inputs['preparation'], Path(database_path).parent / 'prepared_datasets')
            config = dict(job.inputs['workflow_config'])
            config.update(dataset_path=prepared.dataset_path, pool_path=prepared.pool_path)
            workflow = DEFTWorkflow(ExperimentManager(database_path))
            state = workflow.create(config, name=job.inputs['name'], objectives=job.inputs['objectives'])
            with store.store.transaction() as db:
                current = store.read(db, job_id)
                if current.status != 'running':
                    raise JobCancelled('Cancellation requested before workflow launch')
                current = current.model_copy(update={'workflow_id': state.workflow_id, 'session_id': state.session_id,
                                                     'experiment_id': state.experiment_id})
                db.execute('UPDATE jobs SET workflow_id=? WHERE id=?', (state.workflow_id, job_id))
                store.write(db, current)
                job = current
            print(f"Workflow created: {state.workflow_id}", flush=True)
            state = run_with_planner(workflow, state.workflow_id, CodexPlanner())
            result = {'preparation': prepared.model_dump(mode='json'), 'state': state.model_dump(mode='json'),
                      'workflow_result': workflow.result(state.workflow_id).model_dump(mode='json')}
        elif job.operation == "inspect_dataset":
            from collections import Counter
            from visionforge.tasks.object_detection.data.preparation import DatasetPreparationConfig, _load_source
            from visionforge.tasks.object_detection.data.validator import validate_dataset
            print("Inspecting and validating dataset", flush=True)
            _, dataset = _load_source(DatasetPreparationConfig.model_validate(job.inputs))
            report = validate_dataset(dataset)
            counts = Counter(a.class_id for s in dataset.samples for a in s.annotations)
            result = {"status": "completed", "dataset_id": dataset.dataset_id,
                      "splits": {name: len(dataset.get_split(name)) for name in ("train", "val", "test", "pool", "unassigned")},
                      "classes": [{"class_id": c.class_id, "name": c.name, "annotations": counts[c.class_id]} for c in dataset.classes],
                      "validation": report.to_summary(), "next_action": {"tool": "submit_dataset_preparation"}}
        elif job.operation == "prepare_dataset":
            from pathlib import Path
            from visionforge.tasks.object_detection.data.preparation import prepare_dataset
            print("Preparing and validating dataset", flush=True)
            prepared = prepare_dataset(job.inputs, Path(database_path).parent / "prepared_datasets")
            result = prepared.model_dump(mode="json")
            result.update(status="completed", next_action={"tool": "create_workflow"})
            print("Dataset preparation completed", flush=True)
        else:
            from visionforge.core.experiments import ExperimentManager
            from visionforge.workflows import DEFTWorkflow
            workflow = DEFTWorkflow(ExperimentManager(database_path))
            if job.operation == "advance_workflow":
                state = workflow.advance(job.workflow_id)
            elif job.operation == "run_with_planner":
                from .planner import CodexPlanner, run_with_planner
                state = run_with_planner(workflow, job.workflow_id, CodexPlanner())
            else:
                state = workflow.run_until_blocked(job.workflow_id)
            result = {"state": state.model_dump(mode="json"),
                      "workflow_result": workflow.result(job.workflow_id).model_dump(mode="json")}
        with store.store.transaction() as db:
            current = store.read(db, job_id)
            # If the operation returned, it completed even when cancellation
            # raced with the final state update.
            if current.status in ("running", "cancelling"):
                store.write(db, current.model_copy(update={"status": "completed", "finished_at": now(), "result": result}))
    except Exception as exc:
        traceback.print_exc()
        completed_result = None
        if isinstance(exc, JobCancelled) and "workflow" in locals():
            try:
                state = workflow.get(job.workflow_id)
                blocked = {"planning", "awaiting_review", "completed", "budget_exhausted", "paused"}
                if job.operation in ("run_until_blocked", "run_with_planner") and not state.in_progress and state.stage in blocked:
                    completed_result = {"state": state.model_dump(mode="json"),
                                        "workflow_result": workflow.result(job.workflow_id).model_dump(mode="json")}
            except Exception:
                pass
        with store.store.transaction() as db:
            current = store.read(db, job_id)
            if current.status in ("running", "cancelling"):
                status = "completed" if completed_result is not None else "cancelled" if isinstance(exc, JobCancelled) or current.status == "cancelling" else "failed"
                store.write(db, current.model_copy(update={"status": status, "finished_at": now(),
                            "result": completed_result, "error": None if completed_result else f"{type(exc).__name__}: {exc}"}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Expected database path and job ID")
    run(sys.argv[1], sys.argv[2])
