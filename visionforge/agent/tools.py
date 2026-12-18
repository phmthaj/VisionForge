"""Validated application-facing tool methods; business rules remain in DEFTWorkflow."""

import os
import time
from visionforge.core.experiments import ExperimentManager
from visionforge.core.jobs import JobManager
from visionforge.workflows import DEFTWorkflow
from .context import gap_summary, workflow_context


class WorkflowTools:
    def __init__(self, database_path, executor=None):
        self.workflow = DEFTWorkflow(ExperimentManager(database_path), executor)
        self.jobs = JobManager(database_path, max_parallel_jobs=int(os.environ.get("VISIONFORGE_MAX_PARALLEL_JOBS", "1")))
        self._custom_executor = executor is not None

    def _ensure_no_job(self, workflow_id):
        if self.jobs.active_for_workflow(workflow_id) is not None:
            raise ValueError("Workflow already has an active background job")

    def prepare_dataset(self, config):
        from pathlib import Path
        from visionforge.tasks.object_detection.data.preparation import prepare_dataset
        root = Path(self.workflow.manager.store.path).parent / "prepared_datasets"
        return prepare_dataset(config, root).model_dump(mode="json")

    def list_orchestration_events(self, workflow_id, limit=100):
        from visionforge.core.orchestration.events import EventStore
        return {"events": EventStore(self.workflow.manager.store).list(workflow_id, limit)}

    def start_event_runner(self, workflow_id):
        import subprocess
        import sys
        from pathlib import Path
        from visionforge.core.orchestration.runner import EventRunner
        runner = EventRunner(self.jobs.database_path, workflow_id)
        runner.activate()
        log_dir = Path(self.jobs.database_path).parent / 'orchestration_logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f'{workflow_id}.log'
        with log_path.open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-m', 'visionforge.core.orchestration.runner',
                         '--database', self.jobs.database_path, '--workflow', workflow_id],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, close_fds=True)
        return {"workflow_id": workflow_id, "pid": process.pid, "log_path": str(log_path),
                "status": "starting"}

    def get_system_capabilities(self):
        from visionforge.application.discovery import get_system_capabilities
        return get_system_capabilities()

    def submit_experiment(self, preparation, name, workflow_config, objectives):
        job = self.jobs.submit_experiment(preparation, name, workflow_config, objectives)
        return {"status": job.status, "job_id": job.job_id, "operation": job.operation,
                "next_action": {"tool": "get_job_status", "arguments": {"job_id": job.job_id}}}

    def submit_dataset_inspection(self, config):
        job = self.jobs.submit_preparation(config, operation="inspect_dataset")
        return {"status": job.status, "job_id": job.job_id, "operation": job.operation,
                "next_action": {"tool": "wait_for_job", "arguments": {"job_id": job.job_id}}}

    def submit_dataset_preparation(self, config):
        job = self.jobs.submit_preparation(config)
        return {"status": job.status, "job_id": job.job_id, "operation": job.operation,
                "next_action": {"tool": "wait_for_job", "arguments": {"job_id": job.job_id}}}

    def wait_for_job(self, job_id, timeout_seconds=30):
        if not 0 <= timeout_seconds <= 60:
            raise ValueError("timeout_seconds must be between 0 and 60")
        deadline = time.monotonic() + timeout_seconds
        while True:
            status = self.jobs.get_job_status(job_id)
            if status["job"]["status"] not in ("queued", "running", "cancelling") or time.monotonic() >= deadline:
                return status
            time.sleep(min(.25, max(0, deadline - time.monotonic())))

    def create_workflow(self, name, config, objectives, session_id=None):
        return self.workflow.create(config, name=name, objectives=objectives, session_id=session_id).model_dump(mode="json")

    def get_workflow_state(self, workflow_id):
        return self.workflow.get(workflow_id).model_dump(mode="json")

    def get_workflow_context(self, workflow_id, limit=10):
        context = workflow_context(self.workflow, workflow_id, limit)
        job = self.jobs.active_for_workflow(workflow_id)
        if job is not None:
            context = context.model_copy(update={"active_job": job.model_dump(mode="json", exclude={"result"}),
                                                 "next_action": "get_job_status"})
        return context.model_dump(mode="json")

    def advance_workflow(self, workflow_id):
        self._ensure_no_job(workflow_id)
        if self._custom_executor:
            return self.workflow.advance(workflow_id).model_dump(mode="json")
        return self._wait_for_job(workflow_id, "advance_workflow")

    def run_until_blocked(self, workflow_id):
        self._ensure_no_job(workflow_id)
        if self._custom_executor:
            return self.workflow.run_until_blocked(workflow_id).model_dump(mode="json")
        return self._wait_for_job(workflow_id, "run_until_blocked")

    def _wait_for_job(self, workflow_id, operation):
        # Synchronous calls use the same scheduler, so they cannot bypass
        # the one-job capacity limit. Polling here is local, not an LLM call.
        job = self.jobs.submit_job(workflow_id, operation)
        while True:
            job = self.jobs._reconcile(self.jobs.jobs.get(job.job_id))
            if job.status == "completed":
                return job.result["state"]
            if job.status in ("failed", "cancelled", "interrupted", "orphaned"):
                raise RuntimeError(f"Workflow job {job.job_id} {job.status}: {job.error}")
            time.sleep(.25)

    def get_gap_report(self, workflow_id, limit=10):
        return gap_summary(self.workflow.get(workflow_id), limit)

    def submit_refinement_plan(self, workflow_id, plan):
        self._ensure_no_job(workflow_id)
        return self.workflow.submit_plan(workflow_id, plan).model_dump(mode="json")

    def create_review_template(self, workflow_id, output_path):
        self._ensure_no_job(workflow_id)
        path = self.workflow.create_review_template(workflow_id, output_path)
        return {"path": str(path), "status": "requires_human_review"}

    def submit_annotation_reviews(self, workflow_id, reviews_path):
        self._ensure_no_job(workflow_id)
        return self.workflow.submit_reviews(workflow_id, reviews_path).model_dump(mode="json")

    def export_workflow_report(self, workflow_id):
        from visionforge.application.reporting import export_workflow_report
        return export_workflow_report(self.workflow, workflow_id)

    def compare_experiments(self, left_run_id, right_run_id):
        return self.workflow.manager.compare_experiments(left_run_id, right_run_id).model_dump(mode="json")

    def get_workflow_result(self, workflow_id):
        return self.workflow.result(workflow_id).model_dump(mode="json")

    def resume_workflow(self, workflow_id=None, run_id=None):
        if (workflow_id is None) == (run_id is None):
            raise ValueError("Provide exactly one of workflow_id or run_id")
        if run_id is not None:
            run = self.workflow.manager.store.get_run(run_id)
            workflow_id = run.config.get("workflow_id")
            if not workflow_id:
                raise ValueError("Run is not associated with a workflow")
            current = self.workflow.get(workflow_id)
            if run.experiment_id != current.experiment_id:
                raise ValueError("Cannot rewind to a run from an earlier experiment")
            matching = [r for r in self.workflow.manager.store.list_runs(current.experiment_id)
                        if r.config.get('workflow_id') == workflow_id]
            if not matching or matching[-1].run_id != run_id:
                raise ValueError("Use the latest run or workflow_id; historical runs cannot rewind workflow state")
        self._ensure_no_job(workflow_id)
        state = self.workflow.get(workflow_id)
        jobs = self.jobs.list_jobs(workflow_id, limit=1)
        if state.in_progress:
            if not jobs or jobs[0]['status'] not in ('interrupted', 'cancelled'):
                raise ValueError("Cannot prove the interrupted worker stopped; inspect process identity before recovery")
            state = self.workflow.recover_interrupted(workflow_id, worker_stopped=True)
        if state.stage in ('completed', 'budget_exhausted'):
            return {"state": state.model_dump(mode='json'), "workflow_id": workflow_id,
                    "status": "terminal", "next_action": {"tool": "get_workflow_result", "arguments": {"workflow_id": workflow_id}}}
        if state.stage == 'paused' and state.stop_reason == 'No candidate passed automatic validation':
            state = self.workflow.resume_validation(workflow_id)
        elif state.stage in ('failed', 'paused'):
            target = state.failed_stage if state.stage == 'failed' else 'evaluating'
            from visionforge.tasks.object_detection.models.schemas import TrainingConfig, EvaluationConfig
            TrainingConfig.model_validate(state.config.training)
            EvaluationConfig.model_validate(state.config.evaluation)
            if target == 'data_prepared' and state.training_attempts >= state.config.max_training_attempts_per_round:
                raise ValueError('Training attempt budget exhausted; resume does not grant additional attempts')
            if target != 'initialized':
                self.workflow.executor._validated_dataset(state)
            if target in ('evaluating', 'validating_candidates') or (target == 'data_prepared' and state.round > 0):
                self.workflow._verify_model_artifact(state)
            state = self.workflow.retry(workflow_id)
        else:
            # Already idle at an executable step or a human/agent decision point.
            if state.prepared_dataset_path:
                self.workflow.executor._validated_dataset(state)
        from visionforge.core.orchestration.events import EventStore
        pending_errors = [e for e in EventStore(self.workflow.manager.store).list(workflow_id, 500)
                          if e['status'] in ('failed', 'needs_reconciliation')]
        if pending_errors:
            return {'state': state.model_dump(mode='json'), 'workflow_id': workflow_id,
                    'status': 'needs_reconciliation', 'reason': 'Unresolved event side effects require inspection',
                    'next_action': {'tool': 'list_orchestration_events', 'arguments': {'workflow_id': workflow_id}}}
        action = 'create_review_template' if state.stage == 'awaiting_review' else 'start_event_runner'
        return {"state": state.model_dump(mode="json"), "workflow_id": workflow_id,
                "status": "ready", "next_action": {"tool": action, "arguments": {"workflow_id": workflow_id}},
                "training_resume": "Incomplete training restarts the training step within its attempt budget; optimizer-state resume is not implied."}

    def retry_workflow(self, workflow_id):
        self._ensure_no_job(workflow_id)
        return self.workflow.retry(workflow_id).model_dump(mode="json")

    def recover_workflow(self, workflow_id, worker_stopped=False):
        self._ensure_no_job(workflow_id)
        return self.workflow.recover_interrupted(workflow_id, worker_stopped=worker_stopped).model_dump(mode="json")

    def submit_job(self, workflow_id, operation="run_until_blocked"):
        return self.jobs.submit_job(workflow_id, operation).model_dump(mode="json", exclude={"result"})

    def get_job_status(self, job_id):
        return self.jobs.get_job_status(job_id)

    def get_job_logs(self, job_id, max_bytes=8192):
        return self.jobs.get_job_logs(job_id, max_bytes)

    def get_job_result(self, job_id):
        return self.jobs.get_job_result(job_id)

    def cancel_job(self, job_id, force=False):
        return self.jobs.cancel_job(job_id, force=force).model_dump(mode="json", exclude={"result"})

    def list_jobs(self, workflow_id=None, limit=50):
        return {"jobs": self.jobs.list_jobs(workflow_id, limit)}
