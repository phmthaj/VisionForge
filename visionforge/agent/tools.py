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

    def get_workflow_result(self, workflow_id):
        return self.workflow.result(workflow_id).model_dump(mode="json")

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
