"""SQLite job records; the active-job index prevents duplicate submissions."""

import json
from datetime import datetime, timezone
from pathlib import Path

from ..experiments import ExperimentStore
from ..orchestration.events import emit
from .schemas import Job


def now():
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, database_path):
        self.store = ExperimentStore(database_path)
        with self.store.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active_job_per_workflow ON jobs(workflow_id) WHERE status IN ('queued','running','cancelling')")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active_or_orphaned_job_per_workflow ON jobs(workflow_id) WHERE status IN ('queued','running','cancelling','orphaned')")

    @staticmethod
    def read(db, job_id):
        row = db.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        return Job.model_validate_json(row[0])

    @staticmethod
    def write(db, job):
        previous = db.execute("SELECT status FROM jobs WHERE id=?", (job.job_id,)).fetchone()
        db.execute("UPDATE jobs SET status=?,payload=? WHERE id=?", (job.status, job.model_dump_json(), job.job_id))
        if previous and previous[0] != job.status and job.status in ("completed", "failed", "cancelled", "interrupted"):
            emit(db, "Job" + job.status.capitalize(), job_id=job.job_id,
                 workflow_id=job.workflow_id, payload={"operation": job.operation, "status": job.status})

    def get(self, job_id):
        with self.store.transaction() as db:
            return self.read(db, job_id)

    def list(self, workflow_id=None):
        with self.store.transaction() as db:
            if workflow_id is None:
                rows = db.execute("SELECT payload FROM jobs ORDER BY rowid DESC")
            else:
                rows = db.execute("SELECT payload FROM jobs WHERE workflow_id=? ORDER BY rowid DESC", (workflow_id,))
            return tuple(Job.model_validate_json(row[0]) for row in rows)
