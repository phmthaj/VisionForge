"""Launch and supervise local detached workflow workers on POSIX/Linux."""

import csv
import math
import os
import signal
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .schemas import Job
from .store import JobStore, now

class JobCapacityError(ValueError):
    """Temporary scheduler capacity exhaustion."""


ACTIVE = frozenset({"queued", "running", "cancelling", "orphaned"})


def process_identity(pid):
    """Linux /proc start-time token prevents signalling an unrelated reused PID."""
    try:
        content = Path(f"/proc/{pid}/stat").read_text()
        tail = content[content.rfind(")") + 2:].split()
        if tail[0] == "Z":
            return None
        return tail[19]
    except (OSError, IndexError):
        return None


def process_group_has_live_members(group_id):
    """Conservatively quarantine groups with surviving non-zombie processes."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            content = (entry / "stat").read_text()
            tail = content[content.rfind(")") + 2:].split()
            if tail[0] != "Z" and int(tail[2]) == group_id:
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False


class JobManager:
    def __init__(self, database_path, max_parallel_jobs=1):
        if os.name != "posix" or not Path("/proc/self/stat").exists():
            raise RuntimeError("Local background jobs currently require Linux /proc")
        if max_parallel_jobs < 1:
            raise ValueError("max_parallel_jobs must be positive")
        self.jobs = JobStore(database_path)
        self.database_path = self.jobs.store.path
        self.max_parallel_jobs = max_parallel_jobs

    def active_for_workflow(self, workflow_id):
        for job in self.jobs.list(workflow_id):
            job = self._reconcile(job)
            if job.status in ACTIVE:
                return job
        return None

    def submit_job(self, workflow_id, operation="run_until_blocked"):
        if operation not in ("advance_workflow", "run_until_blocked", "run_with_planner"):
            raise ValueError("Unsupported job operation")
        from visionforge.workflows import DEFTWorkflow
        from visionforge.core.experiments import ExperimentManager
        workflow = DEFTWorkflow(ExperimentManager(self.database_path))
        state = workflow.get(workflow_id)
        if state.in_progress or state.stage in ("awaiting_review", "completed", "budget_exhausted", "failed", "paused") or (state.stage == "planning" and operation != "run_with_planner"):
            raise ValueError(f"Workflow cannot start a background job from {state.stage}")
        # Reconcile dead workers before checking the global capacity.
        for existing in self.jobs.list():
            self._reconcile(existing)
        job_id = f"job_{uuid.uuid4().hex}"
        log_dir = Path(self.database_path).parent / "job_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job = Job(job_id=job_id, workflow_id=workflow_id, session_id=state.session_id,
                  experiment_id=state.experiment_id, operation=operation,
                  status="queued", created_at=now(), log_path=str(log_dir / f"{job_id}.log"))
        return self._launch(job)

    def submit_preparation(self, config, operation="prepare_dataset"):
        if operation not in ("prepare_dataset", "inspect_dataset"):
            raise ValueError("Unsupported dataset job")
        from visionforge.tasks.object_detection.data.preparation import DatasetPreparationConfig
        config = DatasetPreparationConfig.model_validate(config)
        for existing in self.jobs.list():
            self._reconcile(existing)
        job_id = f"job_{uuid.uuid4().hex}"
        log_dir = Path(self.database_path).parent / "job_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job = Job(job_id=job_id, workflow_id=f"preparation_{job_id}", operation=operation,
                  inputs=config.model_dump(mode="json"), status="queued", created_at=now(),
                  log_path=str(log_dir / f"{job_id}.log"))
        return self._launch(job)

    def submit_experiment(self, preparation, name, workflow_config, objectives):
        from visionforge.tasks.object_detection.data.preparation import DatasetPreparationConfig
        from visionforge.workflows import WorkflowConfig
        from visionforge.core.experiments import Objective
        prep = DatasetPreparationConfig.model_validate(preparation)
        values = dict(workflow_config)
        values['dataset_path'] = prep.dataset_path
        if prep.pool_fraction:
            values['pool_path'] = 'pending_preparation'
        config = WorkflowConfig.model_validate(values)
        from visionforge.tasks.object_detection.models.schemas import TrainingConfig, EvaluationConfig
        TrainingConfig.model_validate(config.training)
        EvaluationConfig.model_validate(config.evaluation)
        objectives = [Objective.model_validate(item).model_dump(mode='json') for item in objectives]
        if not name.strip() or not objectives:
            raise ValueError('Experiment name and KPI objectives are required')
        if config.max_rounds and not prep.pool_fraction:
            raise ValueError('Refinement rounds require a nonzero candidate pool')
        for existing in self.jobs.list():
            self._reconcile(existing)
        job_id = f"job_{uuid.uuid4().hex}"
        log_dir = Path(self.database_path).parent / 'job_logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        job = Job(job_id=job_id, workflow_id=f'preparation_{job_id}', operation='prepare_and_run',
                  inputs={'preparation': prep.model_dump(mode='json'), 'name': name,
                          'workflow_config': config.model_dump(mode='json'), 'objectives': objectives},
                  status='queued', created_at=now(), log_path=str(log_dir / f'{job_id}.log'))
        return self._launch(job)

    def _launch(self, job):
        job_id, workflow_id = job.job_id, job.workflow_id
        with self.jobs.store.transaction() as db:
            count = db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running','cancelling','orphaned')").fetchone()[0]
            if count >= self.max_parallel_jobs:
                raise JobCapacityError("Background job capacity is exhausted")
            db.execute("INSERT INTO jobs(id,workflow_id,status,payload) VALUES(?,?,?,?)", (job_id, workflow_id, job.status, job.model_dump_json()))
        try:
            with Path(job.log_path).open("xb", buffering=0) as log:
                process = subprocess.Popen([sys.executable, "-m", "visionforge.core.jobs.worker", self.database_path, job_id],
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, close_fds=True)
            token = process_identity(process.pid)
            with self.jobs.store.transaction() as db:
                current = self.jobs.read(db, job_id)
                if current.status == "queued":
                    self.jobs.write(db, current.model_copy(update={"pid": process.pid, "process_start_token": token}))
        except Exception as exc:
            with self.jobs.store.transaction() as db:
                current = self.jobs.read(db, job_id)
                if current.status in ACTIVE:
                    self.jobs.write(db, current.model_copy(update={"status": "failed", "finished_at": now(), "error": f"Launch failed: {exc}"}))
            raise
        return self.jobs.get(job_id)

    def _reconcile(self, job):
        if job.status not in ACTIVE:
            return job
        if job.status == "orphaned":
            if job.pid is not None and process_group_has_live_members(job.pid):
                return job
            with self.jobs.store.transaction() as db:
                current = self.jobs.read(db, job.job_id)
                if current.status == "orphaned" and (current.pid is None or not process_group_has_live_members(current.pid)):
                    current = current.model_copy(update={"status": "interrupted", "finished_at": now(),
                        "error": "Orphaned process group has stopped; inspect workflow state before recovery."})
                    self.jobs.write(db, current)
                return current
        if job.pid is None:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(job.created_at)).total_seconds()
            dead = age > 30
        elif job.process_start_token is None and job.status == "queued":
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(job.created_at)).total_seconds()
            dead = age > 30
        else:
            # Missing start tokens cannot be used to signal any process.
            dead = job.process_start_token is None or process_identity(job.pid) != job.process_start_token
        if dead:
            with self.jobs.store.transaction() as db:
                current = self.jobs.read(db, job.job_id)
                if current.status in ACTIVE and current.pid == job.pid and current.process_start_token == job.process_start_token:
                    orphaned = current.pid is not None and process_group_has_live_members(current.pid)
                    current = current.model_copy(update={"status": "orphaned" if orphaned else "interrupted",
                        "finished_at": None if orphaned else now(),
                        "error": "Worker identity was lost; a process group may remain. Inspect processes and workflow state." if orphaned
                        else "Worker exited without confirming completion or cancellation; inspect workflow state and logs."})
                    self.jobs.write(db, current)
                return current
        return job

    def get_job_status(self, job_id):
        job = self._reconcile(self.jobs.get(job_id))
        if job.operation in ("prepare_dataset", "inspect_dataset") or (job.operation == "prepare_and_run" and job.workflow_id.startswith("preparation_")):
            return {"job": job.model_dump(mode="json", exclude={"result", "inputs"}),
                    "progress": {"stage": job.status, "detail": "Dataset inspection" if job.operation == "inspect_dataset" else "Dataset preparation", "fraction": None}}
        from visionforge.workflows import DEFTWorkflow
        from visionforge.core.experiments import ExperimentManager
        workflow = DEFTWorkflow(ExperimentManager(self.database_path))
        state = workflow.get(job.workflow_id)
        progress = {"stage": state.stage, "round": state.round, "experiment_id": state.experiment_id,
                    "model_name": state.config.model_name, "device": state.config.training.get("device", "auto"),
                    "completed_epochs": None,
                    "total_epochs": None, "train_loss": None, "map50": None, "best_map50": None,
                    "gpu_memory_mb": None}
        training_run_id = None
        if state.in_progress and state.active_run_id and state.stage == "data_prepared":
            training_run_id = state.active_run_id
        elif not state.in_progress:
            training_runs = [run for run in workflow.manager.store.list_runs(state.experiment_id) if run.kind == "training"]
            if training_runs:
                training_run_id = training_runs[-1].run_id
        if training_run_id:
            progress["total_epochs"] = state.config.baseline_epochs if state.round == 0 else state.plan.epochs
            run_dir = (workflow.manager.artifact_root / state.session_id / state.experiment_id / training_run_id)
            csv_path = run_dir / "training" / "backend" / "results.csv"
            if csv_path.is_file():
                try:
                    with csv_path.open(newline="", encoding="utf-8-sig") as file:
                        rows = list(csv.DictReader(file))
                    if rows:
                        map_values = []
                        for raw in rows:
                            values = {k.strip(): v for k, v in raw.items() if k is not None}
                            try:
                                candidate = float(values.get("metrics/mAP50(B)", ""))
                                if 0 <= candidate <= 1:
                                    map_values.append(candidate)
                            except (ValueError, TypeError):
                                pass
                        if map_values:
                            progress["best_map50"] = max(map_values)
                        row = {k.strip(): v for k, v in rows[-1].items() if k is not None}
                        epoch = float(row["epoch"])
                        if epoch.is_integer() and 0 <= epoch <= progress["total_epochs"]:
                            progress["completed_epochs"] = int(epoch)
                        parts = [float(row[k]) for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if k in row and row[k]]
                        if len(parts) == 3 and all(math.isfinite(x) for x in parts):
                            progress["train_loss"] = sum(parts)
                        metric = float(row["metrics/mAP50(B)"]) if row.get("metrics/mAP50(B)") else None
                        if metric is not None and 0 <= metric <= 1:
                            progress["map50"] = metric
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        if job.status in ("running", "cancelling") and job.pid and process_identity(job.pid) == job.process_start_token:
            try:
                result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=True)
                values = [int(fields[1].strip()) for line in result.stdout.splitlines()
                          if len(fields := line.split(",")) == 2 and fields[0].strip().isdigit()
                          and int(fields[0]) == job.pid and fields[1].strip().isdigit()]
                if values:
                    progress["gpu_memory_mb"] = sum(values)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        if job.started_at:
            end = datetime.fromisoformat(job.finished_at) if job.finished_at else datetime.now(timezone.utc)
            progress["elapsed_seconds"] = max(0.0, (end - datetime.fromisoformat(job.started_at)).total_seconds())
        else:
            progress["elapsed_seconds"] = None
        return {"job": job.model_dump(mode="json", exclude={"result"}), "progress": progress}

    def get_job_logs(self, job_id, max_bytes=8192):
        if not 1 <= max_bytes <= 65536:
            raise ValueError("max_bytes must be between 1 and 65536")
        job = self.jobs.get(job_id)
        path = Path(job.log_path)
        if not path.exists():
            return {"job_id": job_id, "text": "", "truncated": False}
        with path.open("rb") as file:
            file.seek(0, os.SEEK_END); size = file.tell()
            file.seek(max(0, size - max_bytes))
            text = file.read(max_bytes).decode("utf-8", errors="replace")
        return {"job_id": job_id, "text": text, "truncated": size > max_bytes}

    def get_job_result(self, job_id):
        job = self._reconcile(self.jobs.get(job_id))
        if job.status != "completed":
            raise ValueError(f"Job has no completed result: {job.status}")
        return job.result

    def list_jobs(self, workflow_id=None, limit=50):
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        return [self._reconcile(job).model_dump(mode="json", exclude={"result"}) for job in self.jobs.list(workflow_id)[:limit]]

    def cancel_job(self, job_id, force=False):
        with self.jobs.store.transaction() as db:
            job = self.jobs.read(db, job_id)
            if job.status not in ("queued", "running") and not (force and job.status == "cancelling"):
                raise ValueError(f"Cannot cancel job in state {job.status}")
            if job.status == "queued" and job.pid is None:
                cancelled = job.model_copy(update={"status": "cancelled", "finished_at": now()})
                self.jobs.write(db, cancelled)
                return cancelled
            if job.pid is None or job.process_start_token is None or process_identity(job.pid) != job.process_start_token:
                orphaned = job.pid is not None and process_group_has_live_members(job.pid)
                interrupted = job.model_copy(update={"status": "orphaned" if orphaned else "interrupted",
                    "finished_at": None if orphaned else now(), "error": "Worker identity cannot be verified; no signal was sent"})
                self.jobs.write(db, interrupted)
                return interrupted
            cancelling = job.model_copy(update={"status": "cancelling"})
            self.jobs.write(db, cancelling)
        try:
            if process_identity(job.pid) == job.process_start_token and os.getpgid(job.pid) == job.pid:
                os.killpg(job.pid, signal.SIGKILL if force else signal.SIGTERM)
                if not force:
                    # Some backend code catches the signal exception. An
                    # independent watchdog escalates only if the same job
                    # remains cancelling and the same process still exists.
                    subprocess.Popen([sys.executable, "-m", "visionforge.core.jobs.cancel_watchdog",
                                      self.database_path, job.job_id],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
            else:
                return self._reconcile(self.jobs.get(job_id))
        except ProcessLookupError:
            return self._reconcile(self.jobs.get(job_id))
        return cancelling
