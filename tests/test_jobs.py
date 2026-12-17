import os
import signal
import runpy
import subprocess
import sys
import time
from pathlib import Path

import pytest

from visionforge.core.experiments import ExperimentManager, Objective
from visionforge.core.jobs import JobManager
from visionforge.core.jobs.manager import process_identity
from visionforge.workflows import DEFTWorkflow, WorkflowConfig


def make_workflow(tmp_path):
    fixture = runpy.run_path(str(Path(__file__).with_name("test_data_mining.py")))
    dataset, _, _ = fixture["create_fixture"](tmp_path)
    path = tmp_path / "data.json"; path.write_text(dataset.model_dump_json())
    db = tmp_path / "db.sqlite"
    workflow = DEFTWorkflow(ExperimentManager(db))
    state = workflow.create(WorkflowConfig(dataset_path=str(path), max_rounds=0), name="test",
                            objectives=[Objective(metric="map50", operator=">=", target=.7)])
    return db, state


def wait_job(manager, job_id, states, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = manager.get_job_status(job_id)
        if state["job"]["status"] in states:
            return state
        time.sleep(.1)
    raise AssertionError(f"Job did not reach {states}: {manager.get_job_status(job_id)}")


def test_background_job_persists_and_records_result(tmp_path):
    db, state = make_workflow(tmp_path)
    manager = JobManager(db)
    job = manager.submit_job(state.workflow_id, "advance_workflow")
    assert job.status in ("queued", "running", "completed")
    manager = JobManager(db)
    finished = wait_job(manager, job.job_id, {"completed", "failed", "interrupted"})
    assert finished["job"]["status"] == "completed", manager.get_job_logs(job.job_id)["text"]
    assert manager.get_job_result(job.job_id)["state"]["stage"] == "data_prepared"
    assert manager.list_jobs(state.workflow_id)[0]["job_id"] == job.job_id
    assert manager.get_job_logs(job.job_id, max_bytes=128)["job_id"] == job.job_id


def test_capacity_and_verified_process_group_cancellation(tmp_path, monkeypatch):
    db, state = make_workflow(tmp_path)
    manager = JobManager(db)
    real_popen = subprocess.Popen
    processes = []

    def launch_sleeper(*args, **kwargs):
        process = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        processes.append(process)
        return process

    monkeypatch.setattr("visionforge.core.jobs.manager.subprocess.Popen", launch_sleeper)
    try:
        job = manager.submit_job(state.workflow_id, "advance_workflow")
        assert process_identity(job.pid) == job.process_start_token
        with pytest.raises(ValueError, match="capacity"):
            manager.submit_job(state.workflow_id, "advance_workflow")
        requested = manager.cancel_job(job.job_id)
        assert requested.status == "cancelling"
        processes[0].wait(timeout=5)
        status = wait_job(manager, job.job_id, {"interrupted"})
        assert status["job"]["status"] == "interrupted"
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, 9)
                process.wait()


def test_cancel_does_not_signal_a_reused_pid(tmp_path, monkeypatch):
    db, state = make_workflow(tmp_path)
    manager = JobManager(db)
    real_popen = subprocess.Popen
    process = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    monkeypatch.setattr("visionforge.core.jobs.manager.subprocess.Popen", lambda *a, **kw: process)
    try:
        job = manager.submit_job(state.workflow_id, "advance_workflow")
        with manager.jobs.store.transaction() as db_handle:
            current = manager.jobs.read(db_handle, job.job_id)
            manager.jobs.write(db_handle, current.model_copy(update={"process_start_token": "not-the-real-start-time"}))
        assert manager.cancel_job(job.job_id).status == "orphaned"
        assert process.poll() is None
    finally:
        os.killpg(process.pid, 9)
        process.wait()
    assert manager.get_job_status(job.job_id)["job"]["status"] == "interrupted"


def test_late_cancel_does_not_relabel_completed_work(tmp_path, monkeypatch):
    from visionforge.core.jobs.schemas import Job
    from visionforge.core.jobs.store import now
    from visionforge.core.jobs.worker import run
    db, state = make_workflow(tmp_path)
    manager = JobManager(db)
    job = Job(job_id="job_test", workflow_id=state.workflow_id, operation="run_until_blocked",
              status="queued", created_at=now(), log_path=str(tmp_path / "log"))
    with manager.jobs.store.transaction() as handle:
        handle.execute("INSERT INTO jobs(id,workflow_id,status,payload) VALUES(?,?,?,?)",
                       (job.job_id, job.workflow_id, job.status, job.model_dump_json()))

    def complete_after_cancel_request(workflow, workflow_id):
        with manager.jobs.store.transaction() as handle:
            current = manager.jobs.read(handle, job.job_id)
            manager.jobs.write(handle, current.model_copy(update={"status": "cancelling"}))
        return workflow.get(workflow_id)

    monkeypatch.setattr(DEFTWorkflow, "run_until_blocked", complete_after_cancel_request)
    original = signal.getsignal(signal.SIGTERM)
    try:
        run(str(db), job.job_id)
    finally:
        signal.signal(signal.SIGTERM, original)
    assert manager.jobs.get(job.job_id).status == "completed"


def test_stuck_sigterm_is_escalated_and_needs_recovery(tmp_path):
    from visionforge.core.jobs.schemas import Job
    from visionforge.core.jobs.store import now
    db, state = make_workflow(tmp_path)
    manager = JobManager(db)
    process = subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(60)"],
                               start_new_session=True, stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "ready"
        job = Job(job_id="job_stuck", workflow_id=state.workflow_id, operation="run_until_blocked", status="running",
                  created_at=now(), started_at=now(), pid=process.pid, process_start_token=process_identity(process.pid),
                  log_path=str(tmp_path / "log"))
        with manager.jobs.store.transaction() as handle:
            handle.execute("INSERT INTO jobs(id,workflow_id,status,payload) VALUES(?,?,?,?)",
                           (job.job_id, job.workflow_id, job.status, job.model_dump_json()))
        assert manager.cancel_job(job.job_id).status == "cancelling"
        process.wait(timeout=12)
        assert manager.get_job_status(job.job_id)["job"]["status"] == "interrupted"
    finally:
        if process.poll() is None:
            os.killpg(process.pid, 9)
            process.wait()


def test_progress_reports_only_recorded_epoch_metrics(tmp_path):
    from visionforge.core.jobs.schemas import Job
    from visionforge.core.jobs.store import now
    db, state = make_workflow(tmp_path)
    workflow = DEFTWorkflow(ExperimentManager(db))
    manager = JobManager(db)
    run = workflow.manager.create_run(state.experiment_id, "training")
    workflow.manager.set_status("run", run.run_id, "running")
    folder = workflow.manager.prepare_run_directory(run.run_id) / "training" / "backend"
    folder.mkdir(parents=True)
    (folder / "results.csv").write_text(
        "epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/mAP50(B)\n"
        "1,0.4,0.3,0.2,0.6\n"
    )
    workflow.store.update(state, "training", stage="data_prepared", in_progress=True, active_run_id=run.run_id)
    job = Job(job_id="job_progress", workflow_id=state.workflow_id, operation="run_until_blocked", status="running",
              created_at=now(), started_at=now(), pid=os.getpid(), process_start_token=process_identity(os.getpid()),
              log_path=str(tmp_path / "log"))
    with manager.jobs.store.transaction() as handle:
        handle.execute("INSERT INTO jobs(id,workflow_id,status,payload) VALUES(?,?,?,?)",
                       (job.job_id, job.workflow_id, job.status, job.model_dump_json()))
    progress = manager.get_job_status(job.job_id)["progress"]
    assert progress["completed_epochs"] == 1
    assert progress["train_loss"] == pytest.approx(.9)
    assert progress["map50"] == progress["best_map50"] == .6
