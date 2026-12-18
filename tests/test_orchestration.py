import runpy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from visionforge.core.orchestration.events import EventStore, emit
from visionforge.core.orchestration.runner import EventRunner


def setup(tmp_path, **kwargs):
    helpers = runpy.run_path(str(Path(__file__).with_name('test_deft_workflow.py')))
    return helpers['setup'](tmp_path, **kwargs)


def test_workflow_outbox_and_expired_lease_fail_closed(tmp_path):
    workflow, state, _ = setup(tmp_path)
    store = EventStore(workflow.manager.store)
    first = store.claim('first', workflow_id=state.workflow_id)
    assert first['event_type'] == 'WorkflowCreated'
    with workflow.manager.store.transaction() as db:
        db.execute('UPDATE orchestration_events SET lease_until=? WHERE id=?',
                   ((datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat(), first['id']))
    assert store.claim('second', workflow_id=state.workflow_id) is None
    assert store.list(state.workflow_id)[0]['status'] == 'needs_reconciliation'
    with pytest.raises(RuntimeError):
        store.finish(first['id'], 'first')


def test_runner_schedules_once_and_ignores_stale_events(tmp_path):
    workflow, state, _ = setup(tmp_path)
    runner = EventRunner(tmp_path / 'experiments.db', state.workflow_id)
    runner.workflow = workflow
    submitted = []
    runner.jobs = SimpleNamespace(list_jobs=lambda *a, **k: [], active_for_workflow=lambda wid: bool(submitted),
                                  submit_job=lambda wid, operation: submitted.append((wid, operation)))
    runner.activate()
    while runner.process_one():
        pass
    assert submitted == [(state.workflow_id, 'run_until_blocked')]


def test_cancelled_job_does_not_schedule_again(tmp_path):
    workflow, state, _ = setup(tmp_path)
    runner = EventRunner(tmp_path / 'experiments.db', state.workflow_id)
    runner.workflow = workflow
    submitted = []
    runner.jobs = SimpleNamespace(list_jobs=lambda *a, **k: [{'status': 'cancelled'}],
                                  active_for_workflow=lambda wid: None,
                                  submit_job=lambda *a: submitted.append(a))
    while runner.process_one():
        pass
    assert submitted == []


def test_planner_failure_does_not_retry_on_duplicate_event(tmp_path):
    workflow, state, _ = setup(tmp_path)
    state = workflow.store.update(state, 'test_planning', stage='planning')
    class FailingPlanner:
        calls = 0
        def plan(self, workflow, state):
            self.calls += 1
            raise RuntimeError('planner timeout')
    planner = FailingPlanner()
    runner = EventRunner(tmp_path / 'experiments.db', state.workflow_id, planner=planner)
    runner.workflow = workflow
    runner.jobs = SimpleNamespace(list_jobs=lambda *a, **k: [], active_for_workflow=lambda wid: None,
                                  submit_job=lambda *a: pytest.fail('unexpected job'))
    with pytest.raises(RuntimeError, match='planner timeout'):
        while runner.process_one():
            pass
    assert planner.calls == 1
    assert runner.process_one() is False
    assert planner.calls == 1


def test_terminal_event_creates_single_report(tmp_path):
    workflow, state, _ = setup(tmp_path, max_rounds=0)
    state = workflow.run_until_blocked(state.workflow_id)
    runner = EventRunner(tmp_path / 'experiments.db', state.workflow_id)
    runner.workflow = workflow
    runner.jobs = SimpleNamespace(list_jobs=lambda *a, **k: [], active_for_workflow=lambda wid: None)
    while runner.process_one():
        pass
    reports = [a for a in workflow.manager.store.list_artifacts(state.experiment_id) if a.kind == 'workflow_report']
    assert len(reports) == 1


def test_runner_resumes_after_explicit_retry_of_old_failed_job(tmp_path):
    workflow, state, _ = setup(tmp_path)
    state = workflow.store.update(state, 'test_failure', stage='failed', failed_stage='initialized')
    workflow.retry(state.workflow_id)
    runner = EventRunner(tmp_path / 'experiments.db', state.workflow_id)
    runner.workflow = workflow
    submitted = []
    old_job = {'status': 'failed', 'finished_at': '2000-01-01T00:00:00+00:00'}
    runner.jobs = SimpleNamespace(list_jobs=lambda *a, **kw: [old_job], active_for_workflow=lambda wid: bool(submitted),
                                  submit_job=lambda *a: submitted.append(a))
    while runner.process_one():
        pass
    assert len(submitted) == 1


def test_temporary_capacity_does_not_fail_event(tmp_path):
    from visionforge.core.jobs.manager import JobCapacityError
    workflow, state, _ = setup(tmp_path)
    runner = EventRunner(tmp_path / 'experiments.db', state.workflow_id)
    runner.workflow = workflow
    def busy(*args):
        raise JobCapacityError('busy')
    runner.jobs = SimpleNamespace(list_jobs=lambda *a, **kw: [], active_for_workflow=lambda wid: None, submit_job=busy)
    assert runner.process_one() is False
    assert all(e['status'] != 'failed' for e in runner.events.list(state.workflow_id))
