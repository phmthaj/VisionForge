"""Opt-in, single-workflow event runner. Start explicitly; never auto-retry failures."""
import argparse
import fcntl
import os
import time
import uuid
from pathlib import Path

from visionforge.core.experiments import ExperimentManager
from visionforge.core.jobs import JobManager
from visionforge.core.jobs.manager import JobCapacityError
from visionforge.core.jobs.planner import CodexPlanner
from visionforge.core.orchestration.events import EventStore, emit
from visionforge.workflows import DEFTWorkflow


class EventRunner:
    def __init__(self, database, workflow_id, planner=None):
        self.manager = ExperimentManager(database)
        self.workflow = DEFTWorkflow(self.manager)
        self.jobs = JobManager(database)
        self.events = EventStore(self.manager.store)
        self.workflow_id = workflow_id
        self.planner = planner or CodexPlanner()
        self.owner = uuid.uuid4().hex
        with self.manager.store.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS orchestration_decisions (workflow_id TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL, PRIMARY KEY(workflow_id,revision))")
            db.execute("CREATE TABLE IF NOT EXISTS orchestration_reports (workflow_id TEXT PRIMARY KEY, status TEXT NOT NULL, path TEXT)")

    def activate(self):
        state = self.workflow.get(self.workflow_id)
        if state.in_progress or self.jobs.active_for_workflow(self.workflow_id):
            raise ValueError('Stop or wait for the active worker before activating the event runner')
        with self.manager.store.transaction() as db:
            emit(db, 'RunnerActivated', workflow_id=state.workflow_id,
                 payload={'stage': state.stage, 'revision': state.revision})

    def _blocked_by_job(self, latest):
        if not latest or latest[0]['status'] not in ('failed', 'cancelled', 'interrupted', 'orphaned'):
            return False
        if latest[0]['status'] == 'orphaned':
            return True
        # Only a recorded explicit retry after the prior worker stopped authorizes continuation.
        from datetime import datetime
        finished = latest[0].get('finished_at')
        if not finished:
            return True
        retries = [e for e in self.workflow.store.history(self.workflow_id) if e['event'] == 'retry_requested']
        return not retries or datetime.fromisoformat(retries[-1]['created_at'].replace('Z', '+00:00')) <= datetime.fromisoformat(finished.replace('Z', '+00:00'))

    def process_one(self):
        event = self.events.claim(self.owner, workflow_id=self.workflow_id)
        if not event:
            return False
        try:
            state = self.workflow.get(self.workflow_id)
            # Old state events are informational; job events wake the current state.
            if event['revision'] is not None and event['revision'] != state.revision:
                self.events.finish(event['id'], self.owner)
                return True
            if event['event_type'] in ('JobFailed', 'JobCancelled', 'JobInterrupted'):
                self.events.finish(event['id'], self.owner)
                return True
            latest = self.jobs.list_jobs(self.workflow_id, limit=1)
            if self._blocked_by_job(latest):
                self.events.finish(event['id'], self.owner)
                return True
            active = self.jobs.active_for_workflow(self.workflow_id)
            if not active and not state.in_progress and state.stage in ('completed', 'budget_exhausted'):
                with self.manager.store.transaction() as db:
                    existing = db.execute('SELECT status FROM orchestration_reports WHERE workflow_id=?', (self.workflow_id,)).fetchone()
                    if existing and existing[0] != 'completed':
                        raise RuntimeError('Report generation requires reconciliation')
                    if not existing:
                        db.execute("INSERT INTO orchestration_reports(workflow_id,status) VALUES(?,'reserved')", (self.workflow_id,))
                if not existing:
                    from visionforge.application.reporting import export_workflow_report
                    result = export_workflow_report(self.workflow, self.workflow_id)
                    with self.manager.store.transaction() as db:
                        db.execute("UPDATE orchestration_reports SET status='completed',path=? WHERE workflow_id=?", (result['path'], self.workflow_id))
            if active or state.in_progress or state.stage in ('completed', 'budget_exhausted', 'awaiting_review', 'failed', 'paused'):
                self.events.finish(event['id'], self.owner)
                return True
            if state.stage == 'planning':
                from visionforge.core.jobs.decisions import plan_and_submit
                state = plan_and_submit(self.workflow, state, self.planner)
            self.jobs.submit_job(self.workflow_id, 'run_until_blocked')
            self.events.finish(event['id'], self.owner)
        except JobCapacityError:
            self.events.release(event["id"], self.owner)
            return False
        except Exception as exc:
            self.events.finish(event['id'], self.owner, error=f'{type(exc).__name__}: {exc}')
            raise
        return True

    def run(self, poll_interval=1):
        lock_dir = Path(self.manager.store.path).parent / 'orchestration_locks'
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / (self.workflow_id + '.lock')
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                if not self.process_one():
                    blocked = [e for e in self.events.list(self.workflow_id, 500) if e['status'] in ('failed', 'needs_reconciliation')]
                    if blocked:
                        raise RuntimeError('Event delivery requires manual reconciliation')
                    latest = self.jobs.list_jobs(self.workflow_id, limit=1)
                    if self._blocked_by_job(latest):
                        return self.workflow.get(self.workflow_id)
                    state = self.workflow.get(self.workflow_id)
                    if state.stage in ('completed', 'budget_exhausted', 'awaiting_review', 'failed', 'paused') and not state.in_progress:
                        return state
                    time.sleep(poll_interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', default=os.environ.get('VISIONFORGE_DB', 'artifacts/visionforge.db'))
    parser.add_argument('--workflow', required=True)
    parser.add_argument('--activate', action='store_true', help='Create a new runner activation event')
    args = parser.parse_args()
    runner = EventRunner(args.database, args.workflow)
    if args.activate:
        runner.activate()
    runner.run()


if __name__ == '__main__':
    main()
