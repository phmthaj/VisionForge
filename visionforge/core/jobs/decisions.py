"""Shared persistent planner budget for both autonomous execution paths."""
import sqlite3


def plan_and_submit(workflow, state, planner):
    store = workflow.manager.store
    with store.transaction() as db:
        db.execute('CREATE TABLE IF NOT EXISTS orchestration_decisions (workflow_id TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL, PRIMARY KEY(workflow_id,revision))')
        count = db.execute('SELECT count(*) FROM orchestration_decisions WHERE workflow_id=?', (state.workflow_id,)).fetchone()[0]
        if count >= state.config.max_agent_calls:
            raise RuntimeError('Agent call budget exhausted')
        try:
            db.execute("INSERT INTO orchestration_decisions VALUES(?,?,'reserved')", (state.workflow_id, state.revision))
        except sqlite3.IntegrityError as exc:
            raise RuntimeError('Planning already attempted; inspect the previous decision before retrying') from exc
    try:
        plan = planner.plan(workflow, state)
        updated = workflow.submit_plan(state.workflow_id, plan, expected_revision=state.revision)
    except Exception:
        with store.transaction() as db:
            db.execute("UPDATE orchestration_decisions SET status='failed' WHERE workflow_id=? AND revision=?", (state.workflow_id, state.revision))
        raise
    with store.transaction() as db:
        db.execute("UPDATE orchestration_decisions SET status='accepted' WHERE workflow_id=? AND revision=?", (state.workflow_id, state.revision))
    return updated
