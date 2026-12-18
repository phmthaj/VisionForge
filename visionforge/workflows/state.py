"""SQLite-backed workflow state with compare-and-swap revisions."""

from .schemas import WorkflowState
from visionforge.core.orchestration.events import emit


class WorkflowStore:
    def __init__(self, experiment_store):
        self.store = experiment_store
        with self.store.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS workflows (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS workflow_events (id INTEGER PRIMARY KEY AUTOINCREMENT, workflow_id TEXT NOT NULL REFERENCES workflows(id), event TEXT NOT NULL, revision INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))")

    def create(self, state):
        with self.store.transaction() as db:
            db.execute("INSERT INTO workflows(id,revision,payload) VALUES(?,?,?)", (state.workflow_id, state.revision, state.model_dump_json()))
            db.execute("INSERT INTO workflow_events(workflow_id,event,revision) VALUES(?,?,?)", (state.workflow_id, "created", state.revision))
            emit(db, "WorkflowCreated", workflow_id=state.workflow_id, revision=state.revision, payload={"stage": state.stage})

    def get(self, workflow_id):
        with self.store.transaction() as db:
            row = db.execute("SELECT payload FROM workflows WHERE id=?", (workflow_id,)).fetchone()
            if row is None:
                raise KeyError(f"Workflow not found: {workflow_id}")
            return WorkflowState.model_validate_json(row[0])

    def update(self, state, event, **changes):
        updated = WorkflowState.model_validate({**state.model_dump(), **changes, "revision": state.revision + 1})
        with self.store.transaction() as db:
            cursor = db.execute("UPDATE workflows SET revision=?,payload=? WHERE id=? AND revision=?",
                                (updated.revision, updated.model_dump_json(), state.workflow_id, state.revision))
            if cursor.rowcount != 1:
                raise RuntimeError("Workflow state changed concurrently; reload before retry")
            db.execute("INSERT INTO workflow_events(workflow_id,event,revision) VALUES(?,?,?)", (state.workflow_id, event, updated.revision))
            event_types = {"planning": "PlanningRequired", "awaiting_review": "ReviewRequired",
                           "completed": "WorkflowCompleted", "budget_exhausted": "BudgetExhausted",
                           "failed": "WorkflowFailed", "paused": "WorkflowPaused"}
            event_type = event_types.get(updated.stage) if updated.stage != state.stage else None
            emit(db, event_type or "WorkflowUpdated", workflow_id=state.workflow_id,
                 revision=updated.revision, payload={"stage": updated.stage, "event": event})
        return updated

    def history(self, workflow_id):
        with self.store.transaction() as db:
            return tuple(dict(row) for row in db.execute("SELECT event,revision,created_at FROM workflow_events WHERE workflow_id=? ORDER BY id", (workflow_id,)))
