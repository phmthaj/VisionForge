"""Transactional outbox and lease-based event consumption."""
import json
import uuid
from datetime import datetime, timedelta, timezone


def ensure_schema(db):
    db.execute('''CREATE TABLE IF NOT EXISTS orchestration_events (
        id TEXT PRIMARY KEY, event_type TEXT NOT NULL, workflow_id TEXT,
        revision INTEGER, job_id TEXT, payload TEXT NOT NULL, created_at TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', lease_owner TEXT, lease_until TEXT,
        attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
        UNIQUE(workflow_id, revision, event_type))''')


def emit(db, event_type, *, workflow_id=None, revision=None, job_id=None, payload=None):
    ensure_schema(db)
    event_id = uuid.uuid4().hex
    db.execute('''INSERT OR IGNORE INTO orchestration_events
      (id,event_type,workflow_id,revision,job_id,payload,created_at)
      VALUES (?,?,?,?,?,?,?)''', (event_id, event_type, workflow_id, revision, job_id,
                                  json.dumps(payload or {}, allow_nan=False), datetime.now(timezone.utc).isoformat()))
    return event_id


class EventStore:
    def __init__(self, store):
        self.store = store
        with store.transaction() as db:
            ensure_schema(db)

    def claim(self, owner, lease_seconds=600, workflow_id=None):
        now = datetime.now(timezone.utc)
        with self.store.transaction() as db:
            # Expired claims require reconciliation: a side effect may already have started.
            db.execute("UPDATE orchestration_events SET status='needs_reconciliation', error='Lease expired; inspect side effects before retry' WHERE status='claimed' AND lease_until < ?", (now.isoformat(),))
            if db.execute("SELECT 1 FROM orchestration_events WHERE workflow_id=? AND status IN ('needs_reconciliation','failed') LIMIT 1", (workflow_id,)).fetchone():
                return None
            row = db.execute("SELECT id FROM orchestration_events WHERE status='pending' AND workflow_id=? ORDER BY created_at,id LIMIT 1", (workflow_id,)).fetchone()
            if not row:
                return None
            event_id = row[0]
            db.execute("UPDATE orchestration_events SET status='claimed',lease_owner=?,lease_until=?,attempts=attempts+1 WHERE id=? AND status='pending'", (owner, (now + timedelta(seconds=lease_seconds)).isoformat(), event_id))
            db.row_factory = __import__('sqlite3').Row
            return dict(db.execute('SELECT * FROM orchestration_events WHERE id=?', (event_id,)).fetchone())

    def release(self, event_id, owner):
        with self.store.transaction() as db:
            changed = db.execute("UPDATE orchestration_events SET status='pending',lease_owner=NULL,lease_until=NULL WHERE id=? AND status='claimed' AND lease_owner=?", (event_id, owner))
            if changed.rowcount != 1:
                raise RuntimeError('Event lease is no longer owned by this runner')

    def finish(self, event_id, owner, *, error=None):
        with self.store.transaction() as db:
            changed = db.execute("UPDATE orchestration_events SET status=?, error=?, lease_owner=NULL, lease_until=NULL WHERE id=? AND status='claimed' AND lease_owner=?", ('failed' if error else 'done', error, event_id, owner))
            if changed.rowcount != 1:
                raise RuntimeError('Event lease is no longer owned by this runner')

    def list(self, workflow_id=None, limit=100):
        if not 1 <= limit <= 500:
            raise ValueError('limit must be between 1 and 500')
        with self.store.transaction() as db:
            db.row_factory = __import__('sqlite3').Row
            if workflow_id:
                rows = db.execute('SELECT * FROM orchestration_events WHERE workflow_id=? ORDER BY created_at DESC LIMIT ?', (workflow_id, limit))
            else:
                rows = db.execute('SELECT * FROM orchestration_events ORDER BY created_at DESC LIMIT ?', (limit,))
            return [dict(row) for row in rows]
