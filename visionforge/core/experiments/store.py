"""Transactional SQLite persistence for task-independent experiment records."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .schemas import Artifact, EvaluationContext, Experiment, Run, Session


class ExperimentStore:
    def __init__(self, path):
        self.path = str(Path(path).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS schema_meta (version INTEGER NOT NULL)")
            row = db.execute("SELECT version FROM schema_meta").fetchone()
            if row is None:
                db.execute("INSERT INTO schema_meta VALUES (1)")
            elif row[0] != 1:
                raise ValueError(f"Unsupported experiment store version: {row[0]}")
            db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), parent_id TEXT REFERENCES experiments(id), baseline INTEGER NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_baseline_per_session ON experiments(session_id) WHERE baseline = 1")
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id), payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id), run_id TEXT REFERENCES runs(id), payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS run_metrics (run_id TEXT PRIMARY KEY REFERENCES runs(id), metrics TEXT NOT NULL, context TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, entity_type TEXT NOT NULL, entity_id TEXT NOT NULL, event TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), details TEXT NOT NULL)")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _event(db, entity_type, entity_id, event, details=None):
        db.execute("INSERT INTO events(entity_type,entity_id,event,details) VALUES(?,?,?,?)",
                   (entity_type, entity_id, event, json.dumps(details or {}, allow_nan=False)))

    @staticmethod
    def _get(db, table, key, schema):
        row = db.execute(f"SELECT payload FROM {table} WHERE id=?", (key,)).fetchone()
        if row is None:
            raise KeyError(f"{table} record not found: {key}")
        return schema.model_validate_json(row[0])

    def get_session(self, session_id):
        with self.transaction() as db:
            return self._get(db, "sessions", session_id, Session)

    def get_experiment(self, experiment_id):
        with self.transaction() as db:
            return self._get(db, "experiments", experiment_id, Experiment)

    def get_run(self, run_id):
        with self.transaction() as db:
            return self._get(db, "runs", run_id, Run)

    def list_experiments(self, session_id):
        with self.transaction() as db:
            self._get(db, "sessions", session_id, Session)
            return tuple(Experiment.model_validate_json(row[0]) for row in db.execute(
                "SELECT payload FROM experiments WHERE session_id=? ORDER BY rowid", (session_id,)))

    def list_runs(self, experiment_id):
        with self.transaction() as db:
            self._get(db, "experiments", experiment_id, Experiment)
            return tuple(Run.model_validate_json(row[0]) for row in db.execute(
                "SELECT payload FROM runs WHERE experiment_id=? ORDER BY rowid", (experiment_id,)))

    def list_artifacts(self, experiment_id):
        with self.transaction() as db:
            self._get(db, "experiments", experiment_id, Experiment)
            return tuple(Artifact.model_validate_json(row[0]) for row in db.execute(
                "SELECT payload FROM artifacts WHERE experiment_id=? ORDER BY rowid", (experiment_id,)))

    def get_metrics(self, run_id):
        with self.transaction() as db:
            self._get(db, "runs", run_id, Run)
            row = db.execute("SELECT metrics,context FROM run_metrics WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Metrics not recorded for run: {run_id}")
            return json.loads(row[0]), EvaluationContext.model_validate_json(row[1]) if row[1] is not None else None

    def history(self, entity_type, entity_id):
        with self.transaction() as db:
            return tuple({"event": row["event"], "created_at": row["created_at"], "details": json.loads(row["details"])}
                         for row in db.execute("SELECT event,created_at,details FROM events WHERE entity_type=? AND entity_id=? ORDER BY id", (entity_type, entity_id)))
