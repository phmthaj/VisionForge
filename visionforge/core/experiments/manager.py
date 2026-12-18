"""Transactional lifecycle and query API; this module does not execute models."""

import hashlib
import json
import math
import uuid
from pathlib import Path

from .comparator import compare_evaluations
from .kpi import check_kpi
from .lineage import get_lineage
from .schemas import Artifact, Budget, EvaluationContext, Experiment, Run, Session
from .store import ExperimentStore
from .fingerprint import fingerprint_file


def _id(prefix):
    return f"{prefix}_{uuid.uuid4().hex}"


def _json(model):
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False, allow_nan=False)


class ExperimentManager:
    def __init__(self, database_path="artifacts/visionforge.db", artifact_root=None):
        self.store = ExperimentStore(database_path)
        self.artifact_root = Path(artifact_root).expanduser().resolve() if artifact_root is not None else Path(self.store.path).parent / "sessions"

    def create_session(self, name, task, objectives=(), budget=None, session_id=None):
        session = Session(session_id=session_id or _id("session"), name=name, task=task,
                          objectives=tuple(objectives), budget=budget or Budget())
        with self.store.transaction() as db:
            db.execute("INSERT INTO sessions(id,payload) VALUES(?,?)", (session.session_id, _json(session)))
            self.store._event(db, "session", session.session_id, "created")
        return session

    def create_experiment(self, session_id, name, dataset_id, model_family, model_name, *,
                          parent_experiment_id=None, round=0, is_baseline=False, config=None, experiment_id=None):
        with self.store.transaction() as db:
            session = self.store._get(db, "sessions", session_id, Session)
            if session.status != "active":
                raise ValueError("Cannot add experiments to an inactive session")
            if is_baseline and (parent_experiment_id is not None or round != 0):
                raise ValueError("Baseline must have round 0 and no parent")
            if parent_experiment_id is not None:
                parent = self.store._get(db, "experiments", parent_experiment_id, Experiment)
                if parent.session_id != session_id or round <= parent.round:
                    raise ValueError("Parent must belong to the session and have a lower round")
            exp = Experiment(experiment_id=experiment_id or _id("exp"), session_id=session_id, name=name,
                             task=session.task, dataset_id=dataset_id, model_family=model_family, model_name=model_name,
                             parent_experiment_id=parent_experiment_id, round=round, is_baseline=is_baseline,
                             config=config or {})
            db.execute("INSERT INTO experiments(id,session_id,parent_id,baseline,payload) VALUES(?,?,?,?,?)",
                       (exp.experiment_id, session_id, parent_experiment_id, int(is_baseline), _json(exp)))
            self.store._event(db, "experiment", exp.experiment_id, "created", {"parent_experiment_id": parent_experiment_id})
        return exp

    def create_run(self, experiment_id, kind, *, config=None, run_id=None):
        with self.store.transaction() as db:
            exp = self.store._get(db, "experiments", experiment_id, Experiment)
            session = self.store._get(db, "sessions", exp.session_id, Session)
            if exp.status != "running" or session.status != "active":
                raise ValueError("Runs require a running experiment and active session")
            run = Run(run_id=run_id or _id("run"), experiment_id=experiment_id, kind=kind, config=config or {})
            db.execute("INSERT INTO runs(id,experiment_id,payload) VALUES(?,?,?)", (run.run_id, experiment_id, _json(run)))
            self.store._event(db, "run", run.run_id, "created", {"experiment_id": experiment_id})
        return run

    def set_status(self, entity_type, entity_id, status):
        definitions = {"session": ("sessions", Session), "experiment": ("experiments", Experiment), "run": ("runs", Run)}
        if entity_type not in definitions:
            raise ValueError("Unsupported entity type")
        table, schema = definitions[entity_type]
        with self.store.transaction() as db:
            record = self.store._get(db, table, entity_id, schema)
            allowed = ({"active": {"completed", "cancelled"}} if entity_type == "session" else
                       {"pending": {"running", "cancelled"}, "running": {"completed", "failed", "cancelled"}})
            if status not in allowed.get(record.status, set()):
                raise ValueError(f"Invalid {entity_type} status transition: {record.status} -> {status}")
            if entity_type == "run":
                parent = self.store._get(db, "experiments", record.experiment_id, Experiment)
                session = self.store._get(db, "sessions", parent.session_id, Session)
                if parent.status != "running" or session.status != "active":
                    raise ValueError("Run transition requires a running experiment and active session")
                if status == "completed" and record.kind == "evaluation" and not db.execute("SELECT 1 FROM run_metrics WHERE run_id=?", (entity_id,)).fetchone():
                    raise ValueError("An evaluation run requires recorded metrics before completion")
            if entity_type == "experiment":
                session = self.store._get(db, "sessions", record.session_id, Session)
                if session.status != "active":
                    raise ValueError("Experiment transition requires an active session")
                children = [Run.model_validate_json(row[0]) for row in db.execute("SELECT payload FROM runs WHERE experiment_id=?", (entity_id,))]
                if status in ("completed", "failed", "cancelled") and any(r.status in ("pending", "running") for r in children):
                    raise ValueError("Finish or cancel active runs first")
            if entity_type == "session":
                children = [Experiment.model_validate_json(row[0]) for row in db.execute("SELECT payload FROM experiments WHERE session_id=?", (entity_id,))]
                if any(e.status in ("pending", "running") for e in children):
                    raise ValueError("Finish or cancel active experiments first")
            updated = schema.model_validate({**record.model_dump(), "status": status})
            db.execute(f"UPDATE {table} SET payload=? WHERE id=?", (_json(updated), entity_id))
            self.store._event(db, entity_type, entity_id, "status_changed", {"from": record.status, "to": status})
        return updated

    def register_artifact(self, experiment_id, kind, path, *, run_id=None, metadata=None, artifact_id=None):
        path = Path(path).expanduser().resolve(strict=True)
        if not (path.is_file() or path.is_dir()):
            raise ValueError("Artifact must be a file or directory")
        digest = None
        if path.is_file():
            hasher = hashlib.sha256()
            with path.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
        artifact = Artifact(artifact_id=artifact_id or _id("artifact"), experiment_id=experiment_id,
                            run_id=run_id, kind=kind, path=str(path), sha256=digest, metadata=metadata or {})
        with self.store.transaction() as db:
            self.store._get(db, "experiments", experiment_id, Experiment)
            if run_id is not None and self.store._get(db, "runs", run_id, Run).experiment_id != experiment_id:
                raise ValueError("Artifact run belongs to a different experiment")
            db.execute("INSERT INTO artifacts(id,experiment_id,run_id,payload) VALUES(?,?,?,?)",
                       (artifact.artifact_id, experiment_id, run_id, _json(artifact)))
            self.store._event(db, "experiment", experiment_id, "artifact_registered", {"artifact_id": artifact.artifact_id, "kind": kind})
        return artifact

    def record_metrics(self, run_id, metrics, context=None):
        context = EvaluationContext.model_validate(context) if context is not None else None
        clean = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Metric names must be nonempty strings")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"Metric {key} must be finite or None")
            clean[key] = float(value) if value is not None else None
        with self.store.transaction() as db:
            run = self.store._get(db, "runs", run_id, Run)
            if run.status != "running":
                raise ValueError("Metrics require a running run")
            if context is not None and run.kind != "evaluation":
                raise ValueError("Evaluation context requires an evaluation run")
            exp = self.store._get(db, "experiments", run.experiment_id, Experiment)
            if exp.status != "running":
                raise ValueError("Metrics require a running experiment")
            db.execute("INSERT INTO run_metrics(run_id,metrics,context) VALUES(?,?,?)",
                       (run_id, json.dumps(clean, allow_nan=False), _json(context) if context is not None else None))
            self.store._event(db, "run", run_id, "metrics_recorded", {"metrics": sorted(clean)})

    def compare_experiments(self, left_run_id, right_run_id):
        left, right = self.store.get_run(left_run_id), self.store.get_run(right_run_id)
        left_exp, right_exp = self.store.get_experiment(left.experiment_id), self.store.get_experiment(right.experiment_id)
        if left.kind != "evaluation" or right.kind != "evaluation" or left.status != "completed" or right.status != "completed":
            raise ValueError("Comparison requires completed evaluation runs")
        if left_exp.session_id != right_exp.session_id:
            raise ValueError("Comparison requires experiments in the same session")
        lm, lc = self.store.get_metrics(left_run_id)
        rm, rc = self.store.get_metrics(right_run_id)
        return compare_evaluations(left_run_id, right_run_id, lm, rm, lc, rc)

    def check_kpi(self, session_id, run_id):
        session, run = self.store.get_session(session_id), self.store.get_run(run_id)
        if self.store.get_experiment(run.experiment_id).session_id != session_id or run.kind != "evaluation" or run.status != "completed":
            raise ValueError("KPI check requires a completed evaluation in the session")
        metrics, _ = self.store.get_metrics(run_id)
        return check_kpi(session.objectives, metrics)

    def get_best_experiment(self, session_id, baseline_run_id, metric, direction="max", *, include_unfinished=False):
        if direction not in ("min", "max"):
            raise ValueError("direction must be min or max")
        baseline = self.store.get_run(baseline_run_id)
        baseline_exp = self.store.get_experiment(baseline.experiment_id)
        if baseline_exp.session_id != session_id:
            raise ValueError("Baseline run must belong to the session")
        if not baseline_exp.is_baseline or (not include_unfinished and baseline_exp.status != "completed"):
            raise ValueError("Baseline run must belong to the completed baseline experiment")
        candidates = []
        for exp in self.store.list_experiments(session_id):
            if not include_unfinished and exp.status != "completed":
                continue
            for run in self.store.list_runs(exp.experiment_id):
                if run.kind != "evaluation" or run.status != "completed":
                    continue
                comparison = self.compare_experiments(baseline_run_id, run.run_id)
                value = comparison.metrics.get(metric, {}).get("right")
                if comparison.comparable and value is not None:
                    candidates.append((value, exp.experiment_id, run.run_id))
        if not candidates:
            return None
        value, experiment_id, run_id = sorted(candidates, key=lambda x: ((-x[0] if direction == "max" else x[0]), x[1], x[2]))[0]
        return {"experiment_id": experiment_id, "run_id": run_id, "metric": metric, "value": value}

    def get_experiment_lineage(self, experiment_id):
        return get_lineage(self.store, experiment_id)

    def get_experiment(self, experiment_id):
        return self.store.get_experiment(experiment_id)

    def list_experiments(self, session_id):
        return self.store.list_experiments(session_id)

    def prepare_run_directory(self, run_id):
        run = self.store.get_run(run_id)
        experiment = self.store.get_experiment(run.experiment_id)
        path = self.artifact_root / experiment.session_id / experiment.experiment_id / run.run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_experiment_summary(self, experiment_id):
        experiment = self.store.get_experiment(experiment_id)
        runs = []
        for run in self.store.list_runs(experiment_id):
            try:
                metrics, context = self.store.get_metrics(run.run_id)
            except KeyError:
                metrics, context = None, None
            runs.append({"run": run.model_dump(mode="json"), "metrics": metrics,
                         "evaluation_context": context.model_dump(mode="json") if context else None})
        return {"experiment": experiment.model_dump(mode="json"), "runs": runs,
                "artifacts": [a.model_dump(mode="json") for a in self.store.list_artifacts(experiment_id)]}

    def verify_artifact(self, experiment_id, artifact_id):
        artifacts = {artifact.artifact_id: artifact for artifact in self.store.list_artifacts(experiment_id)}
        if artifact_id not in artifacts:
            raise KeyError(f"Artifact not found: {artifact_id}")
        artifact = artifacts[artifact_id]
        path = Path(artifact.path)
        if not path.exists():
            return {"status": "missing", "path": artifact.path}
        if artifact.sha256 is None:
            return {"status": "unverified", "path": artifact.path}
        if not path.is_file():
            return {"status": "changed", "path": artifact.path}
        return {"status": "verified" if fingerprint_file(path) == artifact.sha256 else "changed", "path": artifact.path}
