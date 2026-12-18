"""Small, durable FSM for controlled object-detection DEFT experiments."""

import json
import hashlib
import uuid
from pathlib import Path

from visionforge.core.experiments import Budget, ExperimentManager, Objective
from .executor import DetectionExecutor, load_canonical
from .policy import TERMINAL, validate_plan, validate_transition
from .schemas import RefinementPlan, WorkflowConfig, WorkflowResult, WorkflowState
from .state import WorkflowStore


class DEFTWorkflow:
    def __init__(self, manager: ExperimentManager, executor=None):
        self.manager = manager
        self.executor = executor or DetectionExecutor()
        self.store = WorkflowStore(manager.store)

    def create(self, config, *, name, objectives, session_id=None):
        config = WorkflowConfig.model_validate(config)
        from visionforge.tasks.object_detection.models.schemas import TrainingConfig, EvaluationConfig
        TrainingConfig.model_validate(config.training)
        EvaluationConfig.model_validate(config.evaluation)
        config = WorkflowConfig.model_validate({**config.model_dump(),
                    "dataset_path": str(Path(config.dataset_path).expanduser().resolve(strict=True)),
                    "pool_path": str(Path(config.pool_path).expanduser().resolve(strict=True)) if config.pool_path else None})
        objectives = tuple(Objective.model_validate(o) for o in objectives)
        if not objectives:
            raise ValueError("At least one KPI objective is required")
        dataset = load_canonical(config.dataset_path)
        if session_id is None:
            session = self.manager.create_session(name, "object_detection", objectives,
                Budget(max_rounds=config.max_rounds, max_epochs_per_round=config.max_epochs_per_round))
        else:
            session = self.manager.store.get_session(session_id)
            if session.task != "object_detection" or session.status != "active" or session.objectives != objectives:
                raise ValueError("Session task, status or KPI objectives are incompatible")
            if session.budget.max_rounds is not None and config.max_rounds > session.budget.max_rounds:
                raise ValueError("Workflow rounds exceed session budget")
            if session.budget.max_epochs_per_round is not None and config.max_epochs_per_round > session.budget.max_epochs_per_round:
                raise ValueError("Workflow epochs exceed session budget")
        experiment = self.manager.create_experiment(session.session_id, "Baseline", dataset.dataset_id,
                    config.model_family, config.model_name, is_baseline=True, config=config.model_dump(mode="json"))
        self.manager.set_status("experiment", experiment.experiment_id, "running")
        state = WorkflowState(workflow_id=f"wf_{uuid.uuid4().hex}", session_id=session.session_id,
                              experiment_id=experiment.experiment_id, config=config,
                              dataset_path=str(Path(config.dataset_path).expanduser().resolve()), dataset_id=dataset.dataset_id)
        self.store.create(state)
        return state

    def get(self, workflow_id):
        return self.store.get(workflow_id)

    def run_until_blocked(self, workflow_id):
        """Execute safe steps until a plan, review, recovery, or terminal state is needed."""
        blocked = TERMINAL | {"planning", "awaiting_review", "failed", "paused"}
        state = self.get(workflow_id)
        while state.stage not in blocked:
            state = self.advance(workflow_id)
        return state

    def submit_plan(self, workflow_id, plan, *, expected_revision=None):
        state = self.get(workflow_id)
        if expected_revision is not None and state.revision != expected_revision:
            raise RuntimeError("Workflow changed while planning; discard the stale plan")
        plan = RefinementPlan.model_validate(plan)
        validate_plan(state, plan)
        validate_transition(state.stage, "mining")
        return self.store.update(state, "plan_accepted", stage="mining", plan=plan)

    def _review_candidates(self, state, mining):
        if not state.auto_validation_path:
            return mining.selected
        raw = Path(state.auto_validation_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != state.auto_validation_sha256:
            raise ValueError("Automatic validation report changed")
        report = json.loads(raw)
        needed = {entry["image_id"] for entry in report["entries"] if entry["decision"] == "needs_review"}
        return tuple(candidate for candidate in mining.selected if candidate.image_id in needed)

    def submit_reviews(self, workflow_id, path):
        state = self.get(workflow_id)
        if state.stage != "awaiting_review" or state.in_progress:
            raise ValueError("Reviews are accepted only while awaiting review")
        from visionforge.tasks.object_detection.refinement import AnnotationReview
        from visionforge.tasks.object_detection.mining.schemas import MiningResult
        path = Path(path).expanduser().resolve(strict=True)
        raw = path.read_bytes()
        reviews = tuple(AnnotationReview.model_validate(item) for item in json.loads(raw))
        mining = MiningResult.model_validate_json(Path(state.mining_result_path).read_text(encoding="utf-8"))
        required = self._review_candidates(state, mining)
        if len(reviews) != len(required) or {r.image_id for r in reviews} != {c.image_id for c in required}:
            raise ValueError("Reviews must cover each selected candidate exactly once")
        if len({r.image_id for r in reviews}) != len(reviews):
            raise ValueError("Duplicate candidate reviews")
        validate_transition(state.stage, "refining")
        return self.store.update(state, "reviews_submitted", stage="refining", reviews_path=str(path), reviews_sha256=hashlib.sha256(raw).hexdigest())

    def create_review_template(self, workflow_id, path):
        """Create a reject-by-default template; no annotation is approved here."""
        from visionforge.tasks.object_detection.mining.schemas import MiningResult
        from visionforge.tasks.object_detection.mining.selector import fingerprint
        from .executor import load_pool
        state = self.get(workflow_id)
        if state.stage != "awaiting_review" or state.in_progress:
            raise ValueError("Review templates require awaiting_review state")
        pool = load_pool(state.config.pool_path)
        mining = MiningResult.model_validate_json(Path(state.mining_result_path).read_text(encoding="utf-8"))
        if mining.pool_dataset_id != pool.dataset_id or Path(mining.pool_root_dir).resolve() != Path(pool.root_dir).resolve():
            raise ValueError("Mining result does not match the candidate pool")
        samples = {s.image_id: s for s in pool.samples}
        templates = []
        for candidate in self._review_candidates(state, mining):
            sample = samples[candidate.image_id]
            if sample.split not in ("pool", "unassigned") or (sample.file_path, sample.split) != (candidate.file_path, candidate.split):
                raise ValueError("Mining candidate no longer matches pool")
            templates.append({"image_id": sample.image_id, "image_sha256": fingerprint(pool.root_dir, sample).sha256,
                              "reviewer": "", "verdict": "rejected", "confirmed_background": False,
                              "annotations": [a.model_dump(mode="json") for a in sample.annotations]})
        path = Path(path).expanduser().resolve()
        with path.open("x", encoding="utf-8") as file:
            json.dump(templates, file, indent=2, ensure_ascii=False)
            file.write("\n")
        return path

    def _mark_run_failed(self, run_id):
        if run_id is None:
            return
        run = self.manager.store.get_run(run_id)
        if run.status == "running":
            self.manager.set_status("run", run_id, "failed")
        elif run.status == "pending":
            self.manager.set_status("run", run_id, "cancelled")

    def _verify_model_artifact(self, state):
        from visionforge.tasks.object_detection.models import ModelArtifact
        if not state.model_artifact_path:
            raise ValueError("A registered checkpoint is required")
        model_path = str(Path(state.model_artifact_path).resolve())
        for experiment in self.manager.list_experiments(state.session_id):
            artifacts = self.manager.store.list_artifacts(experiment.experiment_id)
            for artifact in artifacts:
                if artifact.kind != "model_artifact" or artifact.path != model_path:
                    continue
                if self.manager.verify_artifact(experiment.experiment_id, artifact.artifact_id)["status"] != "verified":
                    raise ValueError("Model artifact is missing or changed")
                model = ModelArtifact.model_validate_json(Path(model_path).read_text(encoding="utf-8"))
                if model.experiment_id != experiment.experiment_id:
                    raise ValueError("Model artifact experiment provenance mismatch")
                checkpoints = [a for a in artifacts if a.kind == "checkpoint" and a.path == str(Path(model.checkpoint_path).resolve())]
                if not checkpoints or self.manager.verify_artifact(experiment.experiment_id, checkpoints[-1].artifact_id)["status"] != "verified":
                    raise ValueError("Checkpoint is missing, unregistered or changed")
                return
        raise ValueError("Model artifact is not registered in this session")

    def advance(self, workflow_id):
        state = self.get(workflow_id)
        if state.in_progress:
            raise RuntimeError("An operation is already in progress; do not rerun it")
        if state.stage in TERMINAL or state.stage in ("planning", "awaiting_review", "failed", "paused"):
            raise ValueError(f"Workflow cannot advance from {state.stage}")
        kinds = {"initialized": "preparation", "data_prepared": "training", "evaluating": "evaluation",
                 "analyzing_gaps": "analysis", "mining": "mining", "validating_candidates": "validation", "refining": "refinement"}
        kind = kinds[state.stage]
        if kind == "training" and state.training_attempts >= state.config.max_training_attempts_per_round:
            raise ValueError("Training attempt budget exhausted for this round")
        if kind in ("evaluation", "validation") or (kind == "training" and state.round > 0):
            self._verify_model_artifact(state)
        claimed = self.store.update(state, f"{kind}_started", in_progress=True,
                                    training_attempts=state.training_attempts + (kind == "training"))
        run_id = None
        try:
            run_config = {"round": claimed.round, "workflow_id": workflow_id}
            if kind == "evaluation":
                run_config["model_artifact_path"] = claimed.model_artifact_path
            run = self.manager.create_run(claimed.experiment_id, kind, config=run_config)
            run_id = run.run_id
            claimed = self.store.update(claimed, "run_created", active_run_id=run_id)
            self.manager.set_status("run", run_id, "running")
            directory = self.manager.prepare_run_directory(run_id)
            if kind == "preparation":
                result = self.executor.prepare(claimed, directory)
                target = "data_prepared"
            elif kind == "training":
                result = self.executor.train(claimed, directory)
                target = "evaluating"
            elif kind == "evaluation":
                result = self.executor.evaluate(claimed, directory)
                self.manager.record_metrics(run_id, result["metrics"], result["context"])
                target = None
            elif kind == "analysis":
                objectives = self.manager.store.get_session(claimed.session_id).objectives
                result = self.executor.analyze(claimed, directory, claimed.predictions_path, objectives)
                target = "planning"
            elif kind == "mining":
                result = self.executor.mine(claimed, directory)
                target = "awaiting_review" if claimed.config.review_mode == "manual" else "validating_candidates"
            elif kind == "validation":
                result = self.executor.validate_candidates(claimed, directory)
                report = json.loads(Path(result["auto_validation_path"]).read_text(encoding="utf-8"))
                decisions = [entry["decision"] for entry in report["entries"]]
                if "needs_review" in decisions:
                    target = "awaiting_review"
                elif "approved" in decisions:
                    target = "refining"
                else:
                    target = "paused"
                    result["stop_reason"] = "No candidate passed automatic validation"
            else:
                result = self.executor.refine(claimed, directory)
                target = "data_prepared"
            for artifact_kind, path in result.get("artifacts", []):
                self.manager.register_artifact(claimed.experiment_id, artifact_kind, path, run_id=run_id)
            self.manager.set_status("run", run_id, "completed")
            changes = {k: v for k, v in result.items() if k in WorkflowState.model_fields}
            if kind == "evaluation":
                kpi = self.manager.check_kpi(claimed.session_id, run_id)
                baseline = claimed.baseline_run_id or run_id
                if claimed.baseline_run_id:
                    comparison = self.manager.compare_experiments(baseline, run_id)
                    if not comparison.comparable:
                        target = "paused"; changes["stop_reason"] = "Evaluation is not comparable with baseline: " + "; ".join(comparison.reasons)
                if target is None:
                    if kpi.status == "unknown":
                        target = "paused"; changes["stop_reason"] = "KPI is unknown; investigate missing or invalid metrics"
                    elif kpi.status == "passed":
                        target = "completed"; changes["stop_reason"] = "All KPI objectives passed"
                    elif claimed.round >= claimed.config.max_rounds:
                        target = "budget_exhausted"; changes["stop_reason"] = "Refinement round budget exhausted"
                    else:
                        target = "analyzing_gaps"
                changes.update({"evaluation_run_id": run_id, "baseline_run_id": baseline})
                if target in TERMINAL:
                    self.manager.set_status("experiment", claimed.experiment_id, "completed")
            elif kind == "refinement":
                self.manager.set_status("experiment", claimed.experiment_id, "completed")
                child = self.manager.create_experiment(claimed.session_id, f"Round {claimed.round + 1}", result["dataset_id"],
                    claimed.config.model_family, claimed.config.model_name, parent_experiment_id=claimed.experiment_id,
                    round=claimed.round + 1, config={"plan": claimed.plan.model_dump(mode="json")})
                self.manager.set_status("experiment", child.experiment_id, "running")
                # New data must be validated and exported, so start at initialized.
                target = "initialized"
                changes.update({"experiment_id": child.experiment_id, "round": claimed.round + 1, "training_attempts": 0,
                                "prepared_dataset_path": None, "export_report_path": None, "export_fingerprint": None,
                                "validated_fingerprint": None, "evaluation_run_id": None, "predictions_path": None,
                                "gap_dir": None, "mining_result_path": None, "auto_validation_path": None, "auto_validation_sha256": None, "reviews_path": None, "reviews_sha256": None})
            validate_transition(claimed.stage, target)
            return self.store.update(claimed, f"{kind}_completed", stage=target, in_progress=False, active_run_id=None, **changes)
        except Exception as exc:
            if run_id is not None:
                self._mark_run_failed(run_id)
            current = self.get(workflow_id)
            if current.in_progress:
                self.store.update(current, f"{kind}_failed", stage="failed", in_progress=False, active_run_id=None,
                                  failed_stage=state.stage, error=f"{type(exc).__name__}: {exc}")
            raise

    def recover_interrupted(self, workflow_id, *, worker_stopped=False):
        """Mark in-flight runs failed after the caller confirms the old worker is stopped."""
        if worker_stopped is not True:
            raise ValueError("Confirm the previous worker has stopped before recovering")
        state = self.get(workflow_id)
        if not state.in_progress:
            raise ValueError("Workflow has no interrupted operation")
        experiment = self.manager.get_experiment(state.experiment_id)
        if experiment.status != "running":
            raise ValueError("Experiment changed during interruption; manual reconciliation required")
        for run in self.manager.store.list_runs(state.experiment_id):
            if run.config.get("workflow_id") == workflow_id and run.status in ("pending", "running"):
                self._mark_run_failed(run.run_id)
        return self.store.update(state, "interrupted", stage="failed", in_progress=False, active_run_id=None,
                                 failed_stage=state.stage, error="Interrupted operation requires explicit retry")

    def resume_validation(self, workflow_id):
        """Revalidate previously mined candidates under the trusted-ground-truth policy."""
        from visionforge.core.jobs import JobManager
        from visionforge.workflows.executor import load_pool
        from visionforge.tasks.object_detection.mining.schemas import MiningResult
        from visionforge.workflows.auto_validation import validate_trusted_candidates
        state = self.get(workflow_id)
        if state.in_progress or JobManager(self.manager.store.path).active_for_workflow(workflow_id):
            raise ValueError("Workflow still has an active operation")
        if state.stage != "paused" or state.stop_reason != "No candidate passed automatic validation":
            raise ValueError("Resume validation is supported only for workflows paused after rejecting all candidates")
        if state.config.review_mode == "manual" or not state.config.trusted_labeled_pool:
            raise ValueError("Explicitly trusted pool and automatic review mode are required")
        if self.manager.get_experiment(state.experiment_id).status != "running":
            raise ValueError("Experiment is not running")
        self._verify_model_artifact(state)
        dataset = self.executor._validated_dataset(state)
        required = {"mining_result": state.mining_result_path, "auto_validation_report": state.auto_validation_path}
        artifacts = self.manager.store.list_artifacts(state.experiment_id)
        for kind, path in required.items():
            entries = [a for a in artifacts if a.kind == kind and a.path == str(Path(path).resolve())] if path else []
            if not entries or self.manager.verify_artifact(state.experiment_id, entries[-1].artifact_id)["status"] != "verified":
                raise ValueError(f"Missing or changed registered artifact: {kind}")
        raw = Path(state.auto_validation_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != state.auto_validation_sha256:
            raise ValueError("Previous validation report changed")
        mining = MiningResult.model_validate_json(Path(state.mining_result_path).read_text(encoding="utf-8"))
        # Validate provenance, annotations and leakage before authorizing the state transition.
        validate_trusted_candidates(dataset, load_pool(state.config.pool_path), mining, state.config.review_mode)
        if not state.evaluation_run_id or not state.baseline_run_id:
            raise ValueError("Existing baseline and evaluation are required")
        self.manager.check_kpi(state.session_id, state.evaluation_run_id)
        return self.store.update(state, "candidate_validation_resume_requested", stage="validating_candidates",
                                 auto_validation_path=None, auto_validation_sha256=None,
                                 reviews_path=None, reviews_sha256=None, stop_reason=None, error=None, failed_stage=None)

    def retry(self, workflow_id):
        state = self.get(workflow_id)
        if state.in_progress or state.stage not in ("failed", "paused"):
            raise ValueError("Only failed or paused workflows can be retried")
        if self.manager.get_experiment(state.experiment_id).status != "running":
            raise ValueError("Experiment is not running; manual reconciliation required")
        if state.stage == "paused" and state.stop_reason == "No candidate passed automatic validation":
            raise ValueError("No candidates passed validation; inspect the report and create a new workflow or change the pool")
        target = state.failed_stage if state.stage == "failed" else "evaluating"
        if target not in ("initialized", "data_prepared", "evaluating", "analyzing_gaps", "mining", "validating_candidates", "refining"):
            raise ValueError("No retryable stage")
        return self.store.update(state, "retry_requested", stage=target, error=None, failed_stage=None, stop_reason=None)

    def result(self, workflow_id):
        state = self.get(workflow_id)
        kpi = self.manager.check_kpi(state.session_id, state.evaluation_run_id).model_dump(mode="json") if state.evaluation_run_id else None
        best = None
        if state.baseline_run_id:
            best = self.manager.get_best_experiment(state.session_id, state.baseline_run_id, state.config.metric, state.config.direction, include_unfinished=True)
            if state.stage == "completed":
                # Prefer the current KPI-satisfying run, not a higher single metric that fails another objective.
                metrics, _ = self.manager.store.get_metrics(state.evaluation_run_id)
                best = {"experiment_id": state.experiment_id, "run_id": state.evaluation_run_id,
                        "metric": state.config.metric, "value": metrics.get(state.config.metric)}
            if best is not None:
                from visionforge.tasks.object_detection.models import ModelArtifact
                run = self.manager.store.get_run(best["run_id"])
                model_path = run.config.get("model_artifact_path")
                artifacts = self.manager.store.list_artifacts(best["experiment_id"])
                model_entries = [a for a in artifacts if a.kind == "model_artifact" and a.path == model_path]
                best["model_artifact_path"] = model_path
                best["checkpoint_path"] = None
                best["checkpoint_status"] = "missing_or_unverified"
                if model_entries and self.manager.verify_artifact(best["experiment_id"], model_entries[-1].artifact_id)["status"] == "verified":
                    model = ModelArtifact.model_validate_json(Path(model_path).read_text(encoding="utf-8"))
                    checkpoint_path = str(Path(model.checkpoint_path).resolve())
                    checkpoints = [a for a in artifacts if a.kind == "checkpoint" and a.path == checkpoint_path]
                    if checkpoints and self.manager.verify_artifact(best["experiment_id"], checkpoints[-1].artifact_id)["status"] == "verified":
                        best["checkpoint_path"] = checkpoint_path
                        best["checkpoint_status"] = "verified"
        return WorkflowResult(state=state, best_experiment=best, kpi=kpi)
