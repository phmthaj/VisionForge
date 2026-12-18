import json
import runpy
from pathlib import Path

import pytest

from visionforge.core.experiments import EvaluationContext, ExperimentManager, Objective
from visionforge.tasks.object_detection.mining import MiningConfig, mine_candidates
from visionforge.tasks.object_detection.mining.selector import fingerprint
from visionforge.tasks.object_detection.models import ModelArtifact
from visionforge.workflows import DEFTWorkflow, RefinementPlan, WorkflowConfig


class StubExecutor:
    def __init__(self, pool, gap, embedder):
        self.pool, self.gap, self.embedder = pool, gap, embedder

    def prepare(self, state, directory):
        return {"validated_fingerprint": "verified", "prepared_dataset_path": state.dataset_path,
                "export_report_path": str(directory / "export.json"), "export_fingerprint": "verified"}

    def train(self, state, directory):
        checkpoint = directory / "best.pt"; checkpoint.write_bytes(b"weights")
        model = ModelArtifact(artifact_id=f"model_{state.round}", model_id=state.config.model_name,
                              experiment_id=state.experiment_id, dataset_id=state.dataset_id,
                              checkpoint_path=str(checkpoint), backend="ultralytics", reverse_class_mapping={0: 0},
                              class_names={0: "cat"}, training_image_size=64)
        path = directory / "model.json"; path.write_text(model.model_dump_json())
        return {"model_artifact_path": str(path), "artifacts": [("model_artifact", path), ("checkpoint", checkpoint)]}

    def evaluate(self, state, directory):
        predictions = directory / "predictions.json"; predictions.write_text("{}")
        ctx = EvaluationContext(evaluation_set_fingerprint="same", class_mapping_fingerprint="same", metric_protocol="test",
                                confidence_threshold=.25, iou_threshold=.5, image_count=1, parameters={})
        return {"metrics": {"map50": .5 if state.round == 0 else .8}, "context": ctx, "predictions_path": str(predictions)}

    def analyze(self, state, directory, predictions_path, objectives):
        return {"gap_dir": str(directory)}

    def mine(self, state, directory):
        from visionforge.workflows.executor import load_canonical
        result = mine_candidates(load_canonical(state.dataset_path), self.pool, self.gap, self.embedder,
                                 MiningConfig(budget=state.plan.mining_budget), directory / "mining")
        assert result.selected
        return {"mining_result_path": str(directory / "mining" / "mining_result.json")}

    def refine(self, state, directory):
        from visionforge.workflows.executor import load_canonical
        dataset = load_canonical(state.dataset_path)
        updated = dataset.model_copy(update={"dataset_id": "v2"})
        path = directory / "dataset.json"; path.write_text(updated.model_dump_json())
        return {"dataset_path": str(path), "dataset_id": "v2"}


def setup(tmp_path, max_rounds=1, max_attempts=1):
    helpers = runpy.run_path(str(Path(__file__).with_name("test_data_mining.py")))
    dataset, pool, gap = helpers["create_fixture"](tmp_path)
    dataset_path = tmp_path / "data.json"; dataset_path.write_text(dataset.model_dump_json())
    pool_path = tmp_path / "pool.json"; pool_path.write_text(pool.model_dump_json())
    manager = ExperimentManager(tmp_path / "experiments.db")
    workflow = DEFTWorkflow(manager, StubExecutor(pool, gap, helpers["TestEmbedder"]()))
    cfg = WorkflowConfig(dataset_path=str(dataset_path), pool_path=str(pool_path), max_rounds=max_rounds,
                         max_epochs_per_round=2, max_training_attempts_per_round=max_attempts)
    state = workflow.create(cfg, name="traffic", objectives=[Objective(metric="map50", operator=">=", target=.7)])
    return workflow, state, pool


def test_controlled_loop_and_resume_across_instances(tmp_path):
    workflow, state, pool = setup(tmp_path)
    state = workflow.advance(state.workflow_id); assert state.stage == "data_prepared"
    state = workflow.advance(state.workflow_id); assert state.stage == "evaluating"
    workflow = DEFTWorkflow(ExperimentManager(tmp_path / "experiments.db"), workflow.executor)
    state = workflow.advance(state.workflow_id); assert state.stage == "analyzing_gaps"
    state = workflow.advance(state.workflow_id); assert state.stage == "planning"
    with pytest.raises(ValueError, match="epochs exceed"):
        workflow.submit_plan(state.workflow_id, RefinementPlan(mining_budget=1, epochs=3))
    state = workflow.submit_plan(state.workflow_id, RefinementPlan(mining_budget=2, epochs=1))
    state = workflow.advance(state.workflow_id); assert state.stage == "awaiting_review"
    template_path = workflow.create_review_template(state.workflow_id, tmp_path / "template.json")
    template = json.loads(template_path.read_text())
    assert all(row["verdict"] == "rejected" and row["reviewer"] == "" for row in template)
    with pytest.raises(ValueError):
        workflow.submit_reviews(state.workflow_id, template_path)
    mining = json.loads(Path(state.mining_result_path).read_text())
    sample_index = {s.image_id: s for s in pool.samples}
    reviews = [{"image_id": c["image_id"], "image_sha256": fingerprint(pool.root_dir, sample_index[c["image_id"]]).sha256,
                "reviewer": "human", "verdict": "approved", "confirmed_background": True} for c in mining["selected"]]
    review_path = tmp_path / "reviews.json"; review_path.write_text(json.dumps(reviews))
    state = workflow.submit_reviews(state.workflow_id, review_path); assert state.stage == "refining"
    state = workflow.advance(state.workflow_id); assert state.stage == "initialized" and state.round == 1
    state = workflow.advance(state.workflow_id); assert state.stage == "data_prepared"
    state = workflow.advance(state.workflow_id); assert state.stage == "evaluating"
    state = workflow.advance(state.workflow_id); assert state.stage == "completed"
    result = workflow.result(state.workflow_id)
    assert result.kpi["status"] == "passed" and result.best_experiment["value"] == .8
    assert result.best_experiment["checkpoint_status"] == "verified"
    assert Path(result.best_experiment["checkpoint_path"]).is_file()
    Path(result.best_experiment["checkpoint_path"]).write_bytes(b"modified")
    assert workflow.result(state.workflow_id).best_experiment["checkpoint_status"] == "missing_or_unverified"
    assert len(workflow.manager.get_experiment_lineage(state.experiment_id)) == 2


def test_budget_exhaustion_test_split_and_no_unvalidated_training(tmp_path):
    workflow, state, _ = setup(tmp_path, max_rounds=0)
    with pytest.raises(ValueError, match="validation split"):
        WorkflowConfig(dataset_path=state.dataset_path, evaluation={"split": "test"})
    with pytest.raises(ValueError, match="planning state"):
        workflow.submit_plan(state.workflow_id, RefinementPlan(mining_budget=1, epochs=1))
    state = workflow.run_until_blocked(state.workflow_id)
    assert state.stage == "budget_exhausted"
    assert workflow.result(state.workflow_id).best_experiment["value"] == .5


def test_interrupted_training_requires_recovery_and_respects_attempt_limit(tmp_path):
    workflow, state, _ = setup(tmp_path)
    state = workflow.advance(state.workflow_id)
    state = workflow.store.update(state, "simulated_crash", in_progress=True, training_attempts=1)
    with pytest.raises(RuntimeError, match="already in progress"):
        workflow.advance(state.workflow_id)
    with pytest.raises(ValueError, match="previous worker"):
        workflow.recover_interrupted(state.workflow_id)
    state = workflow.recover_interrupted(state.workflow_id, worker_stopped=True)
    assert state.stage == "failed"
    state = workflow.retry(state.workflow_id)
    with pytest.raises(ValueError, match="attempt budget"):
        workflow.advance(state.workflow_id)


def test_unknown_kpi_pauses_instead_of_continuing(tmp_path):
    workflow, state, _ = setup(tmp_path)
    original = workflow.executor.evaluate

    def unknown(*args):
        result = original(*args)
        result["metrics"]["map50"] = None
        return result

    workflow.executor.evaluate = unknown
    for _ in range(3):
        state = workflow.advance(state.workflow_id)
    assert state.stage == "paused"
    assert workflow.result(state.workflow_id).kpi["status"] == "unknown"
    with pytest.raises(ValueError, match="cannot advance"):
        workflow.advance(state.workflow_id)


def test_concurrent_state_update_is_rejected(tmp_path):
    workflow, state, _ = setup(tmp_path)
    workflow.store.update(state, "first", stop_reason="updated")
    with pytest.raises(RuntimeError, match="concurrently"):
        workflow.store.update(state, "stale", stop_reason="stale")


def test_changed_checkpoint_is_rejected_before_evaluation(tmp_path):
    workflow, state, _ = setup(tmp_path)
    state = workflow.advance(state.workflow_id)
    state = workflow.advance(state.workflow_id)
    artifact = ModelArtifact.model_validate_json(Path(state.model_artifact_path).read_text())
    Path(artifact.checkpoint_path).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checkpoint is missing, unregistered or changed"):
        workflow.advance(state.workflow_id)
    assert workflow.get(state.workflow_id).stage == "evaluating"


def test_modified_export_is_rejected_before_training(tmp_path):
    helpers = runpy.run_path(str(Path(__file__).with_name("test_data_mining.py")))
    dataset, _, _ = helpers["create_fixture"](tmp_path)
    path = tmp_path / "data.json"; path.write_text(dataset.model_dump_json())
    workflow = DEFTWorkflow(ExperimentManager(tmp_path / "db"))
    state = workflow.create(WorkflowConfig(dataset_path=str(path), max_rounds=0, max_epochs_per_round=1),
                            name="test", objectives=[Objective(metric="map50", operator=">=", target=.7)])
    state = workflow.advance(state.workflow_id)
    export = json.loads(Path(state.export_report_path).read_text())
    label = next(Path(export["output_dir"]).rglob("*.txt"))
    label.write_text("0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError, match="export changed"):
        workflow.advance(state.workflow_id)
    assert workflow.get(state.workflow_id).stage == "failed"


def test_managed_workflow_report_tracks_each_evaluation(tmp_path):
    from visionforge.application.reporting import export_workflow_report
    workflow, state, _ = setup(tmp_path, max_rounds=0)
    state = workflow.run_until_blocked(state.workflow_id)
    output = export_workflow_report(workflow, state.workflow_id)
    report = json.loads(Path(output['path']).read_text())
    assert report['stage'] == 'budget_exhausted'
    assert report['experiments'][0]['evaluations'][0]['metrics']['map50'] == .5
    artifacts = workflow.manager.store.list_artifacts(state.experiment_id)
    assert any(a.kind == 'workflow_report' and a.path == output['path'] for a in artifacts)


def test_invalid_training_config_rejected_before_workflow_creation(tmp_path):
    workflow, state, _ = setup(tmp_path)
    with pytest.raises(ValueError, match="batch"):
        workflow.create(state.config.model_copy(update={"training": {"batch": 8}}), name="bad",
                        objectives=[Objective(metric="map50", operator=">=", target=.7)])
    assert len(workflow.manager.list_experiments(state.session_id)) == 1


def test_paused_workflow_exposes_verified_baseline_checkpoint(tmp_path):
    workflow, state, _ = setup(tmp_path)
    state = workflow.run_until_blocked(state.workflow_id)
    workflow.store.update(state, 'test_pause', stage='paused', stop_reason='No candidates')
    result = workflow.result(state.workflow_id)
    assert result.best_experiment['checkpoint_status'] == 'verified'
    assert result.best_experiment['value'] == .5


def test_resume_validation_preserves_baseline_and_old_report(tmp_path):
    import hashlib
    from visionforge.workflows.executor import load_canonical
    workflow, state, pool = setup(tmp_path)
    cfg = state.config.model_copy(update={'review_mode': 'autonomous', 'trusted_labeled_pool': True})
    state = workflow.store.update(state, 'set_test_policy', config=cfg)
    state = workflow.run_until_blocked(state.workflow_id)
    workflow.submit_plan(state.workflow_id, RefinementPlan(mining_budget=2, epochs=1))
    state = workflow.advance(state.workflow_id)
    workflow.manager.register_artifact(state.experiment_id, 'mining_result', state.mining_result_path)
    report = tmp_path / 'old_report.json'
    report.write_text('{"policy_version":"model_agreement_v1","entries":[]}')
    original = report.read_bytes()
    workflow.manager.register_artifact(state.experiment_id, 'auto_validation_report', report)
    state = workflow.store.update(state, 'test_pause', stage='paused', stop_reason='No candidate passed automatic validation',
        auto_validation_path=str(report.resolve()), auto_validation_sha256=hashlib.sha256(original).hexdigest())
    workflow.executor._validated_dataset = lambda state: load_canonical(state.dataset_path)
    baseline, checkpoint, attempts = state.baseline_run_id, state.model_artifact_path, state.training_attempts
    resumed = workflow.resume_validation(state.workflow_id)
    assert resumed.stage == 'validating_candidates'
    assert resumed.baseline_run_id == baseline and resumed.model_artifact_path == checkpoint
    assert resumed.training_attempts == attempts and report.read_bytes() == original
    assert resumed.auto_validation_path is None and resumed.mining_result_path == state.mining_result_path
    with pytest.raises(ValueError, match='paused'):
        workflow.resume_validation(state.workflow_id)
