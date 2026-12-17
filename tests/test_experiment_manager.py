import sqlite3

import pytest

from visionforge.core.experiments import Budget, EvaluationContext, ExperimentManager, Objective, check_kpi


def context(**changes):
    data = {"evaluation_set_fingerprint": "val-content-v1", "class_mapping_fingerprint": "classes-v1",
            "metric_protocol": "COCO AP50", "confidence_threshold": .001, "iou_threshold": .5,
            "image_count": 28, "parameters": {"max_detections": 100}}
    data.update(changes)
    return EvaluationContext(**data)


def add_experiment(manager, session_id, name, metric, ctx, *, parent=None, round=0, baseline=False):
    experiment = manager.create_experiment(session_id, name, "dataset", "model", "model-a",
                                           parent_experiment_id=parent, round=round, is_baseline=baseline)
    manager.set_status("experiment", experiment.experiment_id, "running")
    run = manager.create_run(experiment.experiment_id, "evaluation")
    manager.set_status("run", run.run_id, "running")
    manager.record_metrics(run.run_id, metric, ctx)
    manager.set_status("run", run.run_id, "completed")
    manager.set_status("experiment", experiment.experiment_id, "completed")
    return experiment, run


def test_persistent_lineage_kpi_and_comparison(tmp_path):
    db = tmp_path / "visionforge.db"
    manager = ExperimentManager(db)
    s = manager.create_session("traffic", "object_detection", objectives=(
        Objective(metric="map50", operator=">=", target=.7), Objective(metric="latency_ms", operator="<=", target=30)),
        budget=Budget(max_rounds=3, max_epochs_per_round=50))
    baseline, r1 = add_experiment(manager, s.session_id, "baseline", {"map50": .52, "latency_ms": 25}, context(), baseline=True)
    exp, r2 = add_experiment(manager, s.session_id, "round1", {"map50": .63, "latency_ms": 25}, context(), parent=baseline.experiment_id, round=1)
    other, r3 = add_experiment(manager, s.session_id, "different-val", {"map50": .99}, context(evaluation_set_fingerprint="changed"), parent=baseline.experiment_id, round=1)
    manager = ExperimentManager(db)
    assert len(manager.list_experiments(s.session_id)) == 3
    assert manager.check_kpi(s.session_id, r2.run_id).status == "failed"
    comparison = manager.compare_experiments(r1.run_id, r2.run_id)
    assert comparison.comparable and comparison.metrics["map50"]["delta"] == pytest.approx(.11)
    changed = manager.compare_experiments(r1.run_id, r3.run_id)
    assert not changed.comparable and changed.metrics["map50"]["delta"] is None
    assert "Different evaluation_set_fingerprint" in changed.reasons
    assert manager.get_best_experiment(s.session_id, r1.run_id, "map50")["experiment_id"] == exp.experiment_id
    assert [x["experiment"]["experiment_id"] for x in manager.get_experiment_lineage(exp.experiment_id)] == [baseline.experiment_id, exp.experiment_id]
    assert manager.get_experiment_summary(exp.experiment_id)["runs"][0]["metrics"]["map50"] == .63


def test_kpi_missing_invalid_and_task_agnostic():
    objectives = (Objective(metric="cer", operator="<=", target=.1), Objective(metric="latency", operator="<=", target=30))
    assert check_kpi(objectives, {"cer": .05, "latency": 20}).status == "passed"
    assert check_kpi(objectives, {"cer": .2, "latency": None}).status == "unknown"
    assert check_kpi(objectives, {"cer": float("nan"), "latency": True}).status == "unknown"
    assert check_kpi((), {}).status == "unknown"


@pytest.mark.parametrize("changed", [
    {"evaluation_set_fingerprint": None}, {"class_mapping_fingerprint": "other"},
    {"metric_protocol": "different"}, {"confidence_threshold": .25},
    {"iou_threshold": .7}, {"image_count": 10}, {"parameters": None},
    {"parameters": {"max_detections": 300}},
])
def test_comparison_fails_closed_on_mismatched_or_missing_context(tmp_path, changed):
    manager = ExperimentManager(tmp_path / "db")
    session = manager.create_session("test", "classification")
    _, a = add_experiment(manager, session.session_id, "a", {"accuracy": .8}, context(), baseline=True)
    _, b = add_experiment(manager, session.session_id, "b", {"accuracy": .9}, context(**changed))
    result = manager.compare_experiments(a.run_id, b.run_id)
    assert not result.comparable
    assert result.metrics["accuracy"]["delta"] is None


def test_status_transactions_and_metric_immutability(tmp_path):
    manager = ExperimentManager(tmp_path / "db")
    session = manager.create_session("s", "ocr")
    exp = manager.create_experiment(session.session_id, "baseline", "data", "arch", "m", is_baseline=True)
    with pytest.raises(sqlite3.IntegrityError):
        manager.create_experiment(session.session_id, "second baseline", "data", "arch", "m", is_baseline=True)
    with pytest.raises(ValueError):
        manager.set_status("experiment", exp.experiment_id, "completed")
    manager.set_status("experiment", exp.experiment_id, "running")
    run = manager.create_run(exp.experiment_id, "evaluation")
    manager.set_status("run", run.run_id, "running")
    with pytest.raises(ValueError, match="metrics"):
        manager.set_status("run", run.run_id, "completed")
    with pytest.raises(ValueError, match="active runs"):
        manager.set_status("experiment", exp.experiment_id, "completed")
    with pytest.raises(ValueError, match="finite"):
        manager.record_metrics(run.run_id, {"cer": float("inf")}, context())
    manager.record_metrics(run.run_id, {"cer": .1}, None)
    with pytest.raises(sqlite3.IntegrityError):
        manager.record_metrics(run.run_id, {"cer": .2}, context())
    assert manager.store.get_metrics(run.run_id)[0] == {"cer": .1}
    manager.set_status("run", run.run_id, "completed")
    assert not manager.compare_experiments(run.run_id, run.run_id).comparable
    manager.set_status("experiment", exp.experiment_id, "completed")
    assert [x["event"] for x in manager.store.history("run", run.run_id)] == ["created", "status_changed", "metrics_recorded", "status_changed"]


def test_artifact_integrity_and_training_metrics(tmp_path):
    manager = ExperimentManager(tmp_path / "db")
    session = manager.create_session("s", "segmentation")
    exp = manager.create_experiment(session.session_id, "base", "data", "seg", "m", is_baseline=True)
    manager.set_status("experiment", exp.experiment_id, "running")
    run = manager.create_run(exp.experiment_id, "training")
    assert manager.prepare_run_directory(run.run_id).is_dir()
    manager.set_status("run", run.run_id, "running")
    manager.record_metrics(run.run_id, {"loss": .4})
    path = tmp_path / "checkpoint.pt"; path.write_bytes(b"weights")
    artifact = manager.register_artifact(exp.experiment_id, "checkpoint", path, run_id=run.run_id)
    assert manager.verify_artifact(exp.experiment_id, artifact.artifact_id)["status"] == "verified"
    path.write_bytes(b"changed")
    assert manager.verify_artifact(exp.experiment_id, artifact.artifact_id)["status"] == "changed"
    path.unlink()
    assert manager.verify_artifact(exp.experiment_id, artifact.artifact_id)["status"] == "missing"


def test_task_without_iou_can_compare_with_explicit_not_applicable(tmp_path):
    manager = ExperimentManager(tmp_path / "db")
    session = manager.create_session("ocr", "ocr")
    ctx = context(class_mapping_fingerprint="not_applicable", iou_threshold="not_applicable",
                  confidence_threshold="not_applicable", metric_protocol="CER")
    _, a = add_experiment(manager, session.session_id, "a", {"cer": .2}, ctx, baseline=True)
    _, b = add_experiment(manager, session.session_id, "b", {"cer": .1}, ctx)
    assert manager.compare_experiments(a.run_id, b.run_id).comparable


def test_rejects_path_traversal_ids(tmp_path):
    manager = ExperimentManager(tmp_path / "db")
    with pytest.raises(ValueError):
        manager.create_session("name", "ocr", session_id="../escape")
