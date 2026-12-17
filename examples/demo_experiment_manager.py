"""Register an existing evaluation without running inference or training.

Legacy evaluation JSON does not prove the identity of image bytes at evaluation
time. The evaluation-set fingerprint is therefore left unknown rather than
claiming a reproducible comparison from a dataset name alone.
"""

import argparse
import json
from pathlib import Path

from visionforge.core.experiments import EvaluationContext, ExperimentManager, Objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, help="Existing evaluation_result.json")
    parser.add_argument("--database", required=True, help="SQLite database path")
    parser.add_argument("--model-family", required=True)
    parser.add_argument("--model-name", required=True)
    args = parser.parse_args()
    path = Path(args.evaluation).resolve(strict=True)
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    if evaluation.get("status") != "success":
        raise ValueError("Evaluation must have status success")
    manager = ExperimentManager(args.database)
    session = manager.create_session("Imported evaluation", "object_detection",
                                     objectives=(Objective(metric="map50", operator=">=", target=.7),))
    experiment = manager.create_experiment(session.session_id, "Baseline", evaluation["dataset_id"],
                                           args.model_family, args.model_name, is_baseline=True)
    manager.set_status("experiment", experiment.experiment_id, "running")
    run = manager.create_run(experiment.experiment_id, "evaluation", config=evaluation["config"])
    manager.set_status("run", run.run_id, "running")
    config = evaluation["config"]
    ctx = EvaluationContext(evaluation_set_fingerprint=None, class_mapping_fingerprint=None,
                            metric_protocol=evaluation.get("metric_protocol"),
                            confidence_threshold=config.get("operating_confidence_threshold"),
                            iou_threshold=config.get("operating_iou_threshold"),
                            image_count=evaluation.get("evaluated_images"),
                            parameters={"config": config, "evaluator_name": evaluation.get("evaluator_name"),
                                        "evaluator_version": evaluation.get("evaluator_version")})
    manager.record_metrics(run.run_id, evaluation["metrics"], ctx)
    manager.register_artifact(experiment.experiment_id, "evaluation_result", path, run_id=run.run_id,
                              metadata={"model_artifact_id": evaluation["model_artifact_id"]})
    manager.set_status("run", run.run_id, "completed")
    manager.set_status("experiment", experiment.experiment_id, "completed")
    print(json.dumps({"session_id": session.session_id, "experiment_id": experiment.experiment_id,
                      "evaluation_run_id": run.run_id,
                      "kpi": manager.check_kpi(session.session_id, run.run_id).model_dump(mode="json"),
                      "comparison_ready": False,
                      "reason": "Legacy artifact does not contain verified evaluation and class mapping fingerprints."}, indent=2))


if __name__ == "__main__":
    main()
