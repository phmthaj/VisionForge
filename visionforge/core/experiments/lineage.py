"""Trace experiment ancestry and explicitly registered dataset/model artifacts."""


def get_lineage(store, experiment_id):
    lineage = []
    seen = set()
    current = experiment_id
    while current is not None:
        if current in seen:
            raise ValueError("Cycle detected in experiment lineage")
        seen.add(current)
        experiment = store.get_experiment(current)
        lineage.append({"experiment": experiment.model_dump(mode="json"),
                        "runs": [run.model_dump(mode="json") for run in store.list_runs(current)],
                        "artifacts": [artifact.model_dump(mode="json") for artifact in store.list_artifacts(current)]})
        current = experiment.parent_experiment_id
    return tuple(reversed(lineage))
