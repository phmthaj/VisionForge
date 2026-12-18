"""Structured workflow reports derived from persisted experiments."""
import json
import uuid
from pathlib import Path


def workflow_report(workflow, workflow_id):
    result = workflow.result(workflow_id)
    state = result.state
    manager = workflow.manager
    rounds = []
    for experiment in manager.list_experiments(state.session_id):
        evaluations = []
        for run in manager.store.list_runs(experiment.experiment_id):
            if run.kind != 'evaluation' or run.status != 'completed':
                continue
            try:
                metrics, context = manager.store.get_metrics(run.run_id)
            except KeyError:
                continue
            evaluations.append({'run_id': run.run_id, 'metrics': metrics,
                                'context': context.model_dump(mode='json') if context else None})
        rounds.append({'experiment_id': experiment.experiment_id, 'round': experiment.round,
                       'dataset_id': experiment.dataset_id, 'model_name': experiment.model_name,
                       'status': experiment.status, 'evaluations': evaluations})
    return {'workflow_id': workflow_id, 'session_id': state.session_id, 'stage': state.stage,
            'stop_reason': state.stop_reason, 'error': state.error,
            'kpi': result.kpi, 'best_experiment': result.best_experiment, 'experiments': rounds}


def export_workflow_report(workflow, workflow_id):
    report = workflow_report(workflow, workflow_id)
    state = workflow.get(workflow_id)
    directory = workflow.manager.artifact_root / state.session_id / 'reports'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{workflow_id}_{uuid.uuid4().hex}.json'
    with path.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')
    workflow.manager.register_artifact(state.experiment_id, 'workflow_report', path)
    return {'path': str(path), 'report': report}
