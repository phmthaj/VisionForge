"""Bounded persisted evidence for a refinement decision."""
import csv
import math


def decision_context(workflow, state):
    manager = workflow.manager
    history, training = [], []
    session = manager.store.get_session(state.session_id)
    for experiment in manager.list_experiments(state.session_id):
        for run in manager.store.list_runs(experiment.experiment_id):
            if run.status != 'completed':
                continue
            if run.kind == 'evaluation':
                metrics, _ = manager.store.get_metrics(run.run_id)
                comparable = None
                if state.baseline_run_id:
                    comparable = manager.compare_experiments(state.baseline_run_id, run.run_id).comparable
                history.append({'round': experiment.round, 'metrics': metrics, 'comparable_to_baseline': comparable})
            elif run.kind == 'training' and experiment.experiment_id == state.experiment_id:
                path = manager.artifact_root / state.session_id / experiment.experiment_id / run.run_id / 'training/backend/results.csv'
                if path.is_file():
                    with path.open(newline='', encoding='utf-8-sig') as file:
                        # Retain only the final five rows and known numeric fields.
                        from collections import deque
                        rows = deque(csv.DictReader(file), maxlen=5)
                    for row in rows:
                        clean = {}
                        for key, value in row.items():
                            if key and key.strip() in ('epoch', 'train/box_loss', 'train/cls_loss', 'train/dfl_loss', 'val/box_loss', 'val/cls_loss', 'val/dfl_loss', 'metrics/mAP50(B)'):
                                try:
                                    number = float(value)
                                    if math.isfinite(number):
                                        clean[key.strip()] = number
                                except (ValueError, TypeError):
                                    pass
                        training.append(clean)
    return {'objectives': [o.model_dump(mode='json') for o in session.objectives],
            'evaluations': history[-10:], 'training_tail': training[-5:],
            'previous_plan': state.plan.model_dump(mode='json') if state.plan else None,
            'remaining_rounds': max(0, state.config.max_rounds-state.round)}
