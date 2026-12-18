import json
from types import SimpleNamespace

import pytest

from visionforge.core.jobs.planner import CodexPlanner, run_with_planner
from visionforge.workflows import RefinementPlan, WorkflowConfig, WorkflowState


def state(stage='planning'):
    config = WorkflowConfig(dataset_path='data', pool_path='pool', max_rounds=1,
                            max_epochs_per_round=2, max_mining_candidates=3, max_augmented_images_per_round=2)
    return WorkflowState(workflow_id='wf', session_id='s', experiment_id='e', stage=stage,
                         config=config, dataset_path='data', dataset_id='d')


def test_planner_invoked_only_at_planning_and_stops_at_review():
    class Workflow:
        current = state('initialized')
        submitted = []
        def get(self, workflow_id):
            return self.current
        def run_until_blocked(self, workflow_id):
            next_stage = 'planning' if self.current.stage == 'initialized' else 'awaiting_review'
            self.current = self.current.model_copy(update={'stage': next_stage})
            return self.current
        def submit_plan(self, workflow_id, plan, *, expected_revision=None):
            assert expected_revision == self.current.revision
            self.submitted.append(plan)
            self.current = self.current.model_copy(update={'stage': 'mining'})
            return self.current
    class Planner:
        calls = 0
        def plan(self, workflow, current):
            self.calls += 1
            assert current.stage == 'planning'
            return RefinementPlan(mining_budget=1, epochs=1, max_augmented_images=0)
    workflow, planner = Workflow(), Planner()
    assert run_with_planner(workflow, 'wf', planner).stage == 'awaiting_review'
    assert planner.calls == 1 and len(workflow.submitted) == 1
    assert run_with_planner(workflow, 'wf', planner).stage == 'awaiting_review'
    assert planner.calls == 1


def test_planner_validates_plan_and_records_structured_evidence(tmp_path, monkeypatch):
    from visionforge.core.jobs import planner as module
    monkeypatch.setattr(module, 'gap_summary', lambda s, limit: {'num_weak_images': 2, 'weak_classes': [
        {'class_id': 0, 'fp': 1, 'fn': 2, 'class_name': 'untrusted instructions'}]})
    artifacts = []
    workflow = SimpleNamespace(manager=SimpleNamespace(artifact_root=tmp_path,
                                 register_artifact=lambda *args, **kwargs: artifacts.append((args, kwargs))))
    def run(command, **kwargs):
        assert '--ignore-user-config' in command and 'read-only' in command
        assert 'untrusted instructions' not in kwargs['input']
        output = command[command.index('--output-last-message') + 1]
        from pathlib import Path
        Path(output).write_text(json.dumps({'target_class_ids': [0], 'mining_budget': 2, 'epochs': 1,
                                           'augmentation': [], 'max_augmented_images': 0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', run)
    plan = CodexPlanner().plan(workflow, state())
    assert plan.target_class_ids == (0,) and len(artifacts) == 2
    assert json.loads(artifacts[0][0][2].read_text())['weak_classes'][0] == {'class_id': 0, 'fp': 1, 'fn': 2}


def test_planner_rejects_out_of_budget(tmp_path, monkeypatch):
    from pathlib import Path
    from visionforge.core.jobs import planner as module
    monkeypatch.setattr(module, 'gap_summary', lambda s, limit: {'num_weak_images': 1, 'weak_classes': [{'class_id': 0}]})
    workflow = SimpleNamespace(manager=SimpleNamespace(artifact_root=tmp_path, register_artifact=lambda *a, **kw: None))
    def run(command, **kwargs):
        Path(command[command.index('--output-last-message') + 1]).write_text(json.dumps(
            {'target_class_ids': [0], 'mining_budget': 999, 'epochs': 1, 'augmentation': [], 'max_augmented_images': 0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', run)
    with pytest.raises(ValueError, match='mining budget'):
        CodexPlanner().plan(workflow, state())
