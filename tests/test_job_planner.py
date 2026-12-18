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


def test_planner_invoked_only_at_planning_and_stops_at_review(tmp_path):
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
    from visionforge.core.experiments import ExperimentManager
    workflow.manager = ExperimentManager(tmp_path / "decisions.db")
    assert run_with_planner(workflow, 'wf', planner).stage == 'awaiting_review'
    assert planner.calls == 1 and len(workflow.submitted) == 1
    assert run_with_planner(workflow, 'wf', planner).stage == 'awaiting_review'
    assert planner.calls == 1


def test_planner_validates_plan_and_records_structured_evidence(tmp_path, monkeypatch):
    from visionforge.core.jobs import planner as module
    monkeypatch.setattr(module, 'decision_context', lambda workflow, state: {})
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
    monkeypatch.setattr(module, 'decision_context', lambda workflow, state: {})
    monkeypatch.setattr(module, 'gap_summary', lambda s, limit: {'num_weak_images': 1, 'weak_classes': [{'class_id': 0}]})
    workflow = SimpleNamespace(manager=SimpleNamespace(artifact_root=tmp_path, register_artifact=lambda *a, **kw: None))
    def run(command, **kwargs):
        Path(command[command.index('--output-last-message') + 1]).write_text(json.dumps(
            {'target_class_ids': [0], 'mining_budget': 999, 'epochs': 1, 'augmentation': [], 'max_augmented_images': 0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess, 'run', run)
    with pytest.raises(ValueError, match='mining budget'):
        CodexPlanner().plan(workflow, state())


def test_shared_planner_budget_counts_failed_attempt(tmp_path):
    from visionforge.core.experiments import ExperimentManager
    from visionforge.core.jobs.decisions import plan_and_submit
    workflow = SimpleNamespace(manager=ExperimentManager(tmp_path / 'db'))
    current = state().model_copy(update={'config': state().config.model_copy(update={'max_agent_calls': 1})})
    class Planner:
        calls = 0
        def plan(self, *args):
            self.calls += 1
            raise RuntimeError('timeout')
    planner = Planner()
    with pytest.raises(RuntimeError, match='timeout'):
        plan_and_submit(workflow, current, planner)
    with pytest.raises(RuntimeError, match='budget exhausted'):
        plan_and_submit(workflow, current, planner)
    assert planner.calls == 1


def test_planning_context_includes_objectives_and_evaluations(tmp_path):
    import runpy
    from pathlib import Path
    from visionforge.core.jobs.planning_context import decision_context
    helper = runpy.run_path(str(Path(__file__).with_name('test_deft_workflow.py')))
    workflow, current, _ = helper['setup'](tmp_path)
    current = workflow.run_until_blocked(current.workflow_id)
    evidence = decision_context(workflow, current)
    assert evidence['objectives'][0]['target'] == .7
    assert evidence['evaluations'][0]['metrics']['map50'] == .5
    assert evidence['evaluations'][0]['comparable_to_baseline']
    assert evidence['remaining_rounds'] == 1
