"""Request one bounded refinement plan from a separate non-interactive Codex turn."""
import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

from visionforge.agent.context import gap_summary
from visionforge.workflows import RefinementPlan
from visionforge.workflows.policy import validate_plan
from .planning_context import decision_context


class CodexPlanner:
    def __init__(self, timeout=180):
        self.timeout = timeout

    def plan(self, workflow, state):
        if state.stage != 'planning' or state.in_progress:
            raise ValueError('Planner requires an idle planning state')
        if not state.config.pool_path:
            raise ValueError('A candidate pool is required before planning refinement')
        gap = gap_summary(state, limit=20)
        # Only structured numeric evidence is passed, not names, paths or free text
        # originating from datasets. The planner has no direct workflow tools.
        classes = []
        for item in gap['weak_classes']:
            classes.append({key: item[key] for key in ('class_id', 'tp', 'fp', 'fn', 'ap50', 'precision', 'recall')
                            if key in item and (item[key] is None or type(item[key]) in (int, float))})
        request = {'round': state.round, 'max_rounds': state.config.max_rounds,
                   'max_epochs_per_round': state.config.max_epochs_per_round,
                   'max_mining_candidates': state.config.max_mining_candidates,
                   'max_augmented_images_per_round': state.config.max_augmented_images_per_round,
                   'num_weak_images': gap['num_weak_images'], 'weak_classes': classes,
                   'evidence': decision_context(workflow, state)}
        prompt = ('Produce one object-detection refinement plan as JSON matching the schema. '
                  'Use only the supplied numeric evidence. Pick valid weak class IDs, conservative mining and epoch '
                  'budgets, and appropriate augmentations. Do not invoke tools or read files. '
                  'Do not exceed any maximum. Data: ' + json.dumps(request, allow_nan=False))
        folder = workflow.manager.artifact_root / state.session_id / state.experiment_id / 'planner'
        folder.mkdir(parents=True, exist_ok=True)
        nonce = uuid.uuid4().hex
        evidence_path = folder / f'{nonce}_input.json'
        plan_path = folder / f'{nonce}_plan.json'
        evidence_path.write_text(json.dumps(request, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        # A clean temporary project and --ignore-user-config prevent the child
        # from loading project/global MCP servers or approval overrides.
        with tempfile.TemporaryDirectory(prefix='visionforge-planner-') as temp:
            schema = Path(temp) / 'schema.json'
            output = Path(temp) / 'output.json'
            output_schema = RefinementPlan.model_json_schema()
            output_schema['required'] = list(output_schema['properties'])
            for property_schema in output_schema['properties'].values():
                property_schema.pop('default', None)
            schema.write_text(json.dumps(output_schema), encoding='utf-8')
            command = ['codex', 'exec', '--ignore-user-config', '--ephemeral', '--skip-git-repo-check',
                       '--sandbox', 'read-only', '--cd', temp, '--output-schema', str(schema),
                       '--output-last-message', str(output), '-']
            model = os.environ.get('VISIONFORGE_PLANNER_MODEL')
            if model:
                command.extend(['--model', model])
            try:
                completed = subprocess.run(command, input=prompt, text=True, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.PIPE, timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('Codex planner timed out') from exc
            if completed.returncode != 0 or not output.is_file():
                # Do not store or expose CLI stderr: it may contain account details.
                raise RuntimeError(f'Codex planner failed (exit {completed.returncode}); check Codex authentication and model configuration')
            raw = output.read_text(encoding='utf-8')
        plan = RefinementPlan.model_validate_json(raw)
        validate_plan(state, plan)
        known = {item['class_id'] for item in classes if 'class_id' in item}
        if set(plan.target_class_ids) - known:
            raise ValueError('Planner selected a class outside the supplied weak-class evidence')
        plan_path.write_text(plan.model_dump_json(indent=2) + '\n', encoding='utf-8')
        workflow.manager.register_artifact(state.experiment_id, 'planner_input', evidence_path)
        workflow.manager.register_artifact(state.experiment_id, 'refinement_plan', plan_path,
                                           metadata={'planner': 'codex', 'round': state.round})
        return plan


def run_with_planner(workflow, workflow_id, planner):
    """Continue synchronously inside a job; no agent calls occur while training."""
    while True:
        state = workflow.get(workflow_id)
        if state.stage == 'planning':
            print(f'Workflow {workflow_id}: requesting Codex plan for round {state.round + 1}', flush=True)
            from .decisions import plan_and_submit
            state = plan_and_submit(workflow, state, planner)
            print(f'Workflow {workflow_id}: plan accepted', flush=True)
        if state.stage in ('awaiting_review', 'completed', 'budget_exhausted', 'failed', 'paused'):
            return state
        state = workflow.run_until_blocked(workflow_id)
        if state.stage != 'planning':
            return state
