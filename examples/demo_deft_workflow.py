"""Run controlled DEFT steps and resume them using the same SQLite database.

Example config JSON: {"dataset_path":"datasets/coco128_vf/data.yaml",
"pool_path":"datasets/pool/data.yaml", "baseline_epochs":1,
"max_epochs_per_round":1, "max_rounds":1}.

Example objectives JSON: [{"metric":"map50","operator":">=","target":0.7}].
Plan and review files are explicit inputs; this tool never fabricates reviews.
"""

import argparse
import json
from pathlib import Path

from visionforge.core.experiments import ExperimentManager
from visionforge.workflows import DEFTWorkflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="artifacts/visionforge.db")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--name", required=True)
    create.add_argument("--config", required=True, help="Workflow config JSON file")
    create.add_argument("--objectives", required=True, help="KPI objectives JSON file")
    for name in ("advance", "run", "result", "retry"):
        command = commands.add_parser(name); command.add_argument("workflow_id")
    recover = commands.add_parser("recover"); recover.add_argument("workflow_id")
    recover.add_argument("--worker-stopped", action="store_true", required=True,
                         help="Confirm the previous worker is no longer running")
    plan = commands.add_parser("plan"); plan.add_argument("workflow_id"); plan.add_argument("--file", required=True)
    reviews = commands.add_parser("reviews"); reviews.add_argument("workflow_id"); reviews.add_argument("--file", required=True)
    template = commands.add_parser("review-template"); template.add_argument("workflow_id"); template.add_argument("--output", required=True)
    args = parser.parse_args()
    workflow = DEFTWorkflow(ExperimentManager(args.database))
    if args.command == "create":
        state = workflow.create(json.loads(Path(args.config).read_text(encoding="utf-8")), name=args.name,
                                objectives=json.loads(Path(args.objectives).read_text(encoding="utf-8")))
    elif args.command == "advance":
        state = workflow.advance(args.workflow_id)
    elif args.command == "run":
        state = workflow.run_until_blocked(args.workflow_id)
    elif args.command == "plan":
        state = workflow.submit_plan(args.workflow_id, json.loads(Path(args.file).read_text(encoding="utf-8")))
    elif args.command == "reviews":
        state = workflow.submit_reviews(args.workflow_id, args.file)
    elif args.command == "review-template":
        print(workflow.create_review_template(args.workflow_id, args.output)); return
    elif args.command == "retry":
        state = workflow.retry(args.workflow_id)
    elif args.command == "recover":
        state = workflow.recover_interrupted(args.workflow_id, worker_stopped=args.worker_stopped)
    else:
        print(workflow.result(args.workflow_id).model_dump_json(indent=2)); return
    print(state.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
