# VisionForge

VisionForge is a work-in-progress computer vision platform for controlled object-detection experiments. It includes dataset loading, validation and export, YOLO11 and RT-DETR adapters, evaluation, gap analysis, data mining, reviewed refinement, experiment tracking and a DEFT workflow.

## Setup

Use Python 3.11 and install the optional dependencies needed by your workflow:

```bash
python -m pip install -e '.[agent,detection,mining]'
```

Model weights may be downloaded when a backend is first used. Datasets, checkpoints and generated artifacts are not stored in this repository.

## Codex and monitoring

From the project directory, register the local MCP server for Codex:

```bash
codex mcp add visionforge -- bash "$(pwd)/.codex/run-visionforge-mcp.sh"
```

Restart Codex and check `/mcp`. The project skill is `.agents/skills/visionforge-detection/SKILL.md`. Long operations can be submitted as background jobs and queried through the MCP job tools. For training-heavy synchronous calls, configure an appropriate `tool_timeout_sec` in your Codex configuration.

To observe VisionForge tool calls and workflow events in a separate terminal:

```bash
PYTHONNOUSERSITE=1 python -m visionforge.agent.monitor --workflow WORKFLOW_ID
```

Add `--job JOB_ID` to follow a particular job log, or `--once` for a snapshot. The monitor records only VisionForge MCP calls and workflow events; it cannot show model reasoning or calls to other tools. Tool telemetry omits raw arguments and responses. Events recorded before monitoring was added cannot be reconstructed.

## Workflow examples

`examples/demo_deft_workflow.py` exposes create, run, plan, review and result operations. The workflow uses the validation split for iteration, requires explicit annotation review, and does not automatically incorporate unreviewed data into training. Its local job manager currently targets Linux/WSL. Duplicate detection is heuristic, and potential improvements must be verified with controlled evaluation.
