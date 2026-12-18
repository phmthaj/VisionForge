# VisionForge

VisionForge is a work-in-progress computer vision platform for controlled object detection experiments. It includes dataset services, YOLO and RT-DETR adapters, evaluation, gap analysis, data mining, human-reviewed refinement, experiment management, and a DEFT workflow.

## 1. Set up the environment

The instructions below use Linux or WSL, Python 3.11, and an installed and authenticated Codex CLI. Background jobs currently target Linux/WSL. Run commands from the project directory:

```bash
cd /path/to/VisionForge
python -m pip install -e '.[agent,detection,mining]'
```

Use a separate Python environment and install a PyTorch build compatible with your GPU and CUDA version if you want to train on a GPU. Check whether PyTorch can see your GPU:

```bash
python -c 'import torch; print("CUDA:", torch.cuda.is_available()); print("GPUs:", torch.cuda.device_count())'
```

Model weights may need to be downloaded on first use. Datasets, checkpoints, and generated artifacts are not included in the repository. Make sure you have enough disk space for exported datasets and training results.

## 2. Prepare a dataset

You can place your dataset anywhere the machine running the MCP server can read it. To get started, create `datasets/my_dataset/` in the project. Example YOLO dataset:

```text
datasets/my_dataset/
├── data.yaml
├── images/
│   ├── train/
│   │   ├── image001.jpg
│   │   └── image002.jpg
│   └── val/
│       └── image003.jpg
└── labels/
    ├── train/
    │   ├── image001.txt
    │   └── image002.txt
    └── val/
        └── image003.txt
```

Each image needs a matching `.txt` file. Each line is `class_id x_center y_center width height`, with coordinates and dimensions normalized to the range 0–1. Class IDs start at 0 and must match `names`. An image confirmed to contain no objects needs an empty label file; the loader reports missing label files as errors by default. Do not assume an unlabeled image is a background image.

Example `datasets/my_dataset/data.yaml`:

```yaml
format: yolo
dataset_id: my_dataset_v1
path: .
train: images/train
val: images/val
names:
  0: person
  1: car
```

VisionForge requires `format: yolo` to select the loader. `path: .` points to the directory containing `data.yaml`; `train` and `val` are relative to the dataset root. The workflow requires both `train` and `val` splits. Create independent splits before training. On WSL, use Linux paths such as `/mnt/c/Users/.../datasets/my_dataset/data.yaml` in prompts, rather than Windows paths such as `C:\Users\...`.

You can check the loader and dataset before opening Codex:

```bash
python - <<'PY'
from visionforge.tasks.object_detection.data import load_dataset, validate_dataset

dataset = load_dataset('datasets/my_dataset/data.yaml')
print('Dataset:', dataset.dataset_id)
print('Train:', len(dataset.get_split('train')), 'Val:', len(dataset.get_split('val')))
print('Validation:', validate_dataset(dataset).to_summary())
PY
```

VisionForge also has loaders for other formats; see `examples/demo_all_loaders.py` for configuration examples. If you already have a VisionForge canonical dataset JSON, the workflow can accept its path. Do not pass an ordinary COCO JSON file directly as canonical JSON. A candidate pool is not required for a baseline run.

## 3. Connect Codex CLI to VisionForge

From the project root, using the Python environment with dependencies installed:

```bash
codex mcp add visionforge -- bash "$(pwd)/.codex/run-visionforge-mcp.sh"
codex mcp get visionforge
codex
```

The first command only needs to be run once for your Codex configuration; update the MCP path if you move the project. In Codex, check `/mcp` to confirm that the `visionforge` server is connected. Start Codex from the project directory to use the [.agents/skills/visionforge-detection/SKILL.md](.agents/skills/visionforge-detection/SKILL.md) skill. If you change MCP server code, restart Codex to load it.

The MCP script uses the current Python environment if it has the dependencies; otherwise, it tries a micromamba environment named `visionforge`. If the server does not start, check your environment and repeat the installation in step 1. If Codex reports that a model is unavailable to your account, select an available model in Codex and try again; this is a Codex configuration issue, not a dataset error.

## Prepare a dataset for a workflow

The `submit_dataset_preparation` MCP tool starts a background job that validates the source dataset and creates reproducible canonical dataset and candidate-pool files under `artifacts/prepared_datasets/`. It keeps the validation and test splits, groups byte-identical training images into the same partition, preserves training class coverage, and records a manifest and validation report. It does not copy images or modify the source; original images must remain available and unchanged. Visual near-duplicates may still cross partitions. A dataset directory must contain exactly one YAML; alternatively pass the YAML path. YOLO YAML without `format` is recognized when it contains `names`, `train`, and `val`.

Ask Codex to prepare the dataset using `submit_dataset_preparation`, specify `pool_fraction` (for example, 0.2) and `seed`, and then use its returned `dataset_path` and `pool_path` in `create_workflow`. Set `pool_fraction` to 0 for a baseline without a pool. Use `wait_for_job` or `get_job_status` and `get_job_result` to inspect the background job. The older `prepare_dataset` tool remains available synchronously. Do not use this split as proof that annotations are trustworthy: autonomous and hybrid modes still require an explicit trust decision.

For unattended execution, `submit_experiment` combines preparation, workflow creation and `run_with_planner` in one background job. Provide `preparation`, a name, workflow configuration and KPI objectives. The returned job ID is available immediately; the workflow ID appears in job status after preparation. Human-review states, errors and cancellation still stop the job. `get_system_capabilities` reports available GPUs and registered models; `submit_dataset_inspection` runs validation and statistics as a job. `export_workflow_report` creates a managed JSON report, while `compare_experiments` checks compatibility between evaluation runs.

## 4. Example prompt: run a baseline

Replace the dataset path with your actual path, then paste this into Codex:

```text
Use $visionforge-detection and VisionForge MCP to run an object detection smoke test:
- Dataset: /path/to/VisionForge/datasets/my_dataset/data.yaml
- Model: yolo11n, family yolo.
- KPI: map50 >= 0.70.
- Run only a 1-epoch baseline; set max_rounds = 0 and max_epochs_per_round = 1.
- Use GPU cuda:0 if available; if there is no GPU, tell me before training.
- Create the workflow and submit run_until_blocked as a background job using submit_job.
- Return the workflow_id and job_id without polling continuously.
- When the job finishes, report the official KPI, status, and checkpoint if available.
```

This is a smoke test and does not guarantee that the KPI will be met. You can request the `rtdetr` family with a registered model, but RT-DETR training still needs real-world verification in your environment. Once you have the IDs, you can ask Codex:

```text
Check the status and recent logs for job JOB_ID in workflow WORKFLOW_ID.
If it has finished, report the official KPI, checkpoint, and reason it stopped.
```

## 5. Monitor progress

Open a second terminal in the project directory, activate the same Python environment, and replace the ID:

```bash
PYTHONNOUSERSITE=1 python -m visionforge.agent.monitor --workflow WORKFLOW_ID
```

Add `--job JOB_ID` to follow a specific job, or `--once` for a single snapshot. Pressing `Ctrl+C` stops the monitor, not the job. The monitor shows workflow events, job logs, and VisionForge MCP tool calls; it does not show the LLM's internal reasoning or calls to other tools. Telemetry does not store raw tool arguments or responses. Events from before telemetry was added cannot be recovered.

By default, state is stored in `artifacts/visionforge.db`; exported datasets, checkpoints, and reports are stored under `artifacts/`. These files are not committed to GitHub. If you change the MCP database with the `VISIONFORGE_DB` environment variable, pass the same path to the monitor using `--database /path/to/visionforge.db`.

## 6. Review modes

Before creating a workflow, Codex should ask you to select a mode if you have not specified one. It can use its interactive question interface when available:

- **manual** (default for existing API clients): a person reviews every selected candidate.
- **hybrid**: with an explicitly trusted labeled pool, structurally valid trusted labels are accepted; unlabeled or ambiguous images require human review.
- **autonomous**: applies the same check but rejects unlabeled or ambiguous candidates. If none are accepted, the workflow pauses.

For hybrid or autonomous refinement, explicitly set `review_mode` and `trusted_labeled_pool: true` when you trust the pool's existing annotations. VisionForge verifies candidate provenance, class mappings, geometry and duplicate/leakage checks without asking the trainee model to approve ground truth. Unlabeled candidates and unconfirmed empty annotations are not automatically accepted. Co-DETR pseudo-labeling for unlabeled pools is not yet implemented. Reports and manifests distinguish automatic decisions from human reviews.

Candidate review mode and job operation are separate settings. To automatically continue between rounds, ask Codex to submit `run_with_planner` as the background job operation. The worker runs training and evaluation without an LLM waiting or polling, then starts a separate, bounded Codex CLI turn only at `planning`. It validates the returned plan against the existing workflow limits and continues. The job stops at human review, failure, unknown KPI, or a terminal state. After a human review is submitted, start another `run_with_planner` job to continue. This does not resume the original Codex conversation.

The planner uses a clean temporary directory, a read-only sandbox, no project or user MCP configuration, and a structured output schema. It needs an authenticated Codex CLI and an available model. Set `VISIONFORGE_PLANNER_MODEL` in the MCP server environment only if the default model is unavailable. One Codex call per planning step consumes tokens; no LLM calls are needed while waiting for training. Planner input and validated plans are recorded as experiment artifacts. If the job or machine stops unexpectedly, inspect status and recover explicitly; automatic restart is not implemented.

Example additional instruction for Codex:

```text
After creating the workflow, submit a run_with_planner background job.
Continue automatically through refinement rounds within the configured budgets.
Stop for human review or errors and return the workflow ID and job ID.
Do not poll continuously.
```

## 7. Refinement and additional data

To run an improvement round after the baseline, prepare a separate candidate pool, for example:

```text
datasets/my_pool/
├── data.yaml
└── images/pool/
```

Example `datasets/my_pool/data.yaml`:

```yaml
format: yolo
dataset_id: candidate_pool_v1
path: .
pool: images/pool
names:
  0: person
  1: car
```

The class names and IDs must match the original dataset. The pool may contain images without labels; a person must still inspect and annotate or review them before they are added to training. The current workflow requires `pool_path` for a refinement plan; a baseline with `max_rounds = 0` does not need a pool.

Example prompt:

```text
Use $visionforge-detection to create a workflow with the dataset
/path/to/VisionForge/datasets/my_dataset/data.yaml and candidate pool
/path/to/VisionForge/datasets/my_pool/data.yaml.
Use manual review mode, yolo11n, KPI map50 >= 0.70, a 1-epoch baseline, at most one refinement
round, and at most 2 epochs per round. Run it in the background with submit_job.
At planning, analyze the gap report and propose a plan within the budget.
When review is needed, create a template and wait for me to inspect the
annotations; do not approve them yourself.
```

A background job can finish while the workflow is stopped at `planning` or `awaiting_review`. After the user inspects the annotations and supplies a review file, Codex can submit the review and continue the workflow. Improvement rounds use the validation split; comparisons require compatible evaluation protocols.

## 8. Python examples and tests

`examples/demo_deft_workflow.py` provides commands to create, run, plan, review, and inspect a workflow. To run the test suite:

```bash
python -m pip install -e '.[agent,detection,mining,dev]'
python -m pytest -q
```

## Event-driven workflow runner (experimental)

For an existing idle workflow, `start_event_runner` starts a detached runner that consumes durable workflow/job events. It schedules deterministic steps and invokes the Codex planner only at `planning`; `list_orchestration_events` shows delivery status. The runner stops for human review, terminal workflow states, job failure or cancellation. It uses local SQLite polling internally, without LLM polling.

The runner is opt-in and independent of the existing `submit_experiment`/`run_with_planner` path. Do not run both for the same workflow. `max_agent_calls` bounds persisted planner attempts across both execution paths (default: 20); failed attempts also count. Planner input includes bounded evaluation history, numeric training summaries and remaining budgets. Expired event leases, planner failures or ambiguous worker states require manual reconciliation; there is no automatic reboot recovery or automatic notification to a closed Codex session. Restarting a runner or retrying work must follow inspection of the job and event history.


## Resume an existing workflow

Call `resume_workflow` with exactly one `workflow_id` or its latest `run_id`. The tool checks active workers and stored state before preparing the next step. It can recover an interrupted operation only when job process reconciliation confirms that the worker stopped. Training retries obey the original attempt budget; optimizer-state or mid-epoch resume is not implied. Historical runs cannot rewind a later experiment.

A workflow paused because all candidates failed the former validation policy can resume at candidate validation after verifying the existing checkpoint, dataset, registered mining result, report and candidate fingerprints. Old reports remain registered artifacts. The response includes `status` and `next_action`; follow it to start the event runner or supply human reviews. Unresolved failed/expired events return `needs_reconciliation` rather than silently starting another job.
