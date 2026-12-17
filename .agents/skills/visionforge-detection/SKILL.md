---
name: visionforge-detection
description: Operate VisionForge object-detection DEFT workflows using its local MCP tools, including KPI checks, refinement planning, and human annotation review.
---

# VisionForge detection workflow

Use the `visionforge` MCP tools for persisted object-detection workflows. Provide the user's dataset, explicit objectives and resource limits to `create_workflow`; use `submit_job` for long-running steps and inspect job status when needed without frequent polling. `get_job_logs` returns bounded log tails. `cancel_job` requests termination and escalates if the worker does not stop; an interrupted workflow can require recovery. A finished job may stop at planning or review, not necessarily workflow completion. Use `get_workflow_context` after each stop. Workflow state and budget rules govern execution.

At `planning`, inspect `get_gap_report` and propose target class IDs, mining budget, augmentation and epochs grounded in the observed evidence and configured limits. The report's `weak_score` is the maximum absolute KPI deficit; absent-class false positives score 1.0. It is not `1 - F1`.

At `awaiting_review`, create a review template and present the selected candidates and path to the user. Only submit a review file after a human has actually inspected and supplied it. Do not infer approval from model predictions or populate fabricated reviewer identities.

At a terminal state, report the KPI, comparison limitations and verified checkpoint from `get_workflow_result`. Missing KPI and incomparable evaluations are not success. For interrupted execution, confirm the previous worker has actually stopped before calling `recover_workflow`; check history and artifacts before retrying. Do not silently rerun expensive or partially completed steps.

Configure the local MCP server as described in the project README. Run Codex from an environment containing VisionForge and the optional `agent`, `detection`, and (for mining) `mining` dependencies.
