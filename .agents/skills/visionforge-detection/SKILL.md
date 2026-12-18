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

Before creating a workflow, if the user has not specified a review mode, ask them to choose using the client's interactive question/selection interface when available (otherwise ask in chat): manual (human reviews all mined candidates), hybrid (human reviews uncertain candidates), or autonomous (uncertain candidates are rejected). Do not choose on the user's behalf. Explain that hybrid/autonomous require an explicitly trusted labeled pool, compare the pool annotations with model predictions, and cannot prove annotation correctness. An unlabeled or uncertain image is never auto-approved. Set `review_mode` and `trusted_labeled_pool` explicitly from the user's answer; do not infer trust. Baseline-only jobs with zero refinement rounds do not consume a pool. Hybrid review templates contain only uncertain candidates; users must still supply real human reviews. A job stops at planning even in these modes; Codex must submit the next plan and job. No tool call automatically wakes a closed Codex session.

If the user explicitly requests automatic continuation between rounds, submit one background job with `operation="run_with_planner"`. The worker calls a separate bounded Codex planner only at `planning`, validates its plan against workflow budgets, and then continues the workflow without status polling. Return the job and workflow IDs. It still stops for `awaiting_review`, failures, unknown KPI, and terminal states; after a human supplies reviews and they are submitted, start another `run_with_planner` job to continue. Do not claim it resumes a closed Codex chat or automatically recovers interrupted workers. Earlier instructions about the workflow stopping at planning apply to `run_until_blocked`, not `run_with_planner`.
