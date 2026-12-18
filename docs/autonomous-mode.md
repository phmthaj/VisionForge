# Autonomous Mode design

Status: **partially implemented**. Manual, autonomous and hybrid review modes and model-agreement checks are available. This document records the broader design; the single-job Codex planner is also implemented; automatic restart after interruption, pseudo-labeling, total budgets and early stopping described below remain proposals.

## Goals and scope

Allow an explicitly opted-in workflow to use a trusted, already labeled candidate pool and advance through controlled refinement without a human reviewing every candidate. The system must record what it accepted, why, and which source data and policy produced the next dataset version.

Phase 1 covers labeled pools and deterministic checks. It does not generate pseudo-labels, assess annotation correctness semantically, or automatically resume Codex. An LLM may submit a plan, but a background worker cannot assume the LLM will be invoked again after a job ends. Later phases can add durable orchestration, pseudo-labeling, and VLM diagnostics as separate capabilities.

## Current behavior and constraints

- `WorkflowConfig` has no review-mode field. Existing workflows stop at `planning` and `awaiting_review` in `run_until_blocked`.
- The detached job worker executes one requested operation and exits. Job completion alone does not resume an agent or submit a new plan.
- Mining filters exact and heuristic near-duplicates against protected splits and other candidates. Refinement rechecks source image hashes and requires `AnnotationReview`, including a human reviewer. The manifest currently describes additions as reviewed copies.
- Round, per-round epoch, mining, augmentation and training-attempt limits already exist. KPI objectives and evaluation protocol are stored and evaluated independently. Comparability failure and unknown KPI pause the workflow.
- Result selection currently favors the current KPI-passing experiment when the workflow completes; otherwise it selects by the configured metric among comparable evaluations. This is not a general multi-objective best-checkpoint policy.

## Configuration and trust

Proposed, backward-compatible fields:

```yaml
review_mode: manual              # manual (default) | autonomous
trusted_labeled_pool: false      # explicit user assertion, not inferred
on_validation_failure: review    # review | reject
```

`autonomous` and `hybrid` refinement require a pool and explicit `trusted_labeled_pool: true`; reject invalid configurations before creating a session. A labeled flag or a high-quality-looking box alone is not evidence of trustworthy ground truth. Explain the assertion in the API and UI: automated structural checks cannot prove labels are correct or complete. A pool may contain unlabeled samples; they are never accepted as ground truth. Empty annotations require explicit background status in the source provenance; an empty list alone is insufficient. Existing configurations deserialize as `manual` with the same behavior as today.

Keep `review_mode` distinct from planning and orchestration: this flag controls candidate validation only. It does not promise a fully automatic optimization loop. Do not label a workflow as fully autonomous until an enabled planner and continuation mechanism have also been configured.

## State transitions

```mermaid
flowchart TD
    A[Gap analysis] --> P[Planning]
    P --> M[Mining]
    M -->|manual| H[Awaiting human review]
    M -->|autonomous| V[Automatic validation]
    V -->|accepted candidates| R[Refinement]
    V -->|needs review| H
    V -->|no usable candidates| S[Paused with reason]
    H --> R
    R --> T[Train and evaluate]
    T -->|KPI met| C[Completed]
    T -->|budget remains| A
    T -->|budget exhausted| B[Budget exhausted]
```

Add a persisted `validating_candidates` stage and `validation` run kind. On successful mining, choose `awaiting_review` for manual mode and `validating_candidates` for autonomous mode. A worker can execute validation, refinement, and subsequent training until it reaches another blocking state. Continue to stop at `planning` until a plan is provided; do not silently invent one. An empty selection pauses with an explicit reason instead of repeatedly mining the same pool.

For `on_validation_failure: review`, route uncertain or rejected candidates to human review before refinement. For `reject`, persist their reason and proceed with accepted candidates only; if none remain, pause. Validation infrastructure failures, changed input, unknown class mappings, or inconsistent provenance fail closed rather than accepting partial data. Define the exact transition and accepted candidate subset before calling refinement; no rejected candidate may enter the resulting dataset.

## Automatic validation and provenance

Validate the selected images, not merely the pool metadata:

1. Verify the pool identity, class IDs and names against the training dataset, and require `pool`/`unassigned` splits. Ensure every selected candidate still matches the mining record.
2. Confirm the source explicitly marks the image labeled; require an explicit trusted background declaration for zero-box images. Verify image readability, dimensions, annotation class membership and geometry; reject invalid, ambiguous, or unsupported annotations.
3. Check image content and annotation fingerprints against the snapshot used by mining. Re-run protected train/validation/test and within-pool duplicate checks at consumption time. Exact hashes are authoritative only for exact matches; perceptual matches remain heuristic and conservative.
4. Persist an immutable `auto_validation_report.json`: workflow/round, pool and dataset fingerprints, policy version and configuration, per-image image and annotation hashes, check results, accepted/rejected/review-required verdicts and reasons. Register it as an experiment artifact.
5. Verify the report hash, pool and dataset fingerprints again immediately before refinement. Copy only accepted candidates and bind the exact accepted annotations to their hashes. Fail if source content changes.

The current `AnnotationReview` requires a human `reviewer`; do **not** forge a human review or pass an automatic verdict through that field. Introduce a separate, typed `CandidateDecision`/provenance contract with explicit `source: human | automatic`, policy ID/version, and the appropriate human review or validation evidence. Update refinement and the manifest to record `auto_validated_copy` separately from `reviewed_copy`. Preserve verification and old review compatibility. A trusted background declaration needs a real source field and provenance; the current empty YOLO label file does not by itself establish this trust.

Validation establishes structural consistency and policy compliance, not annotation accuracy. The report must say so. Pseudo-labels, confidence thresholds, model agreement and augmentation consistency are deferred and must not be presented as ground truth.

## Planning and continuation

A complete unattended loop requires both a planner and a durable coordinator, in addition to autonomous validation:

- **Phase 1:** the agent or user submits each `RefinementPlan` at `planning`. `run_until_blocked` can continue automatically through validation after that plan is submitted. Codex can be closed while the current background job runs, but a later planning state still needs a caller.
- **Phase 2:** introduce a separately configured planner and persisted coordinator. A deterministic bounded planner may be a first implementation; an LLM planner requires an explicitly configured agent runtime and provider. A completed MCP job cannot itself wake a Codex CLI session. Do not rely on an undocumented callback or keep an untracked process running.
- Persist planner inputs (gap report ID/hash, objectives, remaining budget), proposed plan, planner version and policy decision. Validate every plan with `validate_plan`, including class membership, before advancing. Missing/invalid plans pause; repeated identical no-progress plans must not loop.
- Use durable job ownership and a lease or compare-and-swap transition, idempotency keys per workflow/round/stage, and recovery rules to prevent duplicate work after restart. A crashed training run is not automatically retried without checking the worker, budget and artifacts. Cancellation must stop future scheduling.

No new MCP tool is required for phase 1: `create_workflow`, `submit_refinement_plan`, `submit_job`, status, context and result tools can expose the new fields and states. Phase 2 may require explicit start/stop/status operations for a coordinator; do not add them until their lifecycle and recovery semantics exist. Monitor events and context should include mode, validation outcome, plan source, budget remaining, and stop reason without exposing raw private data unnecessarily.

## Limits and stopping

- Enforce existing maximum rounds, epochs per round, training attempts, mining and augmentation budgets in the workflow, including autonomous paths.
- Add an optional total training-attempt/epoch budget before claiming an unattended end-to-end loop. Count actual authorized attempts across retries and restarts; reserve budget atomically before starting. A wall-clock/GPU-cost budget needs separate measurement and is not implied by an epoch limit.
- Add configurable no-improvement early stopping: compare only compatible completed evaluation runs on a declared metric and direction; persist threshold and patience. Missing metrics or incomparable protocols pause rather than count as improvement or failure. Do not change KPI targets to force success.
- Keep and verify checkpoints and their lineage. Define best selection explicitly for multiple objectives before claiming that the global best satisfies all KPIs. A high single metric is not enough when other objectives fail or are unknown.
- Never use the test split for optimization, planning, mining queries, or early stopping. Keep validation membership and evaluation protocol stable and detect leakage against all protected splits. Repeated selection on validation can overfit; reserve a separate final test set for independent assessment.

## Verification and rollout

1. Preserve existing manual workflows and stored state. Test schema defaults and reject autonomous configuration without explicit trust.
2. Test labeled foreground, explicitly trusted background, unlabeled and malformed samples, class mismatches, image/annotation changes, duplicate and protected-split leakage, mixed verdicts and zero accepted candidates. Assert that no automatic action produces a human review record.
3. Exercise real mining → validation → refinement with a small labeled fixture; verify report, artifact hashes, dataset contents and provenance after reload. Check both failure policies and restart/CAS behavior. Test manual path unchanged.
4. Test budget exhaustion, cancellation, failed workers, unknown KPI, changed evaluation protocol, early stopping and checkpoint selection. Use a deterministic fake trainer for state-machine tests; perform a separate small real training smoke test before claiming end-to-end support.
5. Update MCP schema/context, CLI and skill documentation only when implemented. Add unattended orchestration and pseudo-labeling in later, independently testable changes.
