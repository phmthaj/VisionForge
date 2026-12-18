# Event-driven agent orchestration

Status: **partially implemented (experimental)**. Workflow/job outbox events, an opt-in single-workflow runner, decision reservations, a bounded agent-call count, and terminal reports are implemented. Automatic reboot recovery, automated reconciliation, notifications, and migration of the existing `submit_experiment` path remain future work. The rest of this document describes the target design, not a guarantee that every item is implemented.

## Goal and current behavior

VisionForge should execute deterministic work without an LLM waiting or repeatedly checking status. Invoke an agent only when a recorded decision requires reasoning; a monitor may observe progress independently without invoking an LLM.

The current `submit_experiment` starts one detached `prepare_and_run` worker. The worker prepares data, creates a workflow and calls `run_with_planner`; that loop invokes a separate ephemeral `codex exec` only when it reaches `planning`. Training and evaluation do not themselves require an LLM call. The interactive Codex session can nevertheless keep checking job status or running shell commands: the worker cannot control that session's behavior. `wait_for_job` uses local polling; it does not deliver an event to Codex. Workflow transitions are persisted in `workflow_events`, but there is no durable event consumer, event delivery acknowledgement or restartable runner. An interrupted worker is not automatically resumed.

## Proposed architecture

```mermaid
flowchart LR
    U[User / Codex] -->|submit intent| A[Application API]
    A --> S[(SQLite state and outbox)]
    S --> R[Durable runner]
    R -->|execute deterministic step| W[Job worker]
    W -->|transactional state and event| S
    R -->|only decision required| P[Codex planner]
    P -->|structured decision| R
    R -->|manual or hybrid review| H[Human review]
    R -->|terminal| G[Managed report]
    M[Monitor] -. read only .-> S
```

The CLI conversation submits the intent and returns the job/run ID. The runner owns continuation independently; the interactive agent does not poll or remain active. A running monitor may use low-cost local polling of SQLite; this is an implementation detail and consumes no LLM tokens. A separate `codex exec` invocation at a decision point is a new, bounded agent turn, not a guaranteed resume or notification of the original interactive session. MCP and SQLite alone do not wake that session.

## Event contract and routing

Each durable event has `event_id`, `type`, `schema_version`, `created_at`, `workflow_id` or preparation ID, `job_id` when known, workflow revision, round, correlation/causation IDs, and a small payload containing identifiers or artifact references. Do not put raw prompts or image data in the event. Store artifacts separately and validate/hash them before use.

| Event | Deterministic handler | Call agent? |
| --- | --- | --- |
| `DatasetPrepared` | Verify result; create workflow from pre-approved configuration | No, if complete; otherwise create a decision request |
| `TrainingCompleted` | Schedule evaluation | No |
| `EvaluationCompleted` | Check metrics, comparability, KPI and budgets | No |
| `PlanningRequired` | Create one bounded planning request with gap evidence | Yes |
| `ReviewRequired` | Pause and expose review template | No; await a human |
| `ReviewSubmitted` | Verify review and continue | No |
| `WorkflowCompleted` / `BudgetExhausted` | Produce and register report | No |
| `JobFailed` / `JobInterrupted` | Apply explicit recovery policy or pause | No by default |

Unknown KPI, incomparable evaluations, empty candidate sets and invalid agent decisions pause with evidence. Never change KPI targets, infer human approval, or use test data for optimization. Human review and resource policy remain independent of the event mechanism.

## Persistence, delivery and execution

1. Add an `orchestration_events` outbox and consumer/decision records in SQLite. In the **same transaction** that commits a state transition or terminal job status, insert the corresponding event. Existing `workflow_events` provide history but do not yet cover job completion or delivery state; avoid treating them as a complete queue.
2. A single runner claims pending events using an atomic transaction, a lease owner and expiry. Keep an attempt counter, availability time and bounded backoff. On restart reclaim expired leases. A bounded local wait/poll is acceptable when idle; do not present it as a push notification or an LLM invocation.
3. Assume at-least-once delivery, not exactly-once external execution. Use a unique decision key `(workflow_id, revision, decision_type)` and idempotency keys for scheduled work. Re-read current state and revision before acting. A duplicate or stale event is acknowledged without creating a second job.
4. Atomically record the accepted decision, mark the request resolved and move workflow state with compare-and-swap. Validate schema, candidate classes, KPI constraints and budgets again. Persist evidence version, planner model/config, attempt, decision and artifact hashes. A timeout or invalid answer does not silently retry without limit.
5. Training is an external side effect and cannot be made exactly once by SQLite alone. Claim the run and record process identity before launch, reconcile the job and its process group after restart, and never start another run while a prior process might still exist. If crash timing leaves completion ambiguous, pause for reconciliation rather than duplicate training.
6. Cancellation records durable intent before signalling the verified process group. The runner must suppress new scheduling and planner calls after cancellation. Human-review input must be bound to the exact candidate/image hashes and workflow revision.

## Agent budget and context

Persist `max_agent_calls`, used/reserved calls, timeout and optional per-decision retry limit per workflow. Reserve a call atomically before starting Codex; count failed and timed-out attempts, including a crash after reservation. Set a hard cap on payload size and include only bounded gap summary, prior decision, remaining budgets and objective constraints. The planner cannot directly change workflow state or run arbitrary VisionForge tools; it returns a typed decision that policy validates. Record failures without dumping secrets or entire conversations.

There is no reliable token reduction percentage until measured. Record call counts, durations and provider token usage only where available; missing usage stays unknown.

## Recovery and lifecycle

Runner startup reconciles leases, job statuses and workflow revisions before consuming new work. Do not auto-retry ambiguous training or bypass existing attempt budgets. For deterministic preparation, retry only when output ownership and idempotency are established. Report creation should be idempotent. Repeated failures enter a visible paused/dead-letter state with a reason and explicit retry path.

A standalone runner needs an explicit local lifecycle (start, inspect, stop) and must not be silently installed as a system service. A process started only from an MCP server cannot guarantee availability after that process or the machine exits. Restart after reboot requires an explicitly configured service; otherwise expose that the runner is offline and allow manual restart. The first release need not assume Kafka, Redis, a webhook, or OS notification support.

## User experience and boundaries

- The initial agent collects dataset, trust, KPI, review mode and budgets, then submits one intent and yields. Skills can recommend no polling, but cannot force an external Codex client to stop reasoning; runtime orchestration and client behavior must be tested separately.
- Expose `submit_experiment`, orchestration status, event history and cancellation via MCP. For review, expose a pending-review state and let the user supply the reviewed artifact. A report can be retrieved after completion; no claim of automatic delivery to a closed chat.
- Monitoring displays persisted state and measured progress. Unknown progress stays unknown. UI notifications require a separately implemented and configured delivery channel.

## Implementation and acceptance

1. Introduce a versioned outbox in the same database and transactional state/event writes; maintain backward compatibility for existing workflows and jobs.
2. Implement single-runner leases, deduplication, stale revision handling, job reconciliation and cancellation before adding planner invocation.
3. Connect deterministic handlers and bounded Codex planning; migrate the existing `run_with_planner` flow without launching two coordinators for the same workflow. Keep the old path until migration is tested.
4. Add automatic terminal report generation, inspection APIs and clear offline/recovery states. Project management remains optional and separate.
5. Test duplicate events, runner crashes at each transaction boundary, expired leases, stale decisions, cancellation races, job process identity loss, planner timeout/invalid output, human review, KPI uncertainty and report idempotency. A no-shell MCP-only integration test should demonstrate no repeated LLM calls during training. Separately test a small real training workflow and Codex CLI authentication; do not infer unattended reliability from mocked tests alone.
