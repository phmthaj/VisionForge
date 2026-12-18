"""Explicit state transitions and resource limits."""

from .schemas import RefinementPlan

TERMINAL = frozenset({"completed", "budget_exhausted"})
TRANSITIONS = {
    "initialized": {"data_prepared"},
    "data_prepared": {"evaluating"},
    "evaluating": {"completed", "budget_exhausted", "analyzing_gaps", "paused"},
    "analyzing_gaps": {"planning"}, "planning": {"mining"},
    "mining": {"awaiting_review", "validating_candidates"},
    "validating_candidates": {"awaiting_review", "refining", "paused"}, "awaiting_review": {"refining"},
    "refining": {"initialized"},
}


def validate_transition(current, target):
    if target not in TRANSITIONS.get(current, set()):
        raise ValueError(f"Invalid workflow transition: {current} -> {target}")


def validate_plan(state, plan: RefinementPlan):
    if state.stage != "planning" or state.in_progress:
        raise ValueError("Refinement plans are accepted only in planning state")
    if state.round >= state.config.max_rounds:
        raise ValueError("No refinement rounds remain")
    if plan.epochs > state.config.max_epochs_per_round:
        raise ValueError("Plan epochs exceed budget")
    if plan.mining_budget > state.config.max_mining_candidates:
        raise ValueError("Plan mining budget exceeds limit")
    if plan.max_augmented_images > state.config.max_augmented_images_per_round:
        raise ValueError("Plan augmentation budget exceeds limit")
    if not state.config.pool_path:
        raise ValueError("A candidate pool is required for mining")
