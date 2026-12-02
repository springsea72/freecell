"""Spend an additional budget on the retained original queue or opening moves."""

from dataclasses import dataclass

from game_model import Move
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, pending_near_peak_home, tail_peak_improved
from solver import SolveResult, solve


SPLIT_RETRY_SHARES = (700, 550)
RESUME_SELECTED = "resume_selected"
RESTART_FUSION = "restart_fusion"
EXTENDED_INITIAL_QUEUE_NODES = FIRST_STAGE_NODES + 2 * FALLBACK_NODES
ORIGINAL_QUEUE_PROGRESS_WINDOW = 2000


def extend_original_queue(routed, *, cancel_requested=None):
    """Resume the original queue after it reaches the two-stage limit."""
    if routed.route == "continuation" and routed.result.reason == "max_nodes_exceeded" and routed.continuation is not None:
        return routed.continuation.resume(EXTENDED_INITIAL_QUEUE_NODES, cancel_requested=cancel_requested, on_pause=None)
    return None


@dataclass(frozen=True)
class OriginalQueueProgress:
    peak_foundation_cards: int | None
    expansions_since_peak: int | None
    recent_peak: bool
    pending_near_peak_home: bool

    @property
    def should_extend(self):
        return self.recent_peak or self.pending_near_peak_home


def original_queue_progress(pause, stats):
    peak, peak_step = stats.peak_cards, stats.first_peak_expansion
    return OriginalQueueProgress(
        peak, None if peak_step is None else pause.expanded_nodes - peak_step,
        tail_peak_improved(peak, peak_step, pause.expanded_nodes, tail_expansions=ORIGINAL_QUEUE_PROGRESS_WINDOW),
        pending_near_peak_home(pause, peak),
    )


@dataclass(frozen=True)
class OpeningRetryStage:
    method: str
    move: Move
    node_limit: int
    additional_nodes: int
    expanded_nodes: int
    result: SolveResult


def split_opening_retry(branch, fused_choice, *, shares=SPLIT_RETRY_SHARES, cancel_requested=None, on_stage=None):
    """Retry a failed model branch from its actual pause and then the fused move."""
    return _retry_opening(branch, fused_choice, shares=shares, try_fusion_after_selected=True,
                          cancel_requested=cancel_requested, on_stage=on_stage)


def resume_selected_opening_retry(branch, fused_choice, *, cancel_requested=None, on_stage=None):
    """Resume the selected queue with 700 nodes or reuse the full budget for the same opening."""
    return _retry_opening(branch, fused_choice, shares=SPLIT_RETRY_SHARES, try_fusion_after_selected=False,
                          cancel_requested=cancel_requested, on_stage=on_stage)


def _retry_opening(branch, fused_choice, *, shares, try_fusion_after_selected, cancel_requested, on_stage):
    if branch.result.solved or branch.result.reason == "cancelled" or (cancel_requested is not None and cancel_requested()):
        return ()
    selected_share, fused_share = shares
    if selected_share <= 0 or fused_share <= 0 or selected_share + fused_share != FALLBACK_NODES:
        raise ValueError("the split must allocate exactly the additional opening budget")

    stages = []
    if branch.continuation is not None:
        same_opening = fused_choice is None or branch.opening_move == fused_choice[0]
        allocated = FALLBACK_NODES if same_opening else selected_share
        limit = branch.selected_limit + allocated
        if on_stage is not None:
            on_stage(RESUME_SELECTED, limit, allocated)
        result = branch.continuation.resume(limit, on_pause=None, cancel_requested=cancel_requested)
        stages.append(OpeningRetryStage(RESUME_SELECTED, branch.opening_move, limit, allocated,
                                        result.expanded_nodes - branch.result.expanded_nodes, result))
        if not try_fusion_after_selected or same_opening or result.solved or result.reason == "cancelled":
            return tuple(stages)

    if fused_choice is not None and (cancel_requested is None or not cancel_requested()):
        move, child = fused_choice
        limit = fused_share if stages else FALLBACK_NODES
        if on_stage is not None:
            on_stage(RESTART_FUSION, limit, limit)
        result = solve(child, limit, INITIAL_DEPTH - 1, collapse_symmetries=True, cancel_requested=cancel_requested)
        stages.append(OpeningRetryStage(RESTART_FUSION, move, limit, limit, result.expanded_nodes, result))
    return tuple(stages)
