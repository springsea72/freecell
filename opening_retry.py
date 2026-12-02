"""Spend one shared budget retrying the selected and fused opening moves."""

from dataclasses import dataclass

from game_model import Move
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from solver import SolveResult, solve


SPLIT_RETRY_SHARES = (700, 550)
RESUME_SELECTED = "resume_selected"
RESTART_FUSION = "restart_fusion"


@dataclass(frozen=True)
class OpeningRetryStage:
    method: str
    move: Move
    node_limit: int
    additional_nodes: int
    expanded_nodes: int
    result: SolveResult


def split_opening_retry(branch, fused_choice, *, shares=SPLIT_RETRY_SHARES):
    """Retry a failed model branch from its actual pause and then the fused move."""
    if branch.result.solved or branch.result.reason == "cancelled":
        return ()
    selected_share, fused_share = shares
    if selected_share <= 0 or fused_share <= 0 or selected_share + fused_share != FALLBACK_NODES:
        raise ValueError("the split must allocate exactly the additional opening budget")

    stages = []
    if branch.continuation is not None:
        same_opening = fused_choice is None or branch.opening_move == fused_choice[0]
        allocated = FALLBACK_NODES if same_opening else selected_share
        limit = branch.selected_limit + allocated
        result = branch.continuation.resume(limit, on_pause=None)
        stages.append(OpeningRetryStage(RESUME_SELECTED, branch.opening_move, limit, allocated,
                                        result.expanded_nodes - branch.result.expanded_nodes, result))
        if same_opening or result.solved:
            return tuple(stages)

    if fused_choice is not None:
        move, child = fused_choice
        limit = fused_share if stages else FALLBACK_NODES
        result = solve(child, limit, INITIAL_DEPTH - 1, collapse_symmetries=True)
        stages.append(OpeningRetryStage(RESTART_FUSION, move, limit, limit, result.expanded_nodes, result))
    return tuple(stages)
