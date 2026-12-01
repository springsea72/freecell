"""Rank initial successors using frozen action and state-value scores."""

from math import isfinite

from dataset_builder import state_to_dict
from game_model import symmetric_state_key
from learned_policy import state_value_scores_from_output
from learned_policy_eval import _rerank_adjustment
from policy_features import MOVE_FEATURE_SIZE, state_to_features


def opening_children(board, legal):
    children = [board.clone() for _ in legal]
    for child, move in zip(children, legal, strict=True):
        if not child.apply_move(move):
            raise ValueError("generated opening move is illegal")
    return children


def successor_values(children, bundle, torch):
    inputs = torch.tensor(
        [state_to_features(state_to_dict(child)) + [0.0] * MOVE_FEATURE_SIZE for child in children],
        dtype=torch.float32, device=bundle.device,
    )
    with torch.inference_mode():
        scores = state_value_scores_from_output(bundle.model(inputs))
        if scores is None:
            raise ValueError("checkpoint does not produce state values")
        values = scores.cpu().tolist()
    if len(values) != len(children) or any(not isfinite(value) for value in values):
        raise ValueError("checkpoint returned invalid successor state values")
    return values


def rank_classes(scores, groups):
    ordered = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    representatives = {}
    for index in ordered:
        representatives.setdefault(groups[index], index + 1)
    return {group: (rank, index) for rank, (group, index) in enumerate(representatives.items(), 1)}


def fuse_classes(action, value):
    if action.keys() != value.keys():
        raise ValueError("both rankings must contain the same opening classes")
    groups = sorted(action, key=lambda group: (action[group][0] + value[group][0], action[group][0]))
    return [{"symmetry_class": group, "action_rank": action[group][0], "value_rank": value[group][0],
             "action_representative_index": action[group][1], "value_representative_index": value[group][1]}
            for group in groups]


def opening_class_ranks(board, legal, value_bundle, scorer, torch):
    children = opening_children(board, legal)
    classes = {}
    groups = [classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1) for child in children]
    raw = scorer(board, legal, state_key=board.state_key())
    if [move for move, _ in raw] != legal or any(not isfinite(score) for _, score in raw):
        raise ValueError("action scorer returned invalid opening scores")
    heuristic = [_rerank_adjustment(board, move) for move in legal]
    action = [score + bonus for (_, score), bonus in zip(raw, heuristic, strict=True)]
    value = successor_values(children, value_bundle, torch)
    return children, groups, heuristic, rank_classes(action, groups), rank_classes(value, groups)


def first_fused_opening(board, value_bundle, scorer, torch):
    legal = board.generate_legal_moves()
    if not legal:
        return None
    children, _, _, action, value = opening_class_ranks(board, legal, value_bundle, scorer, torch)
    index = fuse_classes(action, value)[0]["action_representative_index"] - 1
    return legal[index], children[index]
