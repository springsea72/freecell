"""Rank initial successors using frozen action and state-value scores."""

from dataclasses import dataclass
from math import isfinite

from dataset_builder import state_to_dict
from game_model import FreeCellGame, Move, Suit, symmetric_state_key
from learned_policy import state_value_scores_from_output
from learned_policy_eval import _rerank_adjustment
from opening_probe_search import OPENING_CANDIDATE_LIMIT
from policy_features import MOVE_FEATURE_SIZE, state_to_features


@dataclass(frozen=True)
class OpeningCandidate:
    index: int
    move: Move
    board: FreeCellGame
    symmetry_class: int
    value_rank: int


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


def opening_probe_candidates(board, value_bundle, scorer, torch):
    legal = board.generate_legal_moves()
    if not legal:
        return []
    children, groups, _, action, values = opening_class_ranks(board, legal, value_bundle, scorer, torch)
    first = fuse_classes(action, values)[0]["action_representative_index"]
    indices = [first]
    indices.extend(rep for group, (_, rep) in values.items() if group != groups[first - 1])
    return [OpeningCandidate(i, legal[i - 1], children[i - 1], groups[i - 1], values[groups[i - 1]][0])
            for i in indices[:OPENING_CANDIDATE_LIMIT]]


def state_dict_from_key(key):
    columns, free_cells, home = key

    def card(pair):
        suit, value = pair
        return {"suit": suit, "value": value}

    return {"columns": [list(map(card, col)) for col in columns],
            "free_cells": [None if cell is None else card(cell) for cell in free_cells],
            "home_cells": {suit.name: list(map(card, pile)) for suit, pile in zip(Suit, home, strict=True)}}


def score_pending_openings(nodes, value, torch):
    return score_opening_states([state_dict_from_key(node.state_key) for node in nodes or ()], value, torch)


def score_opening_states(states, value, torch):
    if not states:
        return []
    features = [state_to_features(state) + [0.0] * MOVE_FEATURE_SIZE for state in states]
    batch = torch.tensor(features, dtype=torch.float32, device=value.device)
    with torch.inference_mode():
        scores = state_value_scores_from_output(value.model(batch))
        if scores is None:
            raise ValueError("the frozen checkpoint did not return state values")
        values = scores.cpu().tolist()
    if len(values) != len(states) or not all(map(isfinite, values)):
        raise ValueError("the frozen checkpoint did not score every pending state")
    return values


def score_pending_openings_with_readout(nodes, value, torch, readout):
    return score_opening_states_with_readout([state_dict_from_key(node.state_key) for node in nodes or ()], value, torch, readout)


def score_opening_states_with_readout(states, value, torch, readout):
    if not states:
        return []
    features = [state_to_features(state) for state in states]
    batch = torch.tensor(features, dtype=torch.float32, device=value.device)
    with torch.inference_mode():
        encoded = value.model.state_encoder(batch)
        scores = torch.nn.functional.linear(encoded, *readout).flatten().cpu().tolist()
    if len(scores) != len(states) or not all(map(isfinite, scores)):
        raise ValueError("the opening readout did not score every pending state")
    return scores
