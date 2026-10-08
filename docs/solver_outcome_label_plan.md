# Solver Outcome Label Plan

This document freezes the minimum data contract for the next learned-policy data target. It is a design note only: no collection code, training code, model changes, or experiments are introduced in this step.

## Background

- The current best direct-play learned-policy result remains `experiments/5_19_bad_w010_n1_h128_b4_e5_s50`: 1 win out of 50 seeds, average home cards 5.44, and seed 32 won in 155 steps.
- The 5.46 solver winning-path sibling preference experiment did not improve direct play. It reached 0 wins out of 50 seeds, average home cards 5.08, and lost seed 32 quickly.
- 5.54 的保守 outcome comparison 初步实验仍未超过 5.19：direct play 为 0/50，平均归堆牌数为 5.14。
- Continuing to add more winning-path sibling comparison data is unlikely to fix the core issue by itself.
- The next dataset should describe downstream search outcome and state/action value, not only whether an action resembles a move on one winning path.

## Label Goals

Each label should be generated from solver search-tree evidence under a fixed budget. Labels are scoped to a specific parent state and one legal child action.

- `child_eventual_solution`: boolean or null. True when the child subtree is proven to reach a solution within the recorded search, false when proven not to, and null when unresolved.
- `child_distance_to_solution`: integer or null. Distance from the child to the known solution path, measured in moves or search depth. Use null when the child cannot be matched to a solution path.
- `child_dead_end`: boolean. True when the child reaches an observed terminal state with no legal moves and no win.
- `child_duplicate_or_loop_risk`: number or enum. Indicates whether the child directly duplicates an already seen state, re-enters a recently seen state, or belongs to a duplicate-heavy branch.
- `child_min_remaining_solution_steps`: integer or null. Minimum remaining moves from the child to victory when known from a solved subtree.
- `child_search_status`: enum. One of `solution`, `dead_end`, `duplicate`, `depth_limited`, `node_limited`, or `unresolved`.
- `state_value`: float or null. Normalized value for the current state, for example `1 - min_remaining_steps / max_depth`. Use null when there is no defensible proof of remaining distance or solvability.

`unresolved` is not a negative label. It means the selected solver budget did not prove enough about the child.

## JSONL Data Contract

Outcome rows should be JSONL. One row represents one legal action considered from one solver-expanded state.

```json
{
  "version": 1,
  "source": "solver_search_outcome",
  "seed": 1,
  "state": {
    "columns": [],
    "free_cells": [],
    "home_cells": {}
  },
  "state_key": [],
  "legal_moves": [],
  "action": {
    "move_type": "COL_TO_COL",
    "from_idx": 0,
    "to_idx": 1,
    "count": 1
  },
  "action_index": 0,
  "labels": {
    "child_eventual_solution": true,
    "child_distance_to_solution": 12,
    "child_dead_end": false,
    "child_duplicate_or_loop_risk": "none",
    "child_min_remaining_solution_steps": 12,
    "child_search_status": "solution",
    "state_value": 0.94
  },
  "solver_context": {
    "parent_node_id": 10,
    "child_node_id": 42,
    "parent_depth": 5,
    "child_depth": 6,
    "expanded": true,
    "duplicate": false,
    "applied": true
  },
  "search_budget": {
    "max_nodes": 5000,
    "max_depth": 200,
    "nodes_explored": 133,
    "budget_exhausted": false
  },
  "generator_version": "solver_outcome_label_v1"
}
```

Required invariants:

- `state` must use the same shape as `dataset_builder.state_to_dict(game)`.
- `legal_moves` must be the model-layer legal moves available before `action`.
- `action` must equal `legal_moves[action_index]`.
- Labels must identify whether they are proved, unresolved, or budget-limited.
- `search_budget` must travel with every row because label meaning changes when `max_nodes` or `max_depth` changes.

## Training Views

The first implementation should produce data and reports only. `train_policy.py` should not be changed immediately.

### Pairwise View

Pairwise examples compare legal actions from the same state.

- Preferred action: a child with `child_search_status=solution`, shorter `child_min_remaining_solution_steps`, lower duplicate risk, or better subtree progress.
- Rejected action: a sibling with `dead_end`, `duplicate`, `depth_limited`, `node_limited`, or worse remaining solution distance.
- Do not compare `solution` against `unresolved` as a hard negative unless the report proves the unresolved class is consistently bad under the chosen budget.

### Value View

Value examples train a score for a state/action outcome.

- Classification target: probability that a child eventually reaches a solution under the recorded search.
- Regression target: normalized remaining steps, using `child_min_remaining_solution_steps` when known.
- Risk target: duplicate/loop/dead-end risk, separated from win probability so unresolved branches are not mislabeled as losing branches.

## Collection Strategy

- Start with seeds 1..10 or 1..50 only.
- Use fixed solver budgets for comparable labels.
- Record state snapshots only when needed, because state-rich event files are much larger than observer metadata.
- Every run must report `output_size_bytes` and average bytes per seed.
- Run compact and quality reports before deciding whether the data is training-ready.
- For hundreds or thousands of seeds, prepare a script and stable summary output first, then let the user start the long-running collection manually.

## Risks

- Solver heuristic bias can teach the model to imitate the solver's blind spots.
- Changing `max_nodes` or `max_depth` changes the semantics of `node_limited`, `depth_limited`, and unresolved labels.
- Unresolved children must not be treated as hard negatives.
- Search-tree data can grow quickly when state snapshots are included.
- Sampling only solved seeds creates survivorship bias.
- Pairwise labels can overstate local action quality when the downstream subtree succeeds for reasons unrelated to the first action.

## Minimum Route

- 5.49: Implement a read-only outcome-label prototype or report that consumes existing solver observer outputs. Do not train.
- 5.50: Run a seed 1 or seeds 1..10 smoke to inspect label coverage, unresolved rate, and output size.
- 5.51: If the report is healthy, convert outcome rows into a training dataset format.
- Larger seed collection should be manual and should write to `experiments/solver_outcome_*` with fixed summaries for seeds, states, pairs, solved count, average depth, file size, and elapsed time.

## Explicit Non-Goals

- No GUI integration.
- No reinforcement learning or self-play.
- No large collection run in the implementation thread.
- No model training until the outcome dataset and reports are reviewed.
- No generated model, trace, JSONL, or report artifacts committed to the repository.
