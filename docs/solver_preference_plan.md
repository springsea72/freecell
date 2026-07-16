# Solver Preference Data Plan

This document freezes the next design step for building stronger preference and value data from the solver search process. It is a planning document only: no training code, model changes, solver changes, or large experiments are part of this step.

## Current Learned Policy Summary

The current best learned policy experiment is `experiments/5_19_bad_w010_n1_h128_b4_e5_s50`.

Key result:

- Feature set: feature v2.
- Model/training: hidden size 128, batch size 4, 5 epochs.
- Auxiliary objective: progress loss weight `0.1`.
- Comparison data: `heuristic_bad` negatives with comparison loss weight `0.1`.
- Direct play: 1 win out of 50 seeds.
- Average home cards: `5.44`.
- The seed 32 victory trace was saved and verified by replay.

The later terminal-failure heuristic data was useful for diagnosis, but it did not create stable direct-play gains. Random comparison data improved offline accuracy more than direct play. Loop comparison mostly shifted failure modes. Degradation comparison improved some offline metrics but damaged direct-play behavior. Overall, comparison, loop, and degradation data have not produced a reliable increase in win rate.

## Why Use Solver Search Trees

Solver search data is a stronger signal than terminal failure windows because it can compare sibling actions from the same state against their downstream outcomes. Instead of labeling only the final bad action near a failure, a solver search tree can show which legal moves moved closer to a solved path, which moves led to repeated states or dead ends, and which moves consumed search budget without reaching a win.

This is closer to the long-term target: the learned policy should prefer actions that improve reachability of a win, not merely avoid a narrow terminal pattern. Solver search is still heuristic and bounded, but it can provide labels with more lookahead than the current failure-window rules.

## Data Collection Design

Add a solver trace observer or search logger that records search events without changing solver semantics. The observer should be optional and disabled by default.

For each expanded state, record:

- Stable state key.
- Serialized state.
- Search depth.
- Legal moves generated from that state.
- The action that produced each child state.
- Whether each child state was visited or skipped as a duplicate.
- Whether each child eventually appears on the final winning path.
- Child distance to the final win path when known.
- Whether the child ended in a dead end, depth limit, node limit, or unresolved frontier.
- State score and move ordering score if available.
- Search bounds used for the run: `max_nodes`, `max_depth`, solver version or heuristic version.

For each solved seed, derive:

- Best action: the move from the state that belongs to the final winning path.
- Non-best sibling actions: legal moves from the same state that do not belong to the final winning path.
- Pairwise examples: best action preferred over sibling actions.
- Value examples: state or child labels describing distance to win and reachability under the bounded search.

For unsolved seeds, collect data carefully:

- A child not solved under a bound is not necessarily bad.
- Labels must distinguish `proven dead-end` from `unresolved due to budget`.
- Budget-limited labels should be treated as weak evidence.

## Label Design

Policy preference labels:

- `winning_path_action > sibling_action` for states on a solved path.
- Prefer shorter remaining path length when two children are both on discovered winning continuations.
- Prefer child states that are discovered closer to the winning path over children only seen in unresolved frontier.

Value labels:

- `is_solved_reachable`: whether the child is on a discovered route to victory under the current search bounds.
- `remaining_win_steps`: number of moves from this state or child to the final win path when known.
- `normalized_remaining_steps`: a bounded value target derived from remaining steps.
- `home_progress_delta`: change in home cards after the action.
- `search_outcome`: one of `win_path`, `dead_end`, `duplicate`, `depth_limit`, `node_limit`, `unresolved`.

Hard negative labels:

- Actions that immediately create a repeated state.
- Actions that reduce buffer capacity without compensating progress.
- Actions that bury or fail to release low cards such as A, 2, or 3.
- Actions that enter a child subtree exhausted by depth or node limits, marked as weak negatives unless proven.

## Risks

Solver heuristic bias can contaminate the learned policy. If the solver prefers a style that is only good under its own ordering, the model may learn the solver's bias rather than a generally useful policy.

Solved-only data creates survivorship bias. It over-represents positions the current solver can solve and under-represents hard states, failure states, and recovery actions.

Search bounds change label meaning. A child marked `node_limit` at `max_nodes=5000` might be solvable at `max_nodes=50000`. Every sample must record the bounds that produced it.

Search tree data can become large quickly. Expanded states, legal moves, and child metadata should be streamed to JSONL rather than held entirely in memory for large runs.

Duplicate and transposition behavior must be explicit. The same state can be reached by different paths, so labels should be keyed by state and action, not just by path index.

## Minimal Implementation Route

1. Add an optional solver observer or search logger.
2. Keep the solver public behavior unchanged when no observer is provided.
3. Log only a small schema first: seed, state key, depth, legal moves, selected expansion order, child state keys, duplicate flag, and final winning path membership.
4. Run only seeds 1 through 10 for the first smoke.
5. Write JSONL artifacts under `experiments/solver_preference_*`.
6. Do not feed the data into training yet.
7. Add a report tool that checks label distribution before any model work.

Initial report metrics should include:

- Seeds processed.
- Solved seeds.
- Expanded states.
- Legal move records.
- Preference pairs.
- Value labels.
- Duplicate child count.
- Depth-limit child count.
- Node-limit or unresolved child count.
- Average depth.
- File size.
- Elapsed seconds.

## Large-Scale Test Strategy

Large runs should not be launched automatically by an execution thread. The implementation should provide reproducible scripts or command templates that the user can start manually.

Example command template:

```powershell
python run_solver_preference_experiment.py --seed-start 1 --seed-count 100 --max-nodes 50000 --max-depth 250 --output-dir experiments/solver_preference_s100
```

The large-run summary should be stable and machine-readable:

- `seeds`
- `states`
- `pairs`
- `solved`
- `average_depth`
- `file_size_bytes`
- `elapsed_seconds`
- Output paths for JSONL and summary files

If runtime or output size becomes large, split output by seed and write a small manifest file in the experiment directory.

## Acceptance Criteria For 5.33

The next implementation step should be accepted only if:

- It adds a minimal observer or logger without changing solver search semantics.
- It can run a small seeds 1 through 10 smoke.
- It produces JSONL preference or value candidates under `experiments/solver_preference_*`.
- It includes a report that summarizes label distributions.
- It does not train a model.
- It does not require GPU.
- It does not modify GUI behavior.
- It records search bounds and solver configuration in every output manifest.

## Explicit Non-Goals

- No reinforcement learning.
- No self-play.
- No GUI integration.
- No model architecture changes.
- No large-scale automatic run by the execution thread.
- No generated data committed to the repository.
