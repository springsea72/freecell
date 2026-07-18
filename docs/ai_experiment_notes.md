# AI Experiment Notes

This note freezes the current learned-policy experiment state. It records the best model configuration so far, what improved, what failed, and what should be tried next.

## Current Best Configuration

- Experiment directory: `experiments/5_19_bad_w010_n1_h128_b4_e5_s50`
- Feature version: v2
- Model: candidate MLP, hidden size 128
- Training: batch size 4, epochs 5, seed 123, CPU
- Progress auxiliary loss: 0.1
- Comparison data: `heuristic_bad` negatives, one negative per sample
- Comparison loss weight: 0.1
- Direct play: 1 win out of 50 seeds
- Average home cards: 5.44
- Verified win: seed 32 in 155 steps
- Seed 32 victory trace was exported and replay-verified.

## Solver Preference Recap (5.44-5.46)

The current best learned direct-play result is still `experiments/5_19_bad_w010_n1_h128_b4_e5_s50`: 1 win out of 50 seeds, average home cards 5.44, with seed 32 won in 155 steps.

### 5.44 Data Pipeline

The solver preference data chain was made reproducible as:

`solved observer with state -> solver preference candidate -> quality report -> comparison JSONL`

The `experiments/solver_preference_pipeline_s50` run used seeds 1..50 with the existing solver budget. It solved 37 seeds and produced 9566 solver preference rows plus 9566 comparison rows. All converted comparison rows carried real state dictionaries (`state_rows=9566`, `fallback_state_rows=0`), so the resulting comparison data is feature-ready for the current comparison feature loader.

### 5.46 Experiment Result

The `experiments/5_46_solverpref_w010_h128_b4_e5_s50` experiment trained with two comparison datasets: the 5.19 `heuristic_bad` comparison data and the 5.44 solver preference comparison data. Training consumed 13144 comparison samples.

Offline dataset accuracy was 0.641129. Direct play over seeds 1..50 produced 0 wins, average home cards 5.08, and terminal reasons split as `no_legal_moves=26` and `loop_detected=24`. Seed 32 no longer won; it ended with `loop_detected` after 16 steps and 5 home cards.

### Frozen Conclusion

Adding solver winning-path sibling preference did not beat the 5.19 best result. The signal may reinforce moves that locally resemble a winning path, but it does not sufficiently express long-term search outcome or downstream survivability.

Do not continue by only increasing winning-path sibling preference weight. The next data target should encode stronger outcome labels:

- Whether a child state eventually reaches a solution.
- The child state's distance to the solution path.
- Whether the child enters dead-end, duplicate-heavy, or no-legal-move risk.
- A search-subtree progress proxy.

If collecting hundreds or thousands of seeds, prepare scripts and fixed summary output first, then let the user start the long run manually.

## Positive Findings

- Feature v2 improved direct-play home-card progress compared with the first learned-policy feature set.
- `heuristic_bad` negative sampling was more useful than random comparison negatives for direct play.
- The progress auxiliary loss gave a small improvement in average home-card progress.
- Saving won traces made the seed 32 learned-policy victory reproducible and auditable with `replay.py`.

## Negative Findings

- Re-injecting a single learned win trace degraded direct-play behavior instead of improving it.
- Random comparison loss improved offline dataset accuracy, but did not improve direct-play performance.
- Loop comparison data mostly shifted the failure shape from `loop_detected` toward `no_legal_moves`; it did not increase wins.
- Structural-degradation comparison data improved offline dataset accuracy, but damaged direct play and lost the seed 32 win.
- Solver winning-path sibling comparison data was feature-ready, but did not improve direct play when added to the current best comparison setup.

## Current Failure Profile

- `no_legal_moves` failures show more buried low cards and lower movable suffix totals.
- `loop_detected` terminal choices are mostly `COL_TO_COL` and `FREE_TO_COL`.
- The latest failure diagnostics show very low remaining buffer slots near failures.
- Many chosen actions still reduce buffer capacity, even when they do not release low cards or move cards home.

## Next Recommendations

- Do not keep sweeping comparison loss weights for the current datasets.
- Do not keep sweeping solver winning-path sibling preference weights.
- Do not keep repeating a single learned win trace as augmentation.
- Prefer a stronger state-value or downstream search-outcome target next, rather than more terminal-failure or winning-path-sibling heuristics. See [solver_outcome_label_plan.md](solver_outcome_label_plan.md).
- If a GPU environment is available, expand the seed dataset before increasing model complexity.
- Keep the model small until the training target is more predictive of direct-play progress.

## Not Recommended Next

- Do not connect learned policy playback to the GUI yet.
- Do not add reinforcement learning or self-play before the supervised/value data contract is clearer.
- Do not commit generated models, traces, JSONL datasets, reports, or experiment directories.
