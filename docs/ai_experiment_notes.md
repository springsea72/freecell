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

## 结果标签复盘（5.53-5.54）

5.53 将已有的带 `state` 的 solver observer 事件转换为结果标签数据，并只从可证明的 `solution_path` 优于 `duplicate` / `unapplied` 构造保守 comparison 数据。数据准备结果如下：

- 结果标签行数：98821。
- states_read: 20121。
- solution_path_rows: 3720。
- duplicate_rows: 23855。
- generated_unexpanded_rows: 54450。
- unresolved_rows: 395。
- 保守 comparison pair 数：1597。
- `outcome_labels.jsonl` 约 470 MB。

5.54 使用基础 imitation dataset、5.19 `heuristic_bad` comparison dataset 和 5.53 conservative outcome comparison dataset 训练，结果如下：

- comparison_datasets: 2。
- comparison_samples: 5175。
- comparison_loss: 0.354185。
- comparison_accuracy: 0.799614。
- train_accuracy: 0.647849。
- validation_accuracy: 0.625000。
- dataset_accuracy: 0.640591。
- direct play: 0/50。
- 平均归堆牌数：5.14。
- terminal reasons: `no_legal_moves=19`, `loop_detected=31`。
- seed 32 lost: `loop_detected`, 60 steps, 7 home cards。

对比结论：

- 5.19 当前最佳仍是 1/50、平均归堆牌数 5.44，并且 seed 32 在 155 步胜利。
- 5.46 solver winning-path sibling preference 是 0/50、平均归堆牌数 5.08。
- 5.54 conservative outcome comparison 是 0/50、平均归堆牌数 5.14。

冻结结论：

- 保守 outcome comparison 比 5.46 略好，但仍未超过 5.19。
- 只使用 `solution_path` vs `duplicate` / `unapplied` 的 comparison 太稀疏，无法稳定提升 direct play。
- 不建议继续单纯扫描 comparison loss weight。
- 下一步应考虑把 `state_value` / `child_min_remaining_solution_steps` 接成辅助 value head，或者设计 richer downstream labels，把 expanded 子树后续质量、duplicate-heavy risk、no-legal risk 纳入连续或分级目标。
- outcome 数据体积增长很快；几百或上千 seed 的采集必须先准备脚本和摘要输出，再由用户手动启动。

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
- 保守 outcome comparison 的平均归堆牌数略高于 5.46，但没有恢复 5.19 的胜局，也没有超过 5.19 的平均归堆牌数。

## Current Failure Profile

- `no_legal_moves` failures show more buried low cards and lower movable suffix totals.
- `loop_detected` terminal choices are mostly `COL_TO_COL` and `FREE_TO_COL`.
- The latest failure diagnostics show very low remaining buffer slots near failures.
- Many chosen actions still reduce buffer capacity, even when they do not release low cards or move cards home.

## Next Recommendations

- Do not keep sweeping comparison loss weights for the current datasets.
- Do not keep sweeping solver winning-path sibling preference weights.
- Do not keep sweeping conservative outcome comparison weights by themselves.
- Do not keep repeating a single learned win trace as augmentation.
- Prefer a stronger state-value or downstream search-outcome target next, rather than more terminal-failure or winning-path-sibling heuristics. See [solver_outcome_label_plan.md](solver_outcome_label_plan.md).
- Prioritize a value head or richer downstream labels that use subtree quality, duplicate-heavy risk, and no-legal risk.
- If a GPU environment is available, expand the seed dataset before increasing model complexity.
- Keep the model small until the training target is more predictive of direct-play progress.

## Not Recommended Next

- Do not connect learned policy playback to the GUI yet.
- Do not add reinforcement learning or self-play before the supervised/value data contract is clearer.
- Do not commit generated models, traces, JSONL datasets, reports, or experiment directories.
