# AI 实验记录

本页只保留影响后续决策的实验结果。完整的模型、数据集、报告和 manifest 位于本机被 Git 忽略的 `experiments/`；远端仓库不包含这些产物。当前工程状态和待办见[项目交接文档](project_handoff.md)。

## 主要结果

| 实验 | 配置或变化 | 1..50 seed 直接游玩 | 平均归堆牌数 | 结论 |
| --- | --- | ---: | ---: | --- |
| 5.19 | 特征 v2、隐藏层 128、batch 4、5 epochs、progress loss 0.1、`heuristic_bad` comparison loss 0.1 | 1/50 | 5.44 | 当前已验证的最佳胜局结果；seed 32 在 155 步获胜，trace 已回放验证 |
| 5.27 | 另加 loop comparison | 1/50 | 5.36 | 胜局仍只有 seed 32；循环减少但无合法动作结束增加 |
| 5.30 | 再加结构退化 comparison | 0/50 | 4.58 | 离线指标上升，真实游玩退步 |
| 5.46 | 加入 solver winning-path sibling preference | 0/50 | 5.08 | 未超过 5.19，seed 32 不再获胜 |
| 5.54 | 加入保守 outcome comparison | 0/50 | 5.14 | 比 5.46 略好，仍未超过 5.19 |

表中结果来自先前的 50 seed 实验，不能视为独立泛化测试。早期离线 action accuracy 与直接游玩表现并不一致：部分实验提高了离线准确率，却降低了胜率或归堆进度。

## 数据路线

- 5.44：从带状态快照的 solver observer 事件构建 winning-path preference。1..50 seed 中 solver 解出 37 局，得到 9,566 条 preference 和 9,566 条带真实状态的 comparison。
- 5.53：从已有 observer 事件构建 98,821 条 outcome label；只把有明确证据的 `solution_path` 对 `duplicate` / `unapplied` 转成 1,597 条保守 comparison。`outcome_labels.jsonl` 约 470 MB。
- 5.56：从 outcome label 构建 57,698 行 value 原型数据。它来自已解出的 37 个 seed，只有约 3,707 个唯一状态；多行会重复同一状态的价值。大量行属于 `generated_unexpanded`，其下游胜负仍未知。
- 5.57/5.57.1：训练器可选加载 value JSONL；模型改为 `candidate_mlp_v3`，将动作评分、trace 进度和状态价值分为三个输出。v2 checkpoint 仍可加载。尚无 v3/value 的 50 seed 效果实验。

## 已知限制

- 5.19 仍是效果参照。继续只调整现有 comparison 权重、重复回灌单条 learned 胜局 trace，或堆叠终局附近的负样本，都没有得到稳定收益。
- 当前 `train_policy.py` 按 imitation 样本逐步取 value 样本。以 3,720 条 imitation 与 57,698 行 value 为例，默认划分后每轮约 2,976 次 value 取样，覆盖率低。
- 当前随机按样本划分 imitation 训练/验证集；value 数据和 comparison 数据可能包含验证集的同一 seed、同一状态。启用这些辅助数据时，`validation_accuracy` 不能作为独立泛化指标。
- v3 的状态价值分支与动作评分分支没有共享参数。已用梯度检查确认：只反传 value loss 时，动作评分分支的参数没有梯度。因此目前 value loss 不会直接改变动作选择；要检验价值信号的策略收益，需先设计它如何作用于动作评分或推理。
- 求解器的 outcome/value 标签受搜索预算和搜索启发式影响；`unresolved`、`generated_unexpanded` 不能当作已证明的失败。当前数据主要来自 solver 能解出的局面，存在选择偏差。

下一阶段应先处理模型作用方式与按 seed 隔离的数据划分，再做固定 50 seed 对照实验。几百或上千 seed 的采集先准备可复现脚本和摘要，由用户手动启动。
