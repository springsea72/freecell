# 项目交接文档

更新日期：2026-11-25。本文对应已提交的 5.57.1；5.57.2 尚未交给执行线程，也没有 value 模型的 50 seed 效果实验。历史实验数据是本机产物，未包含在 Git 中。

## 当前状态

- 空当接龙可在 CLI 或 Tkinter GUI 中游玩；`game_model.py` 是规则和合法动作的唯一来源。
- 离线求解器能按预算搜索、回放和验证解法；GUI 可后台求解并逐步播放。求解器不保证解出所有牌局。
- 已建立 `trace -> 监督 JSONL -> 训练 -> 离线/直接游玩评估` 流程，以及 solver observer、preference、outcome、value 数据工具。
- PyTorch 是可选依赖。当前 `candidate_mlp_v3` 有动作评分、trace 进度、状态价值三个输出；加载器仍支持特征版本匹配的 `candidate_mlp_v2` checkpoint。
- 最近一次完整本地测试：`python -m unittest discover -s tests`，343 个测试通过。接手后应在自己的环境重新运行。
- 直接游玩的已验证最佳结果仍为 5.19：50 seed 中赢 1 局，平均归堆 5.44 张；seed 32 的 155 步胜局可由保存的 trace 回放。这个结果尚不能说明策略已稳定学会解局。

## 项目如何组成

| 职责 | 文件或目录 | 说明 |
| --- | --- | --- |
| 游戏规则 | `game_model.py` | 发牌、合法动作、执行、状态 key、胜负与终止判断；其他模块通过它移动牌 |
| 人机入口 | `main.py`、`gui.py` | CLI 游戏；Tkinter 手动操作、求解播放和 trace 回放 |
| 搜索 | `solver.py`、`autoplay.py`、`benchmark.py` | 有预算的启发式搜索、解法验证、批量评估 |
| 数据基础 | `trace_io.py`、`replay.py`、`dataset_builder.py` | 可复现 seed trace 与执行前状态的监督 JSONL |
| 基线和报告 | `policy_baseline.py`、`policy_player.py`、`report.py` | 离线 action accuracy、直接游玩和汇总 |
| 训练与推理 | `policy_features.py`、`learned_policy.py`、`train_policy.py`、`learned_policy_eval.py`、`experiment.py` | 特征、可选 PyTorch 模型、训练、评估和实验编排 |
| 搜索数据 | `solver_observer.py`、`solver_preference_pipeline.py`、`solver_outcome_label_builder.py`、`solver_value_dataset_builder.py` | 观察搜索、派生 preference/outcome/value；相应转换与报告工具在同目录 |
| 测试 | `tests/` | 标准库 `unittest`；PyTorch 测试在未安装时可跳过 |

执行动作必须来自 `game.generate_legal_moves()`，并通过 `game.apply_move()` 生效。trace 回放也逐步经过模型层。模型输出仅用于对候选合法动作排序。

## 已完成的开发

1. 规则与交互：修复空目标列连续牌组容量边界；GUI 与 CLI 共用模型规则。GUI 支持撤销、自动求解播放、暂停/停止、速度调整和 trace 保存/加载。
2. 搜索与数据：求解器有节点/深度上限、parent pointer 回溯、启发式排序与 benchmark；solved trace 可保存、回放、验证，并转换成含 `state`、`legal_moves`、`action_index` 和可选 `progress` 的 JSONL。
3. 策略与评估：完成无训练基线、监督学习、comparison loss、progress loss、直接游玩和统一报告。模型只从合法动作中选动作；GPU 不作为项目运行前提。
4. 诊断与搜索标签：采集失败窗口，派生 loop/结构退化比较数据；引入可选 solver observer，构建 winning-path preference、outcome label 和 value 原型，并提供质量报告。
5. 最近阶段：5.56 产出 value JSONL；5.57 接入 value MSE；5.57.1 用独立状态价值分支解决 progress/value 监督同一输出的冲突，验证通过并提交。5.57.2 的数据划分与取样任务**尚未执行**。

实验对照和负面结论见 [AI 实验记录](ai_experiment_notes.md)。不要把离线 action accuracy 当作胜率替代指标。

## 重要数据与复现

本机可找到以下历史目录；它们均被 `.gitignore` 忽略，推送或重新克隆后不会自动出现：

| 本机相对路径 | 内容 |
| --- | --- |
| `experiments/5_19_bad_w010_n1_h128_b4_e5_s50/` | 当前历史最佳 v2 模型、训练数据与报告 |
| `experiments/solver_preference_pipeline_s50/` | 50 seed solver observer、preference 和 comparison |
| `experiments/solver_outcome_s50/` | 98,821 行 outcome label 与 1,597 条保守 comparison |
| `experiments/solver_value_s50/` | 57,698 行 value 原型 JSONL 和质量报告 |

数据重建入口是 `solver_preference_pipeline.py`、`solver_outcome_label_builder.py`、`solver_value_dataset_builder.py`；各工具可用 `--help` 查看参数。小规模检查可从 seed 1 开始：

~~~powershell
python -m unittest discover -s tests
python autoplay.py --seed 1 --max-nodes 5000 --max-depth 200 --save-trace traces/seed_000001.json
python replay.py traces/seed_000001.json
python dataset_builder.py --trace traces/seed_000001.json --output datasets/seed_000001.jsonl
~~~

当前 `experiment.py` 可以编排 trace、监督数据、comparison、训练和报告；它**尚未**透传新的 `--value-dataset` / `--value-loss-weight`。若后续需要统一复现实验，应先补这个编排能力并记录在 manifest 中。所有生成文件放在忽略目录下，不要把模型、trace、JSONL、报告或 manifest 提交到 Git。

## 已知问题与下一步

**先解决模型作用方式。** v3 的 value 分支只读取 state features，避免了与 progress 标签冲突；但它与 `action_progress` 分支完全分离。已检查到 value loss 反传时，动作分支所有参数的梯度均为 `None`。因此它目前不能作为提升动作选择的辅助目标。应先决定采用共享状态编码器，或明确设计如何在推理时使用价值预测，并用测试证明价值信号能影响动作评分，同时保留动作合法性与旧 v2 checkpoint 加载。

**再执行 5.57.2。** 当前训练按样本随机划分 imitation 集，同一 seed/状态可能同时进入辅助数据和验证集。之前验证发现 743/743 个验证状态都存在于 value 数据；5 epoch 实际抽到其中 579 个。5.57 的 value 加载量为 57,698 行，但每轮只有约 2,976 次 value 取样。下一步需要按 seed 隔离 imitation、comparison、value 数据；对 value 按 `(seed, state_key)` 去重，轮换覆盖唯一状态；输出实际取样次数和覆盖数。少于两个 seed 时，应要求 `--validation-split 0` 或明确报错。

**最后做对照实验。** 上述两项通过独立验证后，再以相同的 1..50 seed、搜索预算、数据和训练随机种子，对比无 value 与启用 value 的模型。优先比较直接游玩胜局、归堆数和结束原因，同时保存训练/验证 seed、数据覆盖和模型元数据。几百或上千 seed 的采集由主线程先准备启动脚本与摘要，再交用户手动运行；50 seed 可交执行线程完成。

## 协作与交付

既有流程是：主线程给出范围及验收标准，执行线程实现并提供证据，验证线程只审查，主线程验收后按需用简体中文说明提交。当前 5.57.2 尚未分发，因此接手者应先核定上述模型作用方式，再决定如何调整任务顺序。

README 与文档说明用简体中文；命令默认在项目目录执行，不写个人电脑绝对路径。保留 Git 忽略的实验产物供本机复核，清理时不要误删它们。
