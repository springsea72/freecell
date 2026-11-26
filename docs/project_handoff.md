# 项目交接文档

更新日期：2026-11-26。历史实验数据是本机产物，未包含在 Git 中。

## 当前状态

- 空当接龙可在 CLI 或 Tkinter GUI 中游玩，两个入口都能按发牌 seed 开局，也能互相打开手动牌局存档并继续撤销。`game_model.py` 是规则和合法动作的唯一来源。
- 离线求解器能按预算搜索、回放和验证解法。GUI 可后台求解并逐步播放，也可以只显示当前牌局的第一步建议。求解器不保证解出所有牌局。
- 已建立 `trace -> 监督 JSONL -> 训练 -> 离线/直接游玩评估` 流程，以及 solver observer、preference、outcome、value 数据工具。
- PyTorch 是可选依赖。`candidate_mlp_v4` 的动作评分和状态价值共享状态编码器，trace 进度与状态价值各用独立的输出。新模型屏蔽实时游玩时不可得的解法剩余步数，加载器支持特征版本匹配的 v2、v3 checkpoint。
- 最近一次完整本地测试：`python -m unittest discover -s tests`，403 个测试通过。接手后应在自己的环境重新运行。
- v4 的 value 模型在独立的 seed 51–100 有两局胜利，换训练随机 seed 和新的一组牌局后没有复现。复现命令和胜局记录见 AI 实验记录。

## 项目如何组成

| 职责 | 文件或目录 | 说明 |
| --- | --- | --- |
| 游戏规则 | `game_model.py` | 发牌、合法动作、执行、状态 key、胜负与终止判断；其他模块通过它移动牌 |
| 人机入口 | `main.py`、`gui.py`、`session_io.py` | CLI 游戏，Tkinter 手动操作、牌局存档、求解播放和 trace 回放 |
| 搜索 | `solver.py`、`autoplay.py`、`benchmark.py` | 有预算的启发式搜索、解法验证、批量评估 |
| 数据基础 | `trace_io.py`、`replay.py`、`dataset_builder.py` | 可复现 seed trace 与执行前状态的监督 JSONL |
| 基线和报告 | `policy_baseline.py`、`policy_player.py`、`report.py` | 离线 action accuracy、直接游玩和汇总 |
| 训练与推理 | `policy_features.py`、`learned_policy.py`、`train_policy.py`、`learned_policy_eval.py`、`compare_policy.py`、`experiment.py` | 特征、可选 PyTorch 模型、训练、评估和实验编排 |
| 搜索数据 | `solver_observer.py`、`solver_preference_pipeline.py`、`solver_outcome_label_builder.py`、`solver_value_dataset_builder.py` | 观察搜索、派生 preference/outcome/value；相应转换与报告工具在同目录 |
| 测试 | `tests/` | 标准库 `unittest`；PyTorch 测试在未安装时可跳过 |

执行动作必须来自 `game.generate_legal_moves()`，并通过 `game.apply_move()` 生效。trace 回放也逐步经过模型层。模型输出仅用于对候选合法动作排序。

## 已完成的开发

1. 规则与交互：修复空目标列连续牌组容量边界；GUI 与 CLI 共用模型规则。GUI 支持撤销、自动求解播放、暂停/停止、速度调整和 trace 保存/加载。
2. 搜索与数据：求解器有节点/深度上限、parent pointer 回溯、启发式排序与 benchmark；solved trace 可保存、回放、验证，并转换成含 `state`、`legal_moves`、`action_index` 和可选 `progress` 的 JSONL。
3. 策略与评估：完成无训练基线、监督学习、comparison loss、progress loss、直接游玩和统一报告。模型只从合法动作中选动作；GPU 不作为项目运行前提。
4. 诊断与搜索标签：采集失败窗口，派生 loop/结构退化比较数据；引入可选 solver observer，构建 winning-path preference、outcome label 和 value 原型，并提供质量报告。
5. 状态价值：5.57.1 将 progress 和 value 拆为独立输出。5.57.2 将验证集按 seed 划分，排除验证 seed 的所有辅助训练行，按 `(seed, state_key)` 合并重复 value 标签，并轮换取样。5.58 的共享状态编码器允许 value loss 影响动作排序。

实验对照和负面结论见 [AI 实验记录](ai_experiment_notes.md)。不要把离线 action accuracy 当作胜率替代指标。

## 重要数据与复现

本机可找到以下历史目录；它们均被 `.gitignore` 忽略，推送或重新克隆后不会自动出现：

| 本机相对路径 | 内容 |
| --- | --- |
| `experiments/5_19_bad_w010_n1_h128_b4_e5_s50/` | 当前历史最佳 v2 模型、训练数据与报告 |
| `experiments/solver_preference_pipeline_s50/` | 50 seed solver observer、preference 和 comparison |
| `experiments/solver_outcome_s50/` | 98,821 行 outcome label 与 1,597 条保守 comparison |
| `experiments/solver_value_s50/` | 57,698 行 value 原型 JSONL 和质量报告 |
| `reports/5_58_value_ablation_s50/` | v4 有无 value loss 的两组模型、manifest、每局结果和获胜 trace |
| `reports/5_58_value_backtrack_s50/` | 三对 v4 模型在 0 和 32 步回退下的独立对照与轨迹 |
| `reports/5_58_value_validation_s50/` | 三套留出发牌 seed 的价值输出与归堆张数基线误差 |
| `reports/successor_search_751_800/` | 50 对等归堆合法后继的求解结果、前缀与可验证续走路径 |
| `reports/successor_search_budgets_751_800/` | 同一批后继的预算对照与 242 条续走路径校验 |
| `reports/policy_failure_successors_801_850/` | 50 局未获胜轨迹、末段候选及 33 条已验证续走路径 |
| `reports/policy_solver_handoff_801_850/` | 5 种求解起点对照及 96 个已验证胜局结果 |
| `reports/equal_budget_policy_handoff_851_900/` | 同总节点上限时单次求解与模型回退续搜的配对结果 |
| `reports/equal_budget_policy_handoff_901_950/` | 独立复核，含无需模型的换排序重试和逐局差异 |
| `reports/solver_retry_compare_reproduced_901_950/` | 统一入口对三种方案的逐路径、逐节点复核 |
| `reports/solver_retry_splits_951_1000/` | 固定总节点上限的三种首轮预算分配对照 |
| `reports/solver_gui_retry_priority_1001_1050/` | 桌面版触发门槛下两种 10,000 节点重试的逐局对照 |
| `reports/gui_alternate_retry_smoke/` | 由真实窗口保存、可重跑求解的换排序胜局轨迹 |
| `reports/solver_retry_profiles_1001_1050/` | 两种重试顺序的 22 次搜索性能分析 |
| `reports/solver_retry_move_generation_1001_1050/` | 动作枚举优化的 22 对路径和节点数对照 |
| `reports/solver_retry_state_keys_1001_1050/` | 复用未变牌堆键的路径、节点数和观察器输出对照 |
| `reports/combined_solver_optimizations_1051_1100/` | 独立 50 局的两项求解优化全量复核 |
| `reports/solver_optimized_profiles_1001_1050/` | 优化后两种重试的性能分布 |
| `reports/solver_rank_before_color_1001_1050/` | 相邻牌比较优化、穷举校验和重试配对结果 |
| `reports/solver_changed_pile_suffix_1001_1050/` | 复用发生变化的牌堆的连续前缀与回放验证 |
| `reports/solver_queue_identity_1001_1050/` | 停止重复计算出队节点的等价牌面键 |
| `reports/solver_clone_changed_piles_1001_1050/` | 搜索分支选择性复制、路径和分配峰值复核 |
| `reports/solver_shared_piles_combined_1101_1150/` | 三项优化在独立 50 局的耗时与路径对照 |
| `reports/training_trace_gap_1_50/` | 历史胜局缺口、两条新增训练轨迹及可核对的来源 |
| `reports/training_coverage_matched_1_50/` | 等量的数据覆盖对照、来源审计和真实训练试跑 |
| `reports/training_failure_successors_1_50/` | 三个对照模型在训练区间的失败前缀、后继及已回放解法 |
| `reports/training_failure_successors_deeper_1_50/` | 扩展到 450 对失败决策的采样与解法复核 |
| `reports/training_successor_positives_deeper_1_50/` | 28 条新增正例与逐条可重跑的胜局轨迹 |
| `reports/training_successor_positive_deeper_matched_1_50/` | 逐发牌等量的扩展正例训练对照 |
| `reports/training_successor_positives_1_50/` | 24 条去重正例、完整轨迹及逐条重跑审计 |
| `reports/training_successor_positive_matched_1_50/` | 等量正例训练、两批独立实战、回退预算和动作枚举复用对照 |
| `reports/solver_symmetry_s51_100/` | 两组求解 benchmark 的 CSV 和可回放 trace |
| `reports/solver_trace_expansion/` | 37 局与 42 局的策略数据对照、数据哈希和逐局结果 |
| `reports/solver_model_order_s201_250/` | 模型排序与启发式排序的节点、用时和回放 |
| `reports/solver_pair_251_300/` | 独立 50 局配对基准、逐局 JSON 记录和已验证轨迹 |
| `reports/learned_backtrack_budget_s50/` | 六个固定模型的四档回退预算逐局对照和胜局轨迹 |
| `reports/learned_backtrack_score_reuse_s50/` | 同一批模型和发牌 seed 的候选排序复用对照 |
| `reports/learned_backtrack_symmetry_s50/` | 固定回退预算下两种牌面判定的配对结果与胜局轨迹 |
| `reports/learned_scoring_ablation_s50/` | 同等回退预算下模型评分的逐局对照与胜局轨迹 |
| `reports/learned_scoring_modes_s50/` | 独立 50 局的三种评分对照及 29 条已验证胜局轨迹 |

数据重建入口是 `solver_preference_pipeline.py`、`solver_outcome_label_builder.py`、`solver_value_dataset_builder.py`；各工具可用 `--help` 查看参数。小规模检查可从 seed 1 开始：

~~~powershell
python -m unittest discover -s tests
python autoplay.py --seed 1 --max-nodes 5000 --max-depth 200 --save-trace traces/seed_000001.json
python replay.py traces/seed_000001.json
python dataset_builder.py --trace traces/seed_000001.json --output datasets/seed_000001.jsonl
~~~

`experiment.py` 可以编排 trace、监督数据、comparison、训练和报告，支持重复传入 `--value-dataset`。程序为每个 seed 求解一次，保存并校验胜局 trace，再用同一次运行的计数生成报告。manifest 记录搜索模式、输入路径、权重、训练和验证 seed、value 取样次数和唯一状态覆盖数。所有生成文件放在 Git 忽略目录下；提交只包含源码、测试和文档。

## 已知问题与下一步

- 备用区和列交换的等价去重已作为可选参数接入单局和批量求解。固定预算下的独立 50 局对照从解出 34 局提升到 41 局。搜索树复制开销也已降低，本机 20 组配对运行的动作和节点计数完全一致。
- 对称搜索在独立的 seed 101–150 上进一步把求解覆盖从 33/50 提高到 37/50。追加 5 局轨迹后，三组独立对照只有一场模型胜局。模型辅助排序在 201–250 解出与启发式相同的 40 局，累计用时约两倍。
- Tkinter 的单步提示已通过真实窗口测试，seed 56 会建议把第 3 列的 A♠ 归堆，牌面和撤销记录保持原样。停止、换局或关闭窗口都会取消后台计算。
- 牌局存档通过模型逐步重放校验，已验证 CLI 与真实 Tkinter 双向交换，并保留批量归堆的一次撤销。
- `compare_solver.py` 使用固定 seed 251–300 做配对评估。在相同预算下，解出数从 29/50 提高到 40/50，全部 69 份胜局轨迹通过回放。提前跳过等价空位后，50 局的路径和节点计数保持一致，累计用时减少约 8%。
- Tkinter 的单步提示与求解播放统一使用对称搜索。在原搜索未解出的 seed 56 上，已实测从提示到 109 步完整播放，并保存、回放了胜局轨迹。
- 节点预算对照中，2,000、5,000、10,000 节点分别解出 30、40、44 局。桌面版默认用 5,000 节点，预算耗尽后允许玩家触发 10,000 节点重试。已在 seed 273 验证提示和 104 步胜局播放，手动移动、撤销和换局会使旧重试失效。
- 新生成的求解器 trace 已记录搜索模式。`replay.py --reproduce-search` 按记录的 seed、模式与预算重新求解，并分别报告回放是否成功、动作序列是否相同。已验证两种模式都能复现样例路径。
- 监督和对比样本保留已知搜索设置和基于 seed、动作序列及搜索设置的 SHA-256 摘要。`audit_dataset.py` 已验证 seed 251 的同名两条路径所生成的 232 条监督和 224 条对比记录。该 seed 仅用于固定留出基准及工具验证。
- seed 1–50 的两组轨迹有 3,491 个重叠牌面，只有 2 个出现不同的获胜动作。已知获胜动作过滤保留了 7,510 条对比并移除了已发现的标签冲突。
- 每个发牌 seed 等量的对照中，多轨迹组只多覆盖 4 个牌面，在 3 次训练中平均归堆均小幅增加，独立的 seed 301–350 上六个模型均为 0 胜。
- `autoplay.py` 和 `benchmark.py` 可用 `--search-priority buried-first`，该设置随 trace 和样本来源记录。seed 1 的 89 步轨迹已成功重跑求解。
- 低牌压埋优先在训练区间新增 3,428 个可回放牌面，在固定留出组解出 20/50，默认排序解出 40/50。两组训练样本已通过轨迹审计。等量构建器已准备好训练对照，两组各有 7,757 行监督数据，共用 4,187 条经过获胜动作过滤的对比样本。
- 三对模型在两组独立牌局共游玩 600 次。重复单路径组 2/300 胜，多轨迹组 0/300 胜，平均归堆分别为 4.58 和 4.23。两组有 378 次在重复访问检查后无可进入的未访问牌面。`learned_policy_eval.py --collapse-symmetries` 已接入，和求解器共用等价牌面定义。使用固定模型进行真实对照。
- 固定六个模型与输入的 600 对游玩中，等价访问使循环终止从 378 次降为 375 次，平均归堆从 4.403 变为 4.380，两组各 2 胜。
- `learned_policy_eval.py --max-backtracks 16` 在 seed 451–500 得到 12/300 胜，直接选步组为 0/300。用固定模型在 seed 501–550 复核，0、8、16、32 步回退预算分别得到 7、9、13、19 胜，四档共 48 条胜局路径确认可回放。
- 新生成的策略胜局 trace 会保留实际回退数、预算和访问方式，相关字段随样本保留。真实 seed 475 已验证记录的 165 次落子、3 次回退和 162 步回放路径。
- 回退会复用该牌面剩余候选动作的排序。32 步回退下，seed 551–600 的 300 对游玩获得 23 次实际坐标胜局和 22 次等价牌面胜局，共 45 条胜局轨迹通过校验。继续保留实际坐标默认。
- `report.py` 和 `experiment.py` 支持独立配置模型游玩的回退上限及牌面判定，报告会保留这些设置和实际回退总数。训练实验 manifest 同步记录参数。已用真实 checkpoint 检查两种判定，并在 seed 1 从求解、训练到报告验证了配置传递。
- 在独立 seed 601–650 上，保持实际坐标、32 步回退和 500 次落子上限，模型加启发式重排获得 12/300 胜，仅启发式重排获得 0/50 胜。两组共用动作排序流程，基线将模型分数统一设为零。
- `learned_policy_eval.py` 支持组合评分、仅模型评分和仅启发式评分，并可输出逐局 JSON。固定回退预算的独立 seed 651–700 对照得到 15/300、14/300 和 0/50 胜，继续使用组合评分默认。
- seed 701–750 的三对 v4 模型在 32 步回退下，关闭和启用状态价值损失分别得到 6/150 和 5/150 胜，平均归堆为 7.57 和 6.70。零回退同样未观察到提升。
- 在三套训练时留出的发牌 seed 上，归堆张数的线性基线对现有价值标签的误差均低于训练后的 v4 价值输出。训练摘要、checkpoint 和实验 manifest 现记录三项留出 RMSE，已在完整三局实验验证。
- `compare_successors.py` 已对 seed 751–800 的同一批 50 对等归堆后继运行 500、2,000、5,000 节点对照。三档分别有 24、46、48 对两侧均找到解，共 242 条解法完整回放，2,000 节点档逐对复现初次结果。
- 用训练 seed 321 的重复单路径模型在 seed 801–850 采集 50 条未获胜轨迹。末段等归堆候选在 2,000 和 5,000 节点下分别有 11 局和 14 局仅备选动作找到解，33 条续走完整回放。`compare_successors.py --model` 已逐局复现全部模型轨迹和三档后继结果。
- 同样 50 局、5,000 节点下，结束牌面求解 2 局，回退一步求解 8 局，回退四步求解 28 局，原始发牌求解 39 局。回退四步额外覆盖 seed 826。
- seed 851–900 的相同总节点上限对照中，单次 10,000 节点解出 38 局，5,000 节点首搜加模型回退四步续搜解出 40 局。在 seed 901–950，单次、模型回退续搜、低牌压埋优先重试分别解出 35、42、40 局。`compare_solver_retries.py` 已逐局复现这三组的动作、结束原因和节点数。
- seed 951–1000 在总上限 10,000 下分别给首轮 2,500、5,000、7,500 节点。换排序解出 37、39、39 局，模型续搜解出 37、38、37 局，单次搜索解出 37 局。
- 桌面版首轮在 seed 1001–1050 有 11 局触发节点上限。两种 10,000 节点重试分别解出 4 局和 3 局，并集为 6 局。窗口现在支持两种重试，失败后仍可使用同一局面尚未尝试的顺序，成功轨迹保留实际顺序。已在 seed 1017 验证提示、自动播放及重新求解。
- 11 个触发重试的牌局中，合法动作枚举约占求解性能分析累计时间的六成。复用目标列容量和已验证的牌组后，两种顺序的累计时间分别从 26.98 降至 14.19 秒、21.35 降至 11.77 秒，22 对路径和节点计数一致。
- 求解搜索已复用单步移动后未变的牌堆键。对照动作枚举已优化的版本，两种顺序累计时间从 15.10 降至 11.08 秒、12.25 降至 9.51 秒。22 对搜索结果完全相同，8 对观察器输出逐字节相同。
- 在新的 seed 1051–1100 上，两项优化合计将默认顺序和低牌压埋优先的累计用时减少 56.2% 和 57.4%，100 对动作和节点计数一致。
- 重新分析 11 个重试牌局后，合法动作枚举仍累计占约三成求解时间。相邻牌检查改为先比较点数，2,704 个有序牌对和 22 对求解结果一致，两种顺序的本机累计用时分别由 12.44 降至 11.21 秒、由 10.42 降至 9.57 秒。
- 牌堆键已复用发生变化的牌堆中的连续前缀，22 对重试和 8 对观察器输出一致，两种顺序本机累计用时分别由 11.55 降至 11.21 秒、由 9.86 降至 9.61 秒。
- 出队时已直接检查节点是否被更短路径替代。22 对搜索及 8 对观察器输出一致，seed 1007 两种顺序各少计算 10,000 次等价牌面键。
- 常规搜索分支只复制移动会改到的牌堆。22 对搜索及 8 对观察器输出一致，seed 1007 两种顺序的 Python 分配峰值均减少约 38%。三项优化在独立 seed 1101–1150 的 100 对搜索中保持动作和节点数一致，两种顺序的累计用时各减少约 10%。
- 统一回放历史数据后，训练区间 seed 1–50 原有胜局覆盖为 43 局。10,000 节点的对称搜索补齐了 seed 7 和 49，新增两条路径都可重新求解。
- `match_trace_datasets.py --match-total-rows` 已生成两份 4,689 行的对照数据。对照组覆盖 43 局，新增组覆盖 45 局，两组共享 4,281 条旧牌局对比样本。三个训练随机 seed（17、123、321）各完成一对五轮 v4 训练，已核对 checkpoint、训练划分及输入摘要。
- 在独立发牌 seed 1151–1200 上，组合评分、实际坐标、500 次落子及 32 步回退下的胜局为对照 12/150、扩展 11/150。相同设置在 seed 1201–1250 两组均为 8/150。两批合计对照 20/300、新增 19/300，平均归堆 8.94 和 8.64，39 条胜局全部通过回放。
- 三份重复组 checkpoint 已在训练发牌 seed 1–50 上提供 150 个失败末段决策。2,000 和 5,000 节点下分别有 21 和 24 对仅备选动作找到解，两档共 119 条解法已从原发牌回放。trace 的 `search_start_step` 支持从续搜牌面重新求解，并进入数据来源摘要。
- 5,000 节点档导出了 19 局的 24 条新增训练正例，全部通过逐行审计及续搜重跑，包括此前缺少轨迹的发牌 seed 17。两组各使用 4,713 条监督行和相同的 4,281 条对比数据。训练随机 seed 17、123、321 各完成五轮成对训练，已核对划分与输入摘要。训练内正例首选次数由 12/72 增至 14/72。
- 固定六份 checkpoint、组合评分、实际坐标、500 次落子及 32 步回退上限，在发牌 seed 1251–1300 得到 9/150 和 13/150 胜。相同设置在新发牌 seed 1301–1350 得到 8/150 和 11/150 胜。两批 41 条胜局均完成回放，7 场净增胜局中有 5 场来自训练随机 seed 321。
- 关闭回退后，同样两批牌局的对照组为 3/300 胜，新增组为 1/300 胜。开启 32 步回退分别额外解出 14 局和 23 局。
- 直接游玩评分和选步已复用合法动作列表，回退会延续原有候选排序。固定模型在 300 对游玩上复现完整动作和结果，合法动作枚举从 79,288 次降至 35,831 次。另验证了三种评分、两档回退和等价牌面判定。
- 在训练发牌 seed 1–50 上固定三份原采样 checkpoint，每份检查 150 对决策。已复现原 150 对，新增的 300 对有 29 对仅在备选动作后找到解。全部 335 条分支解法通过回放。
- 新增 28 条可重复求解的正例。两组共同加入发牌 seed 2 的一条正例，另 27 条按发牌做等量对照。两组各 4,741 条监督记录，共用 4,281 条无冲突对比样本。
- 三对五轮训练已完成。27 个新增决策牌面上，正确备选的首选次数由 9/81 增至 13/81。原 24 条共有正例的首选次数由 19/72 降至 16/72。
- 32 步回退下，发牌 seed 1351–1400 的两组胜局为 6/150 和 8/150，seed 1401–1450 为 5/150 和 9/150。同样六份模型关闭回退后，两组胜局合计为 1/300 和 0/300。两档共 29 条胜局通过回放。
- `compare_policy.py` 已统一配对游玩、逐局报告和胜局存档，支持按 checkpoint 记录严格检查与评估发牌的重叠。已用已有 checkpoint 复现 600 对游玩和 29 条胜局轨迹。
- 发牌 seed 1451–1500 在 16、32、64 步回退下，两组分别获胜 7 和 7 局、8 和 15 局、13 和 18 局。提高预算保留低预算全部胜局。
- 策略查重和回退点已复用求解器的牌堆复制逻辑。300 对游玩的动作和逐局结果一致，本机累计用时由 58.23 秒降到 27.80 秒。
- `learned_policy_eval.py` 和 `compare_policy.py` 已支持按归堆数一次性延长回退上限。发牌 seed 1501–1550 上，300 次实际游玩与离线选择的完整路径一致。两批独立发牌上阈值方案保留 19 个额外胜局中的 16 个，额外落子由 36,276 降到 11,905 次。
- `replay.py --reproduce-policy` 已可按记录设置和指定 checkpoint 重新运行策略游玩，分别验证动作和计数。新模型胜局记录 checkpoint SHA-256，重跑会在加载模型前核对。已用真实 checkpoint 验证匹配、拒绝不匹配和旧轨迹重跑，并核验了 311 条监督样本的来源。
- `report.py` 与 `experiment.py` 已接入模型选择性回退，文本、JSON 和 manifest 记录预算与阈值。已用真实 checkpoint 与一局端到端训练验证。
- 发牌 seed 1601–1650 的选择性回退对照中，组合评分 21/300 胜，仅模型评分 24/300 胜。45 条胜局均通过回放。下一步沿用六份 checkpoint 和设置，在发牌 seed 1651–1700 复核。
- 扩展监督数据时，记录生成预算、搜索模式和 seed 范围。几百或上千 seed 的采集先准备可复现脚本和摘要，再由用户手动启动。

## 协作与交付

每个里程碑以完整测试、可复核的实验结果和按需提交收尾。每完成 3 个可独立验收的推进步骤，集中维护一次。每项独立验证的功能改进、修复或实验各计一步，同一项工作的测试、提交和记录合计为一步。

维护时检查 README 的使用方式、交接文档的进度和实验记录的结论，并清理可重建、无引用且无正在运行任务使用的临时产物。用户牌局存档、实验数据、模型、trace 和报告留作复核。README 和文档使用简体中文，运行命令采用项目相对路径。

上次维护已更新 README、实验记录和交接文档，并检查临时文件。本轮已完成选择性回退下的首批评分对照，进度为 1/3 步。
