# AI 实验记录

本页只保留影响后续决策的实验结果。完整的模型、数据集、报告和 manifest 位于本机被 Git 忽略的 `experiments/` 和 `reports/`。当前工程状态和待办见[项目交接文档](project_handoff.md)。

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
- 5.56：从 outcome label 构建 57,698 行 value 原型数据，按 `(seed, state_key)` 统计有 3,720 个唯一状态，来自已解出的 37 个 seed。大量行属于 `generated_unexpanded`，其下游胜负仍未知。
- 5.57/5.57.1：训练器支持加载 value JSONL。v3 把动作评分、trace 进度和状态价值分成三个输出，状态价值分支的梯度独立于动作评分。
- 5.57.2/5.58：验证集按 seed 隔离，重复状态的 value 标签平均为单个目标。v4 让动作评分和 value loss 共享状态编码器，同时屏蔽实时游玩时无法获得的剩余解法步数。

## 已知限制

- 5.19 仍是效果参照。继续只调整现有 comparison 权重、重复回灌单条 learned 胜局 trace，或堆叠终局附近的负样本，都没有得到稳定收益。
- 历史 5.57 随机按行切分，验证状态也会出现在辅助训练数据里。当前训练器将验证 seed 从所有训练来源排除，并记录实际 value 取样次数与覆盖数。完整 1..50 的游玩汇总仍包含训练 seed，应结合留出牌局或后续独立测试解读。
- 求解器的 outcome/value 标签受搜索预算和搜索启发式影响；`unresolved`、`generated_unexpanded` 不能当作已证明的失败。当前数据主要来自 solver 能解出的局面，存在选择偏差。

## 5.58 对照复现

| 模型 | seed 1–50 胜局 | 平均归堆 | 独立 seed 51–100 胜局 | 平均归堆 |
| --- | ---: | ---: | ---: | ---: |
| 5.19 历史模型 | 1/50 | 5.44 | 0/50 | 3.26 |
| v4，value loss 0 | 1/50 | 5.22 | 0/50 | 3.50 |
| v4，value loss 0.1 | 0/50 | 4.64 | 2/50 | 5.06 |

两组 v4 的监督和 comparison 文件逐字节相同。30 个 seed 用于训练，7 个 seed 留作验证：13、22、24、25、30、31、50。两组各排除 687 行验证 seed 的 comparison 数据。value 组从 57,698 行中排除 11,263 行验证数据，剩余数据合并为 3,012 个唯一训练状态。5 轮共取样 15,060 次，覆盖全部唯一训练状态。

seed 1–50 上，关闭 value 时有 28 局循环、21 局无合法动作，seed 23 在 172 步获胜。启用 value 后有 28 局循环、22 局无合法动作。只看 7 个留出 seed 时，两组都为 0 胜，平均归堆分别是 4.71 和 5.14 张。独立 seed 51–100 上，value 组在 seed 90、96 各获一胜，分别走了 138 和 187 步。两组的表现随牌局集合变化，需要跨训练随机 seed 复核。

两组共用 1..50 seed、求解预算、训练随机 seed 123、`heuristic_bad` comparison 和 v4 模型。在项目目录执行：

~~~powershell
$ablationArgs = @('--seed-start', '1', '--seed-count', '50', '--max-nodes', '5000',
    '--max-depth', '200', '--hidden-size', '128', '--batch-size', '4', '--epochs', '5',
    '--progress-loss-weight', '0.1', '--comparison-negatives-per-sample', '1',
    '--comparison-negative-strategy', 'heuristic_bad', '--comparison-loss-weight', '0.1',
    '--training-seed', '123', '--validation-split', '0.2', '--device', 'cpu', '--report-format', 'json')
python experiment.py @ablationArgs --output-dir reports/5_58_value_ablation_s50/control
python experiment.py @ablationArgs --value-dataset experiments/solver_value_s50/value_dataset.jsonl --value-loss-weight 0.1 --output-dir reports/5_58_value_ablation_s50/value
~~~

报告中的每局结果和 manifest 中的 seed 划分可用于分别统计训练牌局、留出的验证牌局，以及没有进入监督数据的牌局。

独立牌局可用 `python learned_policy_eval.py --model <checkpoint> --seed-start 51 --seed-count 50 --device cpu --save-won-traces <目录>` 复核。本机结果保存在 `reports/5_58_value_ablation_s50/holdout_s51_100.json`，各胜局 trace 可用 `replay.py` 验证。

### 跨训练随机 seed 复核

seed 17、321 复用原始的监督和 comparison 输入，用各自的训练随机 seed 重新划分验证牌局。同一训练 seed 的两组共用划分，`--seed 123` 复用原模型。`train_policy.py` 的 batch、损失权重和其他超参数沿用上面的命令。

| 训练随机 seed | 独立牌局 | value 关闭，胜局 / 平均归堆 | value 开启，胜局 / 平均归堆 |
| ---: | --- | ---: | ---: |
| 123 | 51–100 | 0/50 · 3.50 | 2/50 · 5.06 |
| 123 | 101–150 | 0/50 · 4.18 | 0/50 · 3.98 |
| 17 | 51–100 | 0/50 · 3.68 | 0/50 · 3.24 |
| 17 | 101–150 | 0/50 · 4.70 | 0/50 · 3.76 |
| 321 | 51–100 | 0/50 · 3.60 | 0/50 · 4.06 |
| 321 | 101–150 | 0/50 · 3.76 | 0/50 · 4.10 |

两场胜利集中在同一个模型和同一个牌局区间，平均归堆的差异也随运行变化。保持 value loss 默认关闭，优先改善求解轨迹覆盖。本机重复实验保存于 `reports/5_58_value_ablation_s50/replicates/`。

## 求解器等价局面去重

在 seed 51–100、5,000 节点、深度 200 的固定预算下，启用 `--collapse-symmetries` 后保留了全部 34 局原有解法覆盖，另解出 seed 56、59、63、65、69、86、95。两个版本保存的 75 份胜局 trace 均已重新回放。

| 搜索模式 | 解出局数 | 平均扩展节点 | 平均生成节点 |
| --- | ---: | ---: | ---: |
| 原搜索 | 34/50 | 1,891.52 | 2,871.92 |
| 合并等价局面 | 41/50 | 1,347.76 | 2,167.62 |

~~~powershell
python benchmark.py --seed-start 51 --seed-count 50 --max-nodes 5000 --max-depth 200 --format csv --save-solved-traces reports/solver_symmetry_s51_100/control-traces
python benchmark.py --seed-start 51 --seed-count 50 --max-nodes 5000 --max-depth 200 --format csv --collapse-symmetries --save-solved-traces reports/solver_symmetry_s51_100/symmetry-traces
~~~

### 搜索状态复制

分析 seed 56 的求解调用发现，深度复制占约四分之三的采样耗时。搜索树内部现在只复制会变动的牌堆、空当和归堆容器，牌只被读取。输入牌局和交给 observer 的快照仍然独立。

固定 seed 为 1、2、23、51、56、63、85、96、100、137，预算仍为 5,000 节点、深度 200。基于提交 `61e0680`，前后两版每局交替运行顺序，共比较 20 组完整的求解结果、动作路径和节点计数，全部一致。

| 搜索模式 | 优化前累计耗时 | 优化后累计耗时 |
| --- | ---: | ---: |
| 原搜索 | 15.70 秒 | 4.77 秒 |
| 合并等价局面 | 13.17 秒 | 4.21 秒 |

耗时为本机单次配对测量。逐局记录位于 `reports/solver_layout_perf/comparison.json`。

优化后的求解器在新一批 seed 101–150 上用相同预算复核，原搜索解出 33/50，合并等价局面的搜索解出 37/50。在训练区间 seed 1–50，原搜索解出 37 局，合并等价局面解出 40 局。两份解集并集为 42 局，其中新增的训练 seed 是 11、21、23、38、40，只有原搜索解出的 seed 是 36、43。扩展数据可以保留已有的 37 份轨迹，并添加 5 份新轨迹。复核用的 CSV 和轨迹在 `reports/solver_symmetry_extended/`。

## 增加求解轨迹的策略对照

扩展组只加入 seed 11、21、23、38、40 的对称搜索轨迹，比原组多 588 条监督样本和 571 条 `heuristic_bad` 对比样本。共同牌局复用原轨迹、原监督样本和原比较样本。两组均用 v4、关闭 value loss，保留 5 轮训练与 5.58 的其他超参数。两组使用全部输入牌局训练（`--validation-split 0`），只用未参加训练的牌局进行直接游玩评估。

| 训练随机 seed | seed 51–100 原组 / 扩展组平均归堆 | seed 151–200 原组 / 扩展组平均归堆 |
| ---: | ---: | ---: |
| 17 | 3.28 / 3.28 | 3.70 / 3.84 |
| 123 | 3.32 / 3.44 | 3.40 / 3.48 |
| 321 | 3.58 / 4.04 | 3.92 / 3.80 |

唯一胜局来自训练随机 seed 321 的扩展组，在发牌 seed 90 用 131 步获胜，已回放。相同轮数下，扩展组随数据量增加有更多训练更新。新牌局区间全为 0 胜，下一阶段优先检验用模型辅助搜索的效果。本机数据哈希、训练参数、每局结果和胜局 trace 在 `reports/solver_trace_expansion/`。

## 模型辅助求解排序

使用轨迹扩展组训练随机 seed 321 的模型，在对称搜索中保留动作类别和撤回惩罚，之后由模型分数排序，余下的启发式规则处理同分。两组都用 seed 201–250、5,000 节点、深度 200。两组解出了完全相同的 40 局，80 份胜局路径均通过回放。模型排序平均扩展 1,360.70 个节点，启发式为 1,378.62 个。50 局累计用时从 22.72 秒增至 45.17 秒。

本次动作排序未带来覆盖收益。原型和逐局记录分别保存在本机 `reports/model_order_prototype.py` 和 `reports/solver_model_order_s201_250/`。

## 固定牌局配对评估

新保留的 seed 251–300 与此前训练和对照区间分开。两种模式使用 5,000 节点和深度 200，每局交替先跑的模式。使用 `python compare_solver.py --output-dir reports/solver_pair_251_300` 可复现这轮设置。

| 搜索模式 | 解出局数 | 平均扩展节点 | 平均求解耗时 |
| --- | ---: | ---: | ---: |
| 原搜索 | 29/50 | 2,368.14 | 1.568 秒 |
| 合并等价局面 | 40/50 | 1,526.92 | 1.289 秒 |

合并等价局面的搜索保留了原模式解出的 29 局，另解出了 11 局。69 份胜局轨迹全部回放验证通过。耗时来自本机单次配对运行，逐局计数、运行顺序和 trace 路径见 `reports/solver_pair_251_300/comparison.json`。

### 避免探测等价空位

对称搜索在没有 observer 时只探测搜索顺序中第一个等价空位，并跳过把整列搬到空列的等价局面。使用 observer 时继续记录各候选动作及其实际坐标。选用提交 `58abd5a` 作为参照，在 seed 251–300 上交替运行优化前后代码。全部 50 局的完成原因、动作路径、扩展和生成节点数、最大队列大小一致，40 份胜局可回放。本机累计求解耗时从 41.56 秒降至 38.24 秒，逐局记录位于 `reports/solver_skip_equivalent_destinations/comparison.json`。

### 桌面版节点预算

在 seed 251–300 上保持深度 200，轮换三个节点预算的运行顺序，并分别验证胜局轨迹。P90 取当轮 50 次求解耗时中按升序排列的第 45 个值。

| 节点预算 | 解出局数 | 耗时中位数 | P90 耗时 |
| ---: | ---: | ---: | ---: |
| 2,000 | 30/50 | 0.33 秒 | 0.89 秒 |
| 5,000 | 40/50 | 0.34 秒 | 1.99 秒 |
| 10,000 | 44/50 | 0.33 秒 | 4.10 秒 |

10,000 节点的新增解局是 seed 273、286、296、299。三个档位共 114 份胜局轨迹通过回放。桌面版默认使用 5,000 节点，用尽后可以手动重试到 10,000 节点。已在 seed 273 通过真实 Tkinter 窗口验证单步提示、104 步胜局播放和 trace 保存。逐局耗时和路径见 `reports/solver_budget_251_300/budget_comparison.json`。

`replay.py --reproduce-search` 在默认的回放验证后重新求解。已验证原模式 seed 1 和对称模式 seed 273 都能重现保存的动作序列。将后者记录的预算调为 5,000 后，保存的动作仍可回放，重新求解报告节点耗尽与路径不一致。

### 数据集中的轨迹来源

使用固定配对基准中 seed 251 的两条同名胜局轨迹做来源核验。两个模式的动作序列不同，原始轨迹早于搜索模式字段。监督数据保留各自的摘要和已知预算，对比数据以摘要和步号引用原样本。全部 232 条监督行和 224 条对比行通过审计。只提供原模式的轨迹时，审计分别报告 115 条、111 条缺少对应来源，并以非零状态退出。记录见 `reports/trace_provenance_smoke/`。

### 同一局面的多条胜局轨迹

从 seed 1–50 的原搜索和对称搜索胜局重建了 3,720 条和 4,083 条监督样本。两组共有 35 个发牌 seed，按 seed 和保留列及空当位置的牌面比较，共有 3,491 个重叠局面，其中 2 个出现不同的获胜动作。合并两组原始数据会得到 7,803 行、4,312 个不同牌面。以训练 seed 123 和 `heuristic_bad` 构建的 7,510 条对比中，有 1 条将同一牌面上已知能走向获胜的另一动作选为负例。可用 `analyze_action_overlap.py --first <原搜索 JSONL> --second <对称搜索 JSONL>` 重算，结果见 `reports/multi_solution_s50/overlap.json`。

启用 `--exclude-known-winning-actions` 后，生成时排除了 4 次已知获胜动作候选。对比样本仍为 7,510 条，已知获胜动作成为负例的数量降为 0。结果见 `reports/multi_solution_s50/filtered_overlap.json`。

### 每个发牌 seed 等量的多路径对照

两组都使用 42 个发牌 seed 和 7,803 行，每个 seed 的行数相同。多轨迹组按原搜索文件、对称搜索文件的顺序拼接。重复单路径组保留原搜索的行，并在两种搜索都解出的牌局中，用同一 seed 的原搜索行依次替换对称搜索行。替换顺序由 `random.Random(发牌 seed)` 对该局原搜索行打乱后循环得到。只有对称搜索解出的牌局在两组中共用同一条胜局。重复单路径组有 4,308 个不同牌面，多轨迹组有 4,312 个。

三对模型分别用训练随机 seed 17、123、321，使用 128 隐藏维度、5 轮、batch 4、CPU 和 `--validation-split 0.2`。两组仅训练动作模仿，每对共享 34 个训练 seed 和 8 个验证 seed，双方各自的训练和验证行数也相同。直接游玩使用独立的 seed 301–350。

| 训练随机 seed | 重复单路径胜局 / 平均归堆 | 多轨迹胜局 / 平均归堆 |
| ---: | ---: | ---: |
| 17 | 0/50 · 3.40 | 0/50 · 3.74 |
| 123 | 0/50 · 3.56 | 0/50 · 3.86 |
| 321 | 0/50 · 3.52 | 0/50 · 3.64 |

多轨迹组平均归堆多 0.12–0.34 张，六个模型在该区间均为 0 胜。这两路搜索产生的牌面高度重合。后续先尝试能实质改变轨迹的搜索优先级，再衡量新增轨迹覆盖与策略表现。数据哈希、训练划分和逐局结果在 `reports/multi_solution_s50/`，汇总为 `matched_experiment_summary.json`。

### 不同搜索优先级的十局预试

预先取 seed 1、6、11、16、21、26、31、36、41、46，每种排序均使用对称去重、5,000 节点和深度 200。四种方案共用原始牌面分值，只改变优先顺序。归堆数始终排首位，其后分别试验提前考虑空当和空列、提前考虑低牌压埋分数、提前考虑路径深度。所有找到的轨迹均可回放。

| 排序 | 解出局数 | 胜局覆盖的不同牌面 | 默认排序未覆盖的牌面 |
| --- | ---: | ---: | ---: |
| 默认 | 9/10 | 957 | 0 |
| 空位优先 | 3/10 | 311 | 301 |
| 低牌压埋优先 | 7/10 | 735 | 641 |
| 路径深度优先 | 5/10 | 424 | 399 |

以低牌压埋优先进入扩大验证。统计按发牌 seed 和保留列、空当位置的实际牌面进行。完整排序分量顺序与逐局结果见 `reports/solver_order_pilot/pilot.json`。

### 低牌压埋优先的 50 局配对验证

两种排序都用对称搜索、5,000 节点和深度 200，每个发牌 seed 交替先跑的排序。训练区间包含十局预试所用的牌局，另用固定的 seed 251–300 验证求解覆盖。两组默认排序的胜局与历史记录逐条匹配，全部 134 份胜局轨迹均通过回放。

| 发牌 seed | 默认解出 | 低牌压埋优先解出 | 仅低牌压埋优先解出 | 新增不同牌面 | 两种排序都解出的牌局内新增牌面 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–50 | 40/50 | 34/50 | 2 | 3,428 | 3,166 |
| 251–300 | 40/50 | 20/50 | 2 | 2,035 | 1,815 |

seed 1–50 中，两种排序共解出 42 局；32 局两种排序都能解出，32 条胜局路径均不同。训练集共 7,757 条样本，按实际牌面去重后有 7,511 个不同牌面，两个来源都见过的 246 个牌面中有 35 个出现不同的获胜动作。默认负采样在这组数据中产生 9 条已知获胜动作的负例。低牌压埋优先用于补充监督轨迹，桌面版和 CLI 默认继续使用原排序。

~~~powershell
python benchmark.py --seed-start 1 --seed-count 50 --max-nodes 5000 --max-depth 200 --collapse-symmetries --save-solved-traces reports/solver_priority_reproduced/default
python benchmark.py --seed-start 1 --seed-count 50 --max-nodes 5000 --max-depth 200 --collapse-symmetries --search-priority buried-first --save-solved-traces reports/solver_priority_reproduced/buried-first
~~~

逐局结果见 `reports/solver_priority_train_s50/comparison.json` 与 `reports/solver_priority_holdout_s50/comparison.json`。两个训练子集都通过来源审计，动作差异见 `reports/solver_priority_train_s50/label_overlap.json`。下一轮可在每个发牌 seed 样本量相同的前提下比较单路重复与两种排序混合的训练效果。

### 等量监督与共用对比数据

`match_trace_datasets.py` 基于这两份已审计的数据生成重复单路组与多轨迹组。两组各有 42 个发牌 seed、7,757 行，每个 seed 的行数一致。单路组保留默认轨迹，新增位置用同一 seed 的默认行按确定性打乱顺序循环填充。只由替代排序解出的两个 seed 在两组共用该路径。不同牌面数分别为 4,345 和 7,511。

先在合并数据上用 `heuristic_bad` 和随机 seed 123 选负例，排除已知获胜动作，再仅保留两组都使用的轨迹所派生的对比样本。两组共用同一个 4,187 行文件，来源审计全部通过，未发现已知获胜动作负例。构建命令和产物如下。

~~~powershell
python match_trace_datasets.py --primary reports/solver_priority_train_s50/default.jsonl --alternative reports/solver_priority_train_s50/buried-first.jsonl --output-dir reports/solver_priority_matched_s50
~~~

### 差异更大的多轨迹训练

使用上面的等量数据，训练 seed 17、123、321 的三对模型。每对共用 34 个训练 seed 和 8 个验证 seed，训练、验证与可用对比行数均相等。模型用 CPU、128 隐藏维度、batch 4、5 轮和学习率 0.001，对比损失权重 0.1，进展与 value 损失权重均为 0。两组都在全新的发牌 seed 351–400 直接游玩，每局上限 500 步。

| 训练随机 seed | 重复单路径胜局 / 平均归堆 | 多轨迹胜局 / 平均归堆 |
| ---: | ---: | ---: |
| 17 | 2/50 · 6.22 | 0/50 · 4.54 |
| 123 | 0/50 · 4.02 | 0/50 · 3.76 |
| 321 | 0/50 · 4.06 | 0/50 · 4.42 |

重复单路径组的两场胜利来自 seed 390、393，轨迹均已回放。多轨迹组在这一批牌局上没有增加胜局，三组平均归堆的变化方向不一致。数据清单、训练参数、逐局结果和模型在 `reports/solver_priority_matched_s50/`。

### 第二组独立牌局复核

用同一批六个模型跑 seed 401–450，保持每局 500 步。

| 训练随机 seed | 重复单路径胜局 / 平均归堆 | 多轨迹胜局 / 平均归堆 |
| ---: | ---: | ---: |
| 17 | 0/50 · 4.34 | 0/50 · 3.94 |
| 123 | 0/50 · 4.54 | 0/50 · 4.40 |
| 321 | 0/50 · 4.28 | 0/50 · 4.32 |

合计两组独立牌局，重复单路径组 2/300 胜、平均归堆 4.58，多轨迹组 0/300 胜、平均归堆 4.23。六个模型的 600 次游玩中，有 378 次因缺少可走到未访问牌面的动作而结束。下一步单独检验按等价牌面记录已访问状态的影响，继续使用相同的模型和步数上限。复核结果见 `reports/solver_priority_matched_s50/runs/*/replication.json` 与 `two_cohort_summary.json`。

### 等价牌面访问记录

固定上述六个模型、seed 351–450 与每局 500 步。按实际坐标重跑的 600 局均与历史逐局结果完全一致。另一组只改变已访问牌面的判定，交换空当或列的位置视为同一牌面。

| 已访问牌面判定 | 胜局 | 平均归堆 | 平均步数 | 因循环结束 |
| --- | ---: | ---: | ---: | ---: |
| 实际坐标 | 2/600 | 4.403 | 29.03 | 378 |
| 合并等价牌面 | 2/600 | 4.380 | 27.54 | 375 |

共有 34 对游玩的步数或结果改变，其中 7 局归堆不同，3 局结束原因不同。两组的胜局牌局一致，四份胜局轨迹均可回放。等价去重继续作为可选评估方式。明细见 `reports/learned_visited_symmetry/summary.json`。
