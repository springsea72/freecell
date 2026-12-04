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

### 训练 seed 123 的标准配对归档

用原 checkpoint 在 CPU 复算独立 seed 51–100，采用组合评分、实际牌面坐标、每局最多 500 步和零回退。严格核对了两份 checkpoint 的监督训练、验证、对比及价值训练 seed，均与评估发牌无重叠。两组共 100 条逐局记录与历史记录全部匹配，包括结局、步数、归堆数和访问牌面数。

关闭与启用价值损失的模型分别胜 0 和 2 局，平均归堆分别为 3.50 和 5.06。启用组在 seed 90 与 96 的 138 步和 187 步动作与历史轨迹逐步一致，现行核验器也精确重跑了这两条胜局。配对胜率差为 4 个百分点，双侧精确 McNemar p 值为 0.50。该轮复算用于核对历史记录，跨训练随机 seed 的结果见下节。

~~~powershell
python compare_policy.py --control-model reports/5_58_value_ablation_s50/control/models/policy.pt --candidate-model reports/5_58_value_ablation_s50/value/models/policy.pt --seed-start 51 --seed-count 50 --max-steps 500 --max-backtracks 0 --scoring combined --device cpu --require-holdout --output-dir reports/5_58_value_standard_archive/s51_100
python verify_policy_comparison.py --report reports/5_58_value_standard_archive/s51_100/comparison.json --reproduce-wins --device cpu --output reports/5_58_value_standard_archive/s51_100/verification.json
~~~

历史报告、旧胜局和新归档的摘要及逐项匹配结果保存在 `reports/5_58_value_standard_archive/s51_100/historical_match.json`。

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

训练 seed 17 和 321 的四份 checkpoint 在 CPU 按原设定复算发牌 seed 51–100，共 200 条游玩记录与历史逐字段一致。两对模型均为 0 对 0 胜。每对模型的训练、验证和比较训练划分与历史记录一致，全部四类输入 seed 均通过评估发牌隔离检查。

将两份标准报告与训练 seed 123 的报告一起核验汇总。50 个不同发牌各有三次配对，共 150 次配对。关闭和启用价值损失两侧分别获得 0 胜和 2 胜，胜局仍集中在训练 seed 123 的发牌 90 和 96。每个发牌等权时，平均配对胜率差为 1.33 个百分点。文件位于 `reports/5_58_value_standard_archive/s51_100_seed_17/`、`reports/5_58_value_standard_archive/s51_100_seed_321/` 和 `reports/5_58_value_standard_archive/summary_s51_100.json`。

~~~powershell
foreach ($trainingSeed in 17, 321) {
    $models = "reports/5_58_value_ablation_s50/replicates/$trainingSeed"
    $archive = "reports/5_58_value_standard_archive/s51_100_seed_$trainingSeed"
    python compare_policy.py --control-model "$models/control.pt" --candidate-model "$models/value.pt" --seed-start 51 --seed-count 50 --max-steps 500 --max-backtracks 0 --scoring combined --device cpu --require-holdout --output-dir $archive
    python verify_policy_comparison.py --report "$archive/comparison.json" --reproduce-wins --device cpu --output "$archive/verification.json"
}
python summarize_policy_comparisons.py --comparison reports/5_58_value_standard_archive/s51_100/comparison.json --comparison reports/5_58_value_standard_archive/s51_100_seed_17/comparison.json --comparison reports/5_58_value_standard_archive/s51_100_seed_321/comparison.json --verify-archives --output reports/5_58_value_standard_archive/summary_s51_100.json
~~~

同三对 checkpoint 复算发牌 seed 101–150。每对使用相同的组合评分、坐标判定和 500 次落子上限，零回退。该区间 300 条游玩记录与历史逐字段匹配，三对 checkpoint 都是 0 对 0 胜，各对的归堆均值与上表一致。

六份标准报告通过归档核验后一起汇总。seed 51–150 共 100 个不同发牌，每个发牌对应三对 checkpoint，合计 300 次配对。关闭和启用价值损失分别为 0/300 和 2/300 胜，平均归堆 3.90 和 4.03。按发牌等权的平均配对胜率差为 0.67 个百分点。启用组的两胜均来自训练 seed 123 的第一批发牌。该复算结果延续上表中不同训练 seed 和评估区间的波动。

~~~powershell
$standard = 'reports/5_58_value_standard_archive'
$original = 'reports/5_58_value_ablation_s50'
foreach ($trainingSeed in 123, 17, 321) {
    if ($trainingSeed -eq 123) {
        $control = "$original/control/models/policy.pt"
        $value = "$original/value/models/policy.pt"
    } else {
        $control = "$original/replicates/$trainingSeed/control.pt"
        $value = "$original/replicates/$trainingSeed/value.pt"
    }
    $archive = "$standard/s101_150_seed_$trainingSeed"
    python compare_policy.py --control-model $control --candidate-model $value --seed-start 101 --seed-count 50 --max-steps 500 --max-backtracks 0 --scoring combined --device cpu --require-holdout --output-dir $archive
    python verify_policy_comparison.py --report "$archive/comparison.json" --reproduce-wins --device cpu --output "$archive/verification.json"
}
$sourceArgs = foreach ($archive in 's51_100', 's51_100_seed_17', 's51_100_seed_321', 's101_150_seed_123', 's101_150_seed_17', 's101_150_seed_321') {
    '--comparison'
    "$standard/$archive/comparison.json"
}
python summarize_policy_comparisons.py @sourceArgs --verify-archives --output "$standard/summary_s51_150.json"
~~~

六份报告的核验记录摘要及两区间的匹配计数保存在 `reports/5_58_value_standard_archive/audit_s51_150.json`。

带来源摘要的 `reports/5_58_value_standard_archive/summary_s51_150_with_fingerprints.json` 与历史汇总的全部原有字段一致。可用下面的命令重验六份源报告及其模型和胜局轨迹，并重算 100 个发牌的 300 次配对。历史汇总仍可用于核对早期结果。

~~~powershell
python summarize_policy_comparisons.py --verify-summary reports/5_58_value_standard_archive/summary_s51_150_with_fingerprints.json --verify-archives
~~~

使用 `verify_policy_comparison.py --reproduce-all-games --device cpu` 逐份独立重跑六份标准报告。600 条游玩的原始记录均与重跑结果匹配，包含 598 条未获胜记录。seed 90 与 96 的 138 步和 187 步胜局也通过完整动作比较。六份 `full_reproduction.json` 均绑定各自来源报告的字节数和 SHA-256，其摘要与两条胜局的归档路径保存在 `reports/5_58_value_standard_archive/full_reproduction_s51_150.json`。

~~~powershell
python verify_policy_comparison.py --report reports/5_58_value_standard_archive/s51_100/comparison.json --reproduce-all-games --device cpu --output reports/5_58_value_standard_archive/s51_100/full_reproduction.json
~~~

### 两场胜局的首次走法分歧

固定训练 seed 123 的原两份 checkpoint，用 CPU 单线程按归档的组合评分、实际坐标、零回退和 500 步上限重跑发牌 seed 90、96。四条原始游玩的结局和计数与归档一致，两场胜局的动作序列也完全一致。

| 发牌 seed | 首次分歧 | 原走法（对照组 / 价值组） | 对照组换一步后的结果 | 价值组换一步后的结果 |
| ---: | ---: | --- | --- | --- |
| 90 | 第 3 步 | 7♥ 入空当 / 7♦ 入同一空当 | 循环终止，20 步，归堆 2 张 | 无合法动作，20 步，归堆 2 张 |
| 96 | 第 18 步 | 9♥ 移到另一列 / 空当中的 5♦ 移到列 | 循环终止，139 步，归堆 14 张 | 循环终止，66 步，归堆 11 张 |

两组分别把自己的走法排在第一。对照组把价值组的走法均排在第二，价值组把对照组的走法分别排在第三及第二。纯模型分数和组合分数对这两种走法给出的名次一致。分歧处的合法动作数分别为 29 和 4，其后继牌面均未访问。

交换实验从发牌开始，沿用原模型和访问记录，仅在首次分歧位置采用另一组的走法，然后恢复原模型的排序，同时扣除已走步数。价值组交换一步后失去两场原本用 138 和 187 步赢下的牌局，对照组采用两步候选走法后也未获胜。在这两局中，价值组的首次不同走法影响了自己的获胜结果，但单独移交这一手不足以让对照组获胜。本次样本按原有胜局选取，结果的适用范围是这两个发牌和两份固定 checkpoint。

~~~powershell
python -B -m benchmarks.policy_first_divergence --report reports/5_58_value_standard_archive/s51_100/comparison.json --seeds 90 96
~~~

输出 JSON 包含源报告及模型摘要、分歧牌面、两种走法的分数和原始及交换后的完整路径。同环境两次运行的输出逐字节一致。另逐步核对了八条路径的合法走法、访问牌面、归堆张数与终止原因。详见 `reports/5_58_value_standard_archive/first_divergence_s90_96/audit.json`。

### 同一模型对在完整 50 局留出组的复核

沿用相同 checkpoint、评分和预算，重跑发牌 seed 51–100 的全部 100 条原始游玩记录。9 局两侧的动作序列完全相同，保留在全组汇总。其余 41 局的首次分歧在第 1 到第 41 步之间，中位数为第 6 步。只对这 41 局分别交换第一处分歧动作。

| 模型 | 原始胜局（50 局） | 交换前 → 后胜局（同 41 局） | 交换后平均归堆变化 | 归堆增加 / 持平 / 减少 |
| --- | ---: | ---: | ---: | ---: |
| 对照组 | 0 | 0 → 0 | +0.07 张 | 5 / 30 / 6 |
| 价值组 | 2 | 2 → 0 | −2.00 张 | 7 / 30 / 4 |

对照组有 5 局从循环终止变为无合法动作，另有 5 局反向变化。价值组有 6 局从循环终止变为无合法动作，3 局反向变化，原两场胜局各转成其中一种失败。价值组的归堆总变化为 −82 张，其中 seed 90 和 96 合计 −91 张，其余 39 局合计 +9 张。该结果覆盖训练 seed 123 的这对 checkpoint 和这一批留出发牌。

~~~powershell
python -B -m benchmarks.policy_first_divergence --report reports/5_58_value_standard_archive/s51_100/comparison.json --all-deals
~~~

全部 100 条原始路径和 82 条交换路径均逐步核验，两场原胜局及上一轮的两个诊断逐字段一致。另用单独的 seed 53 检查只有相同路径的汇总。完整报告重复运行逐字节一致，核验摘要在 `reports/5_58_value_standard_archive/first_divergence_s51_100/verification.json`。

### 六份标准归档的单步交换复核

同一实验已覆盖训练 seed 17、123 和 321 的两批留出发牌。100 个不同发牌共形成 300 次配对，其中 54 次的完整走法相同、246 次有分歧。首次分歧的中位数为第 5 步。每一行的平均归堆变化及交换后胜局均在同一批有分歧的发牌上计算。

| 训练 seed | 发牌 seed | 有分歧 | 首次分歧中位步 | 对照组归堆变化 | 价值组归堆变化 | 价值组胜局（前 → 后） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 123 | 51–100 | 41 | 6 | +0.07 | −2.00 | 2 → 0 |
| 123 | 101–150 | 38 | 6 | −0.13 | +0.68 | 0 → 0 |
| 17 | 51–100 | 39 | 5 | −0.33 | +0.64 | 0 → 0 |
| 17 | 101–150 | 40 | 6 | −0.33 | +0.55 | 0 → 0 |
| 321 | 51–100 | 43 | 5 | 0.00 | −0.40 | 0 → 0 |
| 321 | 101–150 | 45 | 5 | +0.62 | +0.82 | 0 → 1 |

246 次交换前后，对照组均为 0 胜，归堆总数相同。价值组失去 seed 90 和 96 两场胜局，在训练 seed 321 的发牌 seed 117 新增一胜。该局原走法在 37 步、归堆 12 张时循环终止。第 4 步使用对照组选择的 J♠ 入空当，代替价值组原选的 Q♠ 入同一空当，后续按价值模型继续游玩，于第 255 步获胜。J♠ 在该价值组的组合评分中排第二。价值组跨六份归档的平均归堆变化为 +0.04 张。它在交换前未获胜的 244 次配对中合计多归堆 102 张。上述结果使用三对固定 checkpoint 和相同的发牌集合，交换后的结果取决于发牌及对应模型。

逐份核对了源报告、checkpoint 摘要和发牌隔离记录。六份诊断分别运行两次，输出逐字节一致。600 条原始路径和 492 条交换路径均从发牌逐步重放，独立核对合法性、访问记录、归堆和终止原因。两条原胜局与归档 trace 完全一致。联合汇总记录每份报告的路径及摘要，并按训练 seed 和发牌区间列出终止原因变化。详见 `reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json`。

~~~powershell
$archive = 'reports/5_58_value_standard_archive'
$output = 'reports/5_58_value_standard_archive/first_divergence_replay'
New-Item -ItemType Directory -Force -Path $output | Out-Null
foreach ($group in 's51_100', 's51_100_seed_17', 's51_100_seed_321', 's101_150_seed_123', 's101_150_seed_17', 's101_150_seed_321') {
    python -B -m benchmarks.policy_first_divergence --report "$archive/$group/comparison.json" --all-deals > "$output/$group.json"
    if ($LASTEXITCODE -ne 0) { throw "诊断失败，归档 $group" }
}
~~~

### 导出并重现单步交换胜局

发牌 seed 117 的 255 步胜局已导出为 `reports/5_58_value_standard_archive/first_divergence_s51_150/intervention_traces/candidate/seed_000117.json`。trace 在 `policy_play.intervention` 记录第 4 步和 J♠ 入空当，并绑定训练 seed 321 的价值模型 SHA-256。重跑从原发牌开始，原模型逐步生成干预前后的走法，使用同一套合法动作、访问记录和 500 步预算。走法匹配和计数匹配均通过。

~~~powershell
$comparison = 'reports/5_58_value_standard_archive/s101_150_seed_321/comparison.json'
$output = 'reports/5_58_value_standard_archive/seed117_intervention'
python -B -m benchmarks.policy_first_divergence --report $comparison --seeds 117 --save-swapped-wins $output
if ($LASTEXITCODE -ne 0) { throw '胜局导出失败' }
$model = (Get-Content -Raw -Encoding UTF8 $comparison | ConvertFrom-Json).checkpoints.candidate.path
python -B replay.py "$output/candidate/seed_000117.json" --reproduce-policy --model $model
~~~

改写干预步号或走法后，核验在加载模型前定位到动作不符。把干预移到第 3 步并改用与轨迹相符的走法，或移除干预记录，两种副本均重跑到原来的 37 步失败结果，路径比对返回失败。换用另一份 checkpoint 也会被摘要校验拒绝。普通模型胜局 seed 90 和 96 继续精确复现。六份首次分歧报告在改用同一套干预重跑逻辑后，600 条原始及 492 条交换路径与旧报告逐字节一致。见 `reports/5_58_value_standard_archive/first_divergence_s51_150/intervention_traces/verification.json` 及同批归档的 `intervention_evaluator_regression.json`。

查看 seed 117 的干预前牌面时可用 `--at-step before-intervention`，由 trace 的第 4 步干预记录自动定位到第 3 步。桌面启动和终端导出都已用原 trace 验证，保存结果与数字步号和桌面按钮一致。续搜 trace 则可用 `--at-step search-start`，例如 seed 137 的第 5 步。详见 `reports/trace_named_steps/verification.json`。

### 三场胜负变化的分歧后继续搜

从诊断归档重放 seed 90、96 和 117 的共同前缀。每局分别落下两组模型在首次分歧时的走法，得到两个归堆数相同、在列和空当交换后仍不等价的后继。六个后继均以相同参数重新搜索，启用对称去重，使用默认排序和深度 200。500 节点档全部耗尽预算。2,000 节点档全部解出，5,000 节点档复现相同的续走动作及搜索计数。

| 发牌 seed | 从第几步落子后续搜 | 对照组走法的展开数 | 价值组走法的展开数 | 对照组 / 价值组走法的续走步数 |
| ---: | ---: | ---: | ---: | ---: |
| 90 | 3 | 116 | 84 | 90 / 81 |
| 96 | 18 | 72 | 153 | 71 / 72 |
| 117 | 4 | 242 | 101 | 94 / 82 |

表中展开数取 2,000 和 5,000 节点档的相同结果。seed 90 的策略胜局对应展开较少的分支。seed 96、117 的策略胜局对应展开较多的分支。在这三个发牌上，两种首次分歧走法之后都存在获胜路径。实际展开数反映这套搜索排序在这六个起点上的表现。

~~~powershell
python -B -m benchmarks.policy_divergence_search --summary reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json --output-dir reports/5_58_value_standard_archive/first_divergence_s51_150/successor_search_reproduction
~~~

18 次搜索均独立重跑。12 份胜局 trace 记录从分歧动作落下后续搜，分别经 `replay.py --reproduce-search` 核对。再次生成的 12 份 trace 逐字节一致，报告也逐字段一致，来源引用按各自输出位置解析。摘要不符的来源被拒绝，已有输出目录中的报告保持原样。详见 `reports/5_58_value_standard_archive/first_divergence_s51_150/successor_search/verification.json`。

### 首批留出组全部分歧的后继续搜

训练 seed 123 的发牌 seed 51–100 有 41 局出现首次分歧，全部进入续搜对照。其余 9 局的完整动作序列相同。两侧归堆数均相同的分组有 41 对，归堆数不同的分组为空。所有后继均通过合法动作检查，也确认每对的两个后继在列和空当交换后仍不等价。一个额外回归用 seed 56 的真实合法动作构造归堆数为 1 和 0 的两个后继，验证两侧都能保留并完成搜索。

| 每侧节点预算 | 对照组走法解出 | 价值组走法解出 | 两侧均解出 | 仅对照 / 仅价值 | 展开差均值 / 中位数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 0 | 0 | 0 | 0 / 0 | — |
| 2,000 | 19 | 20 | 13 | 6 / 7 | +53.15 / +3 |
| 5,000 | 28 | 24 | 21 | 7 / 3 | −174.67 / +1 |

展开差在每一档两侧均解出的牌局中计算，为价值组走法的实际展开数减去对照组走法的实际展开数。5,000 节点档的 21 对中，价值组走法有 9 对展开较少、12 对较多。seed 80、88、91 分别少展开 2,057、1,472、1,421 个节点，拉低了均值。结果覆盖一个训练 seed 的留出组，每个分支均获得表中列出的完整预算。

~~~powershell
python -B -m benchmarks.policy_divergence_search --summary reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json --group 123 51 --output-dir reports/5_58_value_standard_archive/first_divergence_s51_150/successor_search_s51_100_reproduction
~~~

246 次搜索及分组汇总均独立重算，91 份胜局 trace 从记录的分歧后继精确重跑。上一轮的三组报告及其 12 份轨迹也通过回归。详见 `reports/5_58_value_standard_archive/first_divergence_s51_150/successor_search_s51_100_seed_123/verification.json`。

### 固定总预算的直接续搜与平分续搜

沿用训练 seed 123 首批留出组的 41 个分歧牌面。直接方案从共同牌面开始，使用 2,000 或 5,000 节点。平分方案在两个已记录的分歧后继分别用 1,000 或 2,500 节点，两支均执行，至少一支解出即计为该局成功。两种方案均采用默认排序和对称去重。共同牌面之后的总深度上限均为 200 步，平分方案的分歧动作占一步，因此后继搜索深度上限为 199。

| 总节点预算 | 直接解出 | 平分解出 | 都解出 | 仅直接 / 仅平分 | 直接 / 平分实际展开总数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 24/41 | 11/41 | 10 | 14 / 1 | 30,968 / 32,551 |
| 5,000 | 30/41 | 26/41 | 23 | 7 / 3 | 62,681 / 69,651 |

在这批牌面上，直接搜索在两个预算档都解出了更多牌局，实际展开总数也更少。平分方案在 2,000 节点档独有 seed 94，在 5,000 节点档独有 seed 51、94、98。展开量统计覆盖全部 41 局，平分方案计入两个分支的展开总数。使用的是归档中已经获得的两种走法。

~~~powershell
python -B -m benchmarks.policy_divergence_search --summary reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json --group 123 51 --compare-total-budgets --output-dir reports/5_58_value_standard_archive/first_divergence_s51_150/fixed_total_reproduction
~~~

246 次搜索的节点及深度约束、结束原因、计数和路径均独立重算。112 份胜局 trace 按各自记录的起点和预算精确重跑。此前两种逐分支预算报告逐字段复现，103 份原 trace 逐字节一致。详见 `reports/5_58_value_standard_archive/first_divergence_s51_150/fixed_total_s51_100_seed_123/verification.json`。

### 固定 5,000 节点的两阶段续搜

在同一批 41 个共同牌面上，首轮直接搜索 2,500 节点。首轮解出即结束本局。首轮失败则从两个已记录的分歧后继各搜 1,250 节点，两支均执行。对称去重和默认排序沿用前一轮设置。从共同牌面起最多 200 步，后继搜索深度上限为 199。

| 方案 | 解出局数 | 实际展开总数 |
| --- | ---: | ---: |
| 直接搜 5,000 节点 | 30/41 | 62,681 |
| 两个后继各搜 2,500 节点 | 26/41 | 69,651 |
| 先直接搜 2,500，失败后两支各搜 1,250 | 27/41 | 58,957 |

两阶段方案首轮解出 25 局，剩余 16 局进入后继搜索，补回 seed 51 和 94。相对直接方案，两阶段方案新增 2 局、少解出 5 局。相对平分方案，两阶段方案新增 seed 61、84，少解出 seed 98。5,000 节点档平分方案原有的三条独有解中，两阶段方案保留了 seed 51、94。首轮和后继分别实际展开 37,724 和 21,233 个节点。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group 123 51 --staged-against "$archive/fixed_total_s51_100_seed_123/comparison.json" --output-dir "$archive/staged_reproduction"
~~~

对两阶段方案的 73 次搜索和 27 份胜局 trace 独立重跑，逐局核对预算、首轮成功后结束、展开计数和完整动作序列。另用副本验证来源摘要不同、缺少发牌、改变平分预算都会在搜索前返回失败。既有固定总预算报告及 112 份胜局 trace 通过回归。见 `reports/5_58_value_standard_archive/first_divergence_s51_150/staged_s51_100_seed_123/verification.json`。

### 第二批留出牌面的固定总预算复核

仍用训练 seed 123 的同一对模型，保留发牌 seed 101–150 的全部 38 个首次分歧牌面。第二批 12 局走法完全相同。三种搜索方案沿用 5,000 节点总上限、默认排序、对称去重和从共同牌面起最多 200 步。表中每格显示解出局数和实际展开总数。

| 发牌 seed | 分歧牌面 | 直接 | 平分 | 两阶段 |
| --- | ---: | ---: | ---: | ---: |
| 51–100 | 41 | 30 / 62,681 | 26 / 69,651 | 27 / 58,957 |
| 101–150 | 38 | 29 / 45,934 | 28 / 57,956 | 27 / 50,007 |

直接搜索在两批均解出最多。第一批两阶段的展开量最少，第二批直接搜索的展开量最少。第二批两阶段首轮解出 23 局，余下 15 局中有 4 局通过后继搜索解出。和直接方案配对，有 25 局都解出、4 局仅直接解出、2 局仅两阶段解出。第二批平分的三条独有解中，两阶段保留 seed 137、138，遗漏 seed 150。两批合计 79 个分歧牌面，直接解出 59 局，平分和两阶段各解出 54 局。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
$fixed = "$archive/fixed_total_s101_150_reproduction"
python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group 123 101 --compare-total-budgets --output-dir $fixed
if ($LASTEXITCODE -ne 0) { throw '固定总预算对照失败' }
python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group 123 101 --staged-against "$fixed/comparison.json" --output-dir "$archive/staged_s101_150_reproduction"
~~~

两份新报告保存固定预算的两档结果及首轮失败后的回收情况。已独立重算第二批的 228 次固定预算搜索及 68 次两阶段搜索，共精确重跑 144 份胜局 trace。两批汇总保留四份报告的摘要、逐局覆盖差异和回收发牌。详见 `reports/5_58_value_standard_archive/first_divergence_s51_150/fixed_budget_replication_seed_123.json`。

桌面可原样另存已加载的实验轨迹。用第二批 seed 137 的 107 步搜索轨迹和 seed 117 的 255 步干预轨迹验证，两个副本的 SHA-256 与原件一致，保留搜索起点与干预记录。重新打开副本可定位到相应牌面，终端按各自记录的搜索预算和固定 checkpoint 精确复现。文件摘要与重跑结果见 `reports/gui_loaded_trace_save/verification.json`。

### 共同牌面的换排序对照

沿用训练 seed 123 的两批 79 个首次分歧牌面。换排序方案先从共同牌面用默认排序搜索 2,500 节点，首轮失败时从同一牌面用低牌压埋优先再搜 2,500 节点。各次搜索启用对称去重，从共同牌面起深度上限为 200。表中每格为解出局数和实际展开节点数，合计包括首轮失败的开销。

| 发牌 seed | 分歧牌面 | 直接 | 平分 | 两阶段 | 换排序 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51–100 | 41 | 30 / 62,681 | 26 / 69,651 | 27 / 58,957 | 28 / 60,363 |
| 101–150 | 38 | 29 / 45,934 | 28 / 57,956 | 27 / 50,007 | 24 / 52,044 |
| 合计 | 79 | 59 / 108,615 | 54 / 127,607 | 54 / 108,964 | 52 / 112,407 |

换排序首轮解出 48 局，31 次重试补回 seed 66、69、89、110。直接搜索覆盖换排序解出的全部 52 局，还解出 seed 56、87、103、104、106、114、139，合计少展开 3,792 个节点。和两阶段方案配对有 49 局都解出、5 局仅两阶段解出、3 局仅换排序解出。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group 123 51 --alternate-against "$archive/staged_s51_100_seed_123/comparison.json" --output-dir "$archive/alternate_s51_100_reproduction"
if ($LASTEXITCODE -ne 0) { throw '第一批换排序对照失败' }
python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group 123 101 --alternate-against "$archive/staged_s101_150_seed_123/comparison.json" --output-dir "$archive/alternate_s101_150_reproduction"
~~~

已从发牌独立重建 79 个共同牌面，复核 110 次搜索和 52 份胜局 trace 的走法和计数。逐发牌配对、来源摘要及异常归档检查见 `reports/5_58_value_standard_archive/first_divergence_s51_150/alternate_budget_replication_seed_123.json`。

### 三对模型的固定总预算复核

加入训练 seed 17 和 321 的四组 167 条首次分歧记录，保留两个留出区间和每个起点 5,000 节点的总上限。表中每格为解出记录数和实际展开节点数。

| 训练 seed | 发牌 seed | 分歧记录 | 直接 | 平分 | 两阶段 | 换排序 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 51–100 | 39 | 31 / 42,157 | 29 / 56,244 | 30 / 39,830 | 30 / 38,778 |
| 17 | 101–150 | 40 | 35 / 39,018 | 36 / 70,837 | 34 / 36,665 | 34 / 37,209 |
| 123 | 51–100 | 41 | 30 / 62,681 | 26 / 69,651 | 27 / 58,957 | 28 / 60,363 |
| 123 | 101–150 | 38 | 29 / 45,934 | 28 / 57,956 | 27 / 50,007 | 24 / 52,044 |
| 321 | 51–100 | 43 | 31 / 65,093 | 28 / 79,206 | 27 / 63,776 | 28 / 62,647 |
| 321 | 101–150 | 45 | 35 / 61,035 | 33 / 67,916 | 34 / 56,696 | 34 / 57,724 |
| 合计 | 51–150 | 246 | 191 / 315,918 | 180 / 401,810 | 179 / 305,931 | 178 / 308,765 |

直接搜索在六组中的五组解出最多。训练 seed 17 的第二批由平分多解出 1 条，累计多展开 31,819 个节点。逐条与直接搜索配对，平分、两阶段和换排序各有 11、7、4 条独有解，也各有 22、19、17 条仅直接搜索解出。246 条记录来自 100 个发牌，其中 54 个发牌出现在三个模型对。保留列和空当位置时有 225 个不同的共同牌面，其中 18 个被多个模型对复用。按列和空当交换合并后有 223 个不同牌面。合计以分歧记录为统计单位，逐组结果保留模型对的差异。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
$groups = @("$archive/alternate_s51_100_seed_123/comparison.json", "$archive/alternate_s101_150_seed_123/comparison.json")
foreach ($training in 17, 321) {
    foreach ($first in 51, 101) {
        $last = $first + 49
        $group = "s${first}_${last}_seed_${training}"
        $fixed = "$archive/fixed_total_${group}_reproduction"
        $staged = "$archive/staged_${group}_reproduction"
        $alternate = "$archive/alternate_${group}_reproduction"
        python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group $training $first --compare-total-budgets --output-dir $fixed
        if ($LASTEXITCODE -ne 0) { throw "固定总预算对照失败 $group" }
        python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group $training $first --staged-against "$fixed/comparison.json" --output-dir $staged
        if ($LASTEXITCODE -ne 0) { throw "两阶段对照失败 $group" }
        python -B -m benchmarks.policy_divergence_search --summary "$archive/summary.json" --group $training $first --alternate-against "$staged/comparison.json" --output-dir $alternate
        if ($LASTEXITCODE -ne 0) { throw "换排序对照失败 $group" }
        $groups += "$alternate/comparison.json"
    }
}
python -B -m benchmarks.summarize_divergence_search --summary "$archive/summary.json" --output-dir "$archive/fixed_budget_all_groups_reproduction" @groups
~~~

新增四组共独立重跑 1,474 次搜索和 793 份胜局轨迹，覆盖固定总预算报告里的两档节点设置。六组汇总的逐组胜局、实际展开、配对差异及牌面复用数均已复算。见 `reports/5_58_value_standard_archive/first_divergence_s51_150/fixed_budget_all_groups/summary.json` 及同目录的 `verification.json`。

### 启发式双分支对照

沿用六组 246 条首次分歧记录。从共同牌面使用策略游玩的纯启发式评分，按分数取前两个对称不等价的合法后继，同分沿用合法走法的原顺序。每支用 2,500 节点和 199 步深度，采用默认搜索排序及对称去重。246 条记录都找到两个这样的后继。

| 方案 | 解出记录数 | 实际展开节点 | 直接搜索失败的 55 条中补回 |
| --- | ---: | ---: | ---: |
| 直接搜索 | 191 | 315,918 | — |
| 模型选步双分支 | 180 | 401,810 | 11 |
| 启发式双分支 | 181 | 390,971 | 7 |

双分支间配对有 171 条都解出、10 条仅启发式解出、9 条仅模型选步解出、56 条均未解出。直接搜索失败的 55 条里，两种选步都补回 7 条，模型选步另补回 4 条。四条记录的训练 seed 和发牌 seed 分别为 `(17, 66)`、`(17, 135)`、`(123, 94)`、`(123, 137)`。模型选步在 6 条记录中选到对称等价的后继，这 6 条均已被三种方案解出。其余 240 条中，启发式和模型选步分别解出 175 和 174 条，直接搜索失败后的补救数仍为 7 和 11。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
$fixed = @(foreach ($training in 17, 123, 321) {
    foreach ($first in 51, 101) {
        $last = $first + 49
        "$archive/fixed_total_s${first}_${last}_seed_${training}/comparison.json"
    }
})
python -B -m benchmarks.compare_heuristic_branches --summary "$archive/summary.json" --output-dir "$archive/heuristic_branches_reproduction" @fixed
~~~

从原发牌独立重建全部起点，按启发式分数重新选步并重跑 492 次搜索，核对 326 份胜局轨迹的完整走法、搜索起点和计数。逐组结果、逐条配对与来源摘要见 `reports/5_58_value_standard_archive/first_divergence_s51_150/heuristic_branches_all_groups/comparison.json`，验收明细见同目录的 `verification.json`。

### 直接搜索失败牌面的全后继复核

取直接搜索未解出的 55 条分歧记录，从共同牌面的每个合法走法按实际坐标重建后继。每条后继用 2,500 节点及 199 步深度，沿用默认搜索排序和对称去重。771 条合法走法归入 443 个对称类，103 条走法可解出，覆盖 50 个对称类。5 个类同时有解出和未解出的坐标版本，分布在训练及发牌 seed `(123, 95)`、`(123, 137)`、`(123, 143)`、`(321, 54)`。

22 条记录至少有一个可解后继。模型选步覆盖其中 11 条，启发式覆盖其中 7 条，两种选步都漏过 11 条。22 条是逐一试过所有后继得到的覆盖数，每个牌面的实际搜索开销随合法走法数变化。

四条仅模型选步补回的记录均有价值组选中的可解后继，seed 137 的对照组选步也可解。下表的列和空当编号从 0 开始，启发式名次按全部实际坐标走法排序。

| 训练 seed | 发牌 seed | 选步来源 | 获胜分支 | 启发式名次 | 实际展开 |
| ---: | ---: | --- | --- | ---: | ---: |
| 17 | 66 | 价值组 | 第 0 列 4♣ → 空当 2 | 6 | 107 |
| 17 | 135 | 价值组 | 第 6 列 5♥ → 第 5 列 | 5 | 120 |
| 123 | 94 | 价值组 | 第 1 列 8♠ → 空当 0 | 6 | 226 |
| 123 | 137 | 价值组 | 第 0 列 8♥ → 空当 1 | 4 | 269 |
| 123 | 137 | 对照组 | 第 2 列 Q♠ → 空当 1 | 10 | 137 |

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
python -B -m benchmarks.search_all_divergent_successors --comparison "$archive/heuristic_branches_all_groups/comparison.json" --output-dir "$archive/all_successors_reproduction"
~~~

从原发牌独立重建起点并重跑 771 条后继搜索，核对 103 份胜局轨迹、原选步的逐字段结果和对称类。报告和验收明细见 `reports/5_58_value_standard_archive/first_divergence_s51_150/all_successors_after_direct_failure/`。

### 固定模型评分的双分支覆盖

沿用直接搜索失败的 55 条记录，共 34 个不同发牌。每条记录用对应训练 seed 的对照组和价值组 checkpoint 给全部合法走法评分。按仅模型评分、组合评分或纯启发式排序，取前两个对称不等价的后继，同分沿用合法走法次序。使用已核验的实际坐标搜索结果计算覆盖，每支上限为 2,500 节点和 199 步深度。六份 checkpoint 摘要均与组归档匹配。对照组与价值组的监督训练、对比训练和验证发牌一致，状态价值损失权重分别为 0 与 0.1。每份 checkpoint 的各类训练发牌与验证互斥，训练和验证均与归档评估区间 51–150 无交集。

| 训练 seed | 分歧记录 | 纯启发式 | 对照组 仅模型 / 组合 | 价值组 仅模型 / 组合 |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 13 | 1 | 3 / 3 | 3 / 3 |
| 123 | 20 | 4 | 7 / 7 | 6 / 6 |
| 321 | 22 | 2 | 3 / 3 | 3 / 3 |
| 合计 | 55 | 7 | 13 / 13 | 12 / 12 |

两种评分下都有 12 条双方都解出、1 条仅对照组解出、42 条双方都未解出。唯一配对差异是训练 seed 123 的发牌 85。相对仅模型评分，组合评分改变了三条记录的所选顺序，其中训练 seed 123 的发牌 128 在对照组换了一条实际坐标后继。实际展开节点为纯启发式 163,650，对照组仅模型 153,039、组合 153,117，价值组两种评分均为 157,213。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
python -B -m benchmarks.rank_divergent_successors --successors "$archive/all_successors_after_direct_failure/successors.json" --output-dir "$archive/ranked_successors_reproduction"
~~~

从原发牌重建牌面，用独立评分入口复算 771 条合法走法上的 1,542 个模型分数，核对五种选步组合选中的 550 个分支和其中 21 份不同胜局轨迹。重复运行得到相同评分和选步。组内配对、实际坐标及摘要见 `reports/5_58_value_standard_archive/first_divergence_s51_150/ranked_successors_after_direct_failure/rankings.json`，验收见同目录的 `verification.json`。

### 新发牌的初始牌面双分支对照

发牌 seed 3501–3550 在搜索前固定，与六份 checkpoint 的训练、对比训练、价值训练、验证以及此前归档评估发牌均无交集。直接搜索从初始牌面用 5,000 节点和 200 步深度。双分支从同一牌面选两个对称不等价的合法走法，各从其实际坐标后继搜索 2,500 节点和 199 步。各次搜索均使用默认排序及对称去重。六份 checkpoint 的仅模型评分和组合评分在这 50 局选出的两个走法与顺序全部一致，表中合列。相同走法的实测搜索结果可复用，各方案分别计入两支的实际展开节点。

| 方案 | 50 局解出 | 实际展开节点 | 直接搜索失败的 14 局中补回 |
| --- | ---: | ---: | ---: |
| 直接搜索 | 36 | 77,606 | — |
| 纯启发式双分支 | 31 | 101,715 | 2 |
| 训练 seed 17 对照组 | 33 | 98,504 | 3 |
| 训练 seed 17 价值组 | 32 | 99,511 | 3 |
| 训练 seed 123 对照组 | 32 | 99,505 | 2 |
| 训练 seed 123 价值组 | 32 | 97,752 | 2 |
| 训练 seed 321 对照组 | 32 | 99,324 | 3 |
| 训练 seed 321 价值组 | 32 | 98,928 | 2 |

在直接搜索失败的子集中，纯启发式补回 seed 3515、3540。模型选步均补回 seed 3513、3515，训练 seed 17 的两组和训练 seed 321 的对照组另补回 seed 3509。全体 50 局中，训练 seed 17 有 1 局仅对照组解出，训练 seed 123 的两组覆盖一致，训练 seed 321 的两组各有 1 局独有解。报告保留逐局配对及其对应的实际坐标分支。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150'
python -B -m benchmarks.compare_initial_branches --archive "$archive/summary.json" --seed-start 3501 --seed-count 50 --output-dir reports/initial_branch_comparison_3501_3550_reproduction
~~~

独立复算六份模型的选步，重跑 50 次直接搜索和 166 条实际坐标分支，共核验 131 份胜局轨迹。完整报告见 `reports/initial_branch_comparison_3501_3550/comparison.json`，验收见同目录的 `verification.json`。

### 初始牌面先直接搜索再开分支

沿用 seed 3501–3550、六份固定 checkpoint 和 5,000 节点总上限。首轮从初始牌面以默认排序搜索 2,500 节点及 200 步。未解出时，用纯启发式或组合评分从原初始牌面选两个对称不等价的走法，各从实际坐标后继搜索 1,250 节点及 199 步。两个分支都计入开销。首轮解出 30 局，实际展开 46,826 个节点，这 30 局的走法与 5,000 节点直接搜索一致。

| 方案 | 解出局数 | 实际展开节点 | 分支补回的发牌 |
| --- | ---: | ---: | --- |
| 5,000 节点直接搜索 | 36 | 77,606 | — |
| 首轮后启发式双分支 | 30 | 79,314 | 0 局 |
| 训练 seed 17 对照组 | 33 | 78,356 | 3509、3513、3530 |
| 训练 seed 17 价值组 | 33 | 78,516 | 3509、3513、3530 |
| 训练 seed 123 对照组 | 32 | 78,869 | 3513、3530 |
| 训练 seed 123 价值组 | 32 | 78,870 | 3513、3530 |
| 训练 seed 321 对照组 | 32 | 78,676 | 3509、3513 |
| 训练 seed 321 价值组 | 31 | 79,270 | 3513 |

训练 seed 17 的两种最优覆盖方案与直接搜索共同解出 31 局。两阶段独有 3509、3513，直接搜索独有 3503、3511、3542、3545、3550。训练 seed 17 的第一个后继解出 3513，第二个后继解出 3509 和 3530。全体两阶段方案实际展开 78,356–79,314 个节点。

~~~powershell
python -B -m benchmarks.compare_staged_initial_branches --comparison reports/initial_branch_comparison_3501_3550/comparison.json --output-dir reports/staged_initial_branch_comparison_3501_3550_reproduction
~~~

独立重跑原直接搜索、首轮及后续实际坐标分支共 168 次，核验 34 份新胜局轨迹。纯启发式及六份 checkpoint 在失败子集选择的实际坐标分支与原对照一致。报告和验收见 `reports/staged_initial_branch_comparison_3501_3550/`。

### 初始牌面两阶段单分支对照

仍用 seed 3501–3550。首轮以默认排序从初始牌面搜索 3,750 节点及 200 步。未解出时复用同一评分顺序，分别测试只搜第一个或第二个对称不等价的后继。每种方案仅计入所选的一个后继，用 1,250 节点和 199 步深度。搜索启用对称去重，各方案复用实测的实际坐标分支结果。

首轮解出 36 局，实际展开 62,687 个节点，走法与 5,000 节点直接搜索的全部胜局一致。表中每格为解出局数和合计实际展开节点，合计包含首轮及失败后的单支开销。

| 失败后选步 | 第一名 | 第二名 |
| --- | ---: | ---: |
| 纯启发式 | 36 / 74,123 | 36 / 74,340 |
| 训练 seed 17 对照组 | 37 / 73,692 | 37 / 74,131 |
| 训练 seed 17 价值组 | 37 / 73,814 | 37 / 74,169 |
| 训练 seed 123 对照组 | 36 / 74,386 | 37 / 73,953 |
| 训练 seed 123 价值组 | 36 / 74,386 | 37 / 73,936 |
| 训练 seed 321 对照组 | 37 / 73,703 | 37 / 74,208 |
| 训练 seed 321 价值组 | 37 / 73,703 | 36 / 74,590 |

所有单分支方案均保留直接搜索的 36 局。训练 seed 17 和 321 的第一名方案补回 3513；第二名方案中，训练 seed 17 两组及 seed 321 对照组补回 3509，seed 123 两组补回 3513。训练 seed 17 对照组选第一名解出 37 局，实际展开 73,692 个节点，相比 5,000 节点直接搜索多解出 1 局、少展开 3,914 个节点。上述结果来自同一批发牌的预算调整，另行用新发牌验证。

~~~powershell
python -B -m benchmarks.compare_staged_initial_branches --comparison reports/initial_branch_comparison_3501_3550/comparison.json --single-branch --output-dir reports/single_branch_comparison_3501_3550_reproduction
~~~

独立重跑 50 次原直接搜索、50 次首轮搜索和 48 条实际坐标分支，核验 39 份胜局轨迹。与上一轮双分支方案的逐局配对记录在验收文件中。见 `reports/single_branch_comparison_3501_3550/comparison.json` 和同目录的 `verification.json`。

### 单分支方案的独立发牌复核

使用预先固定的 seed 3551–3600，沿用 3,750＋1,250 节点、第一和第二名分别评估、默认搜索排序及对称去重。六份 checkpoint 的摘要与上一批一致。新发牌与第一批发牌、归档评估、训练、对比训练、价值训练和验证的发牌均无交集。

新批 5,000 节点直接搜索解出 36 局、实际展开 78,161 个节点。3,750 节点首轮解出 35 局，展开 61,424 个节点。表中每格为解出局数和合计实际展开节点。

| 失败后选步 | 第一名 | 第二名 |
| --- | ---: | ---: |
| 纯启发式 | 35 / 74,049 | 36 / 73,355 |
| 训练 seed 17 对照组 | 35 / 73,313 | 36 / 74,064 |
| 训练 seed 17 价值组 | 35 / 73,313 | 37 / 73,422 |
| 训练 seed 123 对照组 | 35 / 73,313 | 37 / 73,208 |
| 训练 seed 123 价值组 | 35 / 73,313 | 37 / 73,193 |
| 训练 seed 321 对照组 | 35 / 73,839 | 35 / 74,311 |
| 训练 seed 321 价值组 | 35 / 73,709 | 35 / 73,881 |

所有第一名方案都停留在首轮的 35 局，漏掉直接搜索解出的 seed 3586。第一个批次展开最少的 37 局方案是训练 seed 17 的对照组第一名，它在新批也漏掉 3586。第二名方案中，纯启发式和训练 seed 17 对照组补回 3586；训练 seed 17 价值组和 seed 123 两组同时补回 3586 及直接搜索也未解出的 3571，达到 37 局。

两批合计 100 个不同发牌。直接搜索解出 72 局、展开 155,767 个节点。第一批选出的训练 seed 17 对照组第一名合计也是 72 局、147,005 个节点。固定使用第二名时，训练 seed 17 价值组与 seed 123 两组各解出 74 局，其中 seed 123 价值组展开最少，为 147,129 个节点，比直接搜索少 8,638 个。后两组的新增覆盖来自两个批次各一局，seed 3513、3571。两批汇总保留全部配置的逐局配对。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json'
$initial = 'reports/initial_branch_comparison_3551_3600_reproduction'
python -B -m benchmarks.compare_initial_branches --archive $archive --seed-start 3551 --seed-count 50 --output-dir $initial
if ($LASTEXITCODE -ne 0) { throw '初始牌面对照失败' }
python -B -m benchmarks.compare_staged_initial_branches --comparison "$initial/comparison.json" --single-branch --output-dir reports/single_branch_comparison_3551_3600_reproduction
~~~

独立重跑新批 50 次直接搜索、50 次首轮搜索和 59 条单支比较涉及的实际坐标分支，核验 38 份胜局轨迹。初始牌面输入对照另有 178 条分支通过重跑。逐局结果、独立验收和两批汇总见 `reports/single_branch_comparison_3551_3600/` 下的 `comparison.json`、`verification.json` 和 `replication.json`。

### 预先选定方案的第三批发牌复核

提交 `ae91be8` 在运行前固定 seed 3601–3650，以及训练 seed 123 的对照组、价值组和纯启发式的第二名后继。沿用 3,750＋1,250 节点、默认排序和对称去重，与 5,000 节点直接搜索配对。六份 checkpoint 摘要与前两批一致，新发牌与前两批、历史归档评估和六份模型的训练及验证发牌无交集。表中每格为解出局数和实际展开节点。

| 预先选定方案 | 第三批 50 局 | 三批共 150 局 |
| --- | ---: | ---: |
| 5,000 节点直接搜索 | 40 / 67,072 | 112 / 222,839 |
| 启发式第二名 | 41 / 64,142 | 113 / 211,837 |
| 训练 seed 123 对照组第二名 | 39 / 65,087 | 113 / 212,248 |
| 训练 seed 123 价值组第二名 | 39 / 65,048 | 113 / 212,177 |

第三批的 3,750 节点首轮解出 39 局。启发式第二名补回 3618 和 3643，三种单分支主方案均漏掉直接搜索解出的 3634。其余模型和名次作为补充对照，第三批均解出首轮的 39 局。三批合计，训练 seed 123 的对照组和价值组解出的 113 个发牌完全相同，两组补回的 3513、3571 与启发式补回的 3618、3643 不同。启发式方案比直接搜索少展开 11,002 个节点。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json'
$initial = 'reports/initial_branch_comparison_3601_3650_reproduction'
python -B -m benchmarks.compare_initial_branches --archive $archive --seed-start 3601 --seed-count 50 --output-dir $initial
if ($LASTEXITCODE -ne 0) { throw '初始牌面对照失败' }
python -B -m benchmarks.compare_staged_initial_branches --comparison "$initial/comparison.json" --single-branch --output-dir reports/single_branch_comparison_3601_3650_reproduction
~~~

独立重跑第三批的 50 次直接搜索、50 次首轮搜索和 37 条实际坐标分支，核验 41 份胜局轨迹。初始牌面输入对照的 177 条分支也通过重跑。逐局结果和三批汇总见 `reports/single_branch_comparison_3601_3650/` 下的 `comparison.json`、`confirmation.json` 和 `verification.json`。

### 第四批新发牌复核

提交 `41b0c39` 在运行前固定发牌 seed 3651–3700 和四个主方案。两阶段使用 3,750＋1,250 节点，失败后按对应排序取第二个对称不等价后继。模型继续用训练 seed 123 的对照组和价值组组合评分。六份 checkpoint 摘要与归档一致，新发牌与前三批、归档评估及监督、对比、价值训练和验证发牌均无交集。表中每格为解出局数和实际展开节点。

| 预先选定方案 | 第四批 50 局 | 四批共 200 局 |
| --- | ---: | ---: |
| 5,000 节点直接搜索 | 35 / 80,623 | 147 / 303,462 |
| 启发式第二名 | 38 / 74,972 | 151 / 286,809 |
| 训练 seed 123 对照组第二名 | 35 / 76,296 | 148 / 288,544 |
| 训练 seed 123 价值组第二名 | 35 / 76,172 | 148 / 288,349 |

第四批首轮解出 34 局。启发式保留了直接搜索的 35 局，并补回 3661、3679、3681。两组模型都补回 3661，也都漏掉直接搜索解出的 3692。两组模型在第四批 4 局选了不同后继，四批合计有 12 局选步不同，解出的 148 个发牌完全相同。四批中，启发式相对直接搜索增加 5 局、漏掉 1 局，少展开 16,653 个节点。

独立验收重跑 50 次直接搜索、50 次首轮搜索及 58 条实际坐标分支，重新计算 48 次主方案的后继选择。79 份胜局轨迹均核对完整走法、搜索计数及合法回放。逐局结果和四批汇总见 `reports/initial_single_branch_verification_3651_3700/verification.json`。

~~~powershell
$archive = 'reports/5_58_value_standard_archive/first_divergence_s51_150/summary.json'
$initial = 'reports/initial_branch_comparison_3651_3700_reproduction'
$staged = 'reports/single_branch_comparison_3651_3700_reproduction'
python -B -m benchmarks.compare_initial_branches --archive $archive --seed-start 3651 --seed-count 50 --output-dir $initial
if ($LASTEXITCODE -ne 0) { throw '初始牌面对照失败' }
python -B -m benchmarks.compare_staged_initial_branches --comparison "$initial/comparison.json" --single-branch --output-dir $staged
if ($LASTEXITCODE -ne 0) { throw '两阶段对照失败' }
python -B -m benchmarks.verify_initial_single_branch_comparison --comparison "$staged/comparison.json" --previous-confirmation reports/single_branch_comparison_3601_3650/confirmation.json --output-dir reports/initial_single_branch_verification_3651_3700_reproduction
~~~

### 初始牌面首轮失败的全后继诊断

从四批 200 个发牌中取 3,750 节点首轮未解出的 56 局。重跑每局首轮，枚举 1,943 个合法首步。每个后继保留实际坐标，用 1,250 节点、深度 199、默认排序和对称去重求解。202 个既往分支的走法、搜索计数和已有胜局文件均匹配原归档。

139 个首步找到解，覆盖 22 局。现行启发式第二名补回其中 7 局，训练 seed 123 的对照组和价值组各补回相同的 4 局。三种方案合计覆盖其中 9 局，有 13 局均漏过。若能事先知道每个可补回发牌的获胜后继，四批单分支方案的事后上限是 166/200 局，包含首轮解出的 144 局。

1,943 个后继分属 599 个对称类，其中 51 类存在获胜走法，9 类同时包含解出与未解出的坐标，涉及 7 局。例如 seed 3634 的第 5 列末牌移到空当 F0 或 F1 可解，移到 F2 或 F3 时在相同预算内未解出。当前三种选步都漏过该局。

139 条胜局均从发牌合法回放，并从首步后的牌面精确重跑。逐局结果及独立核验见 `reports/all_initial_fallbacks_3501_3700/` 下的 `successors.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.search_all_initial_fallbacks --confirmation reports/single_branch_comparison_3601_3650/confirmation.json --verification reports/initial_single_branch_verification_3651_3700/verification.json --output-dir reports/all_initial_fallbacks_3501_3700_reproduction
~~~

### 两阶段选步的训练证据采集

提交 `7ae094a` 预先固定 seed 3701–3750 为训练采样区间，seed 3751–3800 留作独立评估。采集前核验六份固定 checkpoint 的摘要，确认两个新区间彼此隔离，并与 checkpoint 记录的训练、验证发牌以及既有的 200 个诊断发牌、100 个归档评估发牌无交集。仅对训练采样区间执行搜索。

首轮用 3,750 节点解出 38 局。其余 12 局按实际坐标搜索 414 个合法首步，每支上限 1,250 节点、深度 199。四局同时有可回放的获胜首步和预算内未解出的首步，共有 37 个获胜首步。固定启发式第二名在这一批均未补回。seed 3718 的两个对称类内出现了坐标间的胜负差异。

| 发牌 seed | 合法首步 | 预算内获胜首步 |
| ---: | ---: | ---: |
| 3710 | 34 | 17 |
| 3718 | 35 | 8 |
| 3722 | 35 | 4 |
| 3740 | 38 | 8 |

独立重跑全部 50 次首轮和 414 次分支搜索，逐条核对走法、计数、合法回放及 75 份胜局轨迹的摘要。发牌划分、逐局结果和核验记录见 `reports/initial_fallback_training_3701_3750/` 下的 `evidence.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.collect_initial_fallback_training --diagnostic reports/all_initial_fallbacks_3501_3700/successors.json --training-range 3701 3750 --holdout-range 3751 3800 --output-dir reports/initial_fallback_training_3701_3750_reproduction
~~~

### 两阶段首步的配平比较样本

将上一节四个训练发牌各转换为 4 条比较，共 16 条。每条使用一个可合法回放的获胜首步和一个同样用 1,250 节点、深度 199 未解出的首步。获胜首步优先覆盖不同对称类。每局的对照动作来自四个在采集中均未解出的对称类，优先纳入现行启发式所选的分支。seed 3718 的两个混合类记录仍保存在清单与原始证据中。

构建时精确重跑 16 个获胜分支与 16 个对照分支，核验走法、展开计数、胜局轨迹和动作前牌面。逐条用原对照 checkpoint 和价值 checkpoint 验证训练入口可计算损失与梯度。样本发牌均在训练采样区间，与原验证发牌及保留的 seed 3751–3800 隔离。重复构建的 JSONL 和清单逐字节一致。输出见 `reports/initial_fallback_comparisons_3701_3750/` 下的 `comparisons.jsonl` 和 `manifest.json`。

~~~powershell
python -B -S -m benchmarks.build_initial_fallback_comparisons --verification reports/initial_fallback_training_3701_3750/verification.json --output-dir reports/initial_fallback_comparisons_3701_3750_reproduction
~~~

### 首步比较与价值损失的四组配平训练

提交 `3cc8dad` 预先固定训练随机 seed 123、两套比较数据和两个价值损失权重。等量替换按发牌升序从原训练部分选择前 16 个发牌的首步比较，在原行位置写入 16 条已审核的首步比较。两套数据各 3,578 条，其中 687 条属于原验证发牌，由训练加载器排除。四组共用 3,012 条监督训练样本、708 条监督验证样本和原七个验证发牌。

四组沿用 5.58 的五轮训练、批大小 4、隐藏宽度 128、学习率 0.001，以及比较和进度损失权重 0.1。本次统一使用单线程 CPU。两个价值权重为 0.1 的训练各读取 57,698 行价值数据，排除 11,263 行验证数据，最终各取样 15,060 次。发牌 seed 3751–3800 预留给冻结后的独立对照。

| 比较数据 | 价值权重 | 监督验证动作准确率 | 16 条训练证据上正例分数更高 |
| --- | ---: | ---: | ---: |
| 原数据 | 0 | 62.85% | 8 |
| 原数据 | 0.1 | 62.57% | 9 |
| 等量替换 | 0 | 63.42% | 9 |
| 等量替换 | 0.1 | 63.28% | 9 |

独立核验比对了两套数据的逐行差异与来源，重载四份 checkpoint 并核对各自的训练发牌。在四个训练证据牌面上，两套比较数据都各有 142 个合法动作的原始分数随价值权重变化。该评分核验使用训练证据牌面，之后用独立 50 局衡量求解覆盖。

四份 checkpoint、逐组训练记录与输入摘要见 `reports/initial_fallback_ablation_123/manifest.json`，核验见同目录的 `verification.json`。使用同一份 5.58 归档及上一节样本可重跑。

~~~powershell
python -B -m benchmarks.train_initial_fallback_ablation --archive-dir reports/5_58_value_ablation_s50 --comparison-manifest reports/initial_fallback_comparisons_3701_3750/manifest.json --value-dataset experiments/solver_value_s50/value_dataset.jsonl --output-dir reports/initial_fallback_ablation_123_reproduction
~~~

### 首步配平训练的独立 50 局对照

提交 `56ab203` 预先固定 seed 3751–3800、四份冻结模型以及直接和启发式对照。运行前重载并核对四份 checkpoint 的摘要、训练发牌和验证发牌。首轮失败时，启发式或各模型的组合评分选择第二个对称不等价后继。所有方法采用默认搜索排序和对称去重。

| 方案 | 解出局数 | 展开节点 | 首轮 35 胜之外解出的发牌 |
| --- | ---: | ---: | ---: |
| 5,000 节点直接搜索 | 36 | 70,759 | 3776 |
| 启发式两阶段 | 36 | 68,368 | 3799 |
| 原比较，价值权重 0 | 36 | 68,641 | 3772 |
| 原比较，价值权重 0.1 | 36 | 68,666 | 3772 |
| 等量替换，价值权重 0 | 36 | 68,648 | 3772 |
| 等量替换，价值权重 0.1 | 36 | 68,623 | 3772 |

四个模型解出的发牌完全相同。固定价值权重后，替换比较数据在 3767、3779 改变了分支选择。固定比较数据后，启用价值损失在 3779 改变了分支选择。两局的相关分支在预算内均未解出。五种两阶段方案均比直接搜索少展开 2,093–2,391 个节点，各自在首轮之外补回一局。

独立复算 15 局首轮失败后的 75 次后继选择，核对 29 条实际坐标分支、逐局胜负及配对差异。复跑的完整报告及 73 份胜局轨迹逐字节一致。逐局结果和验收见 `reports/initial_fallback_holdout_3751_3800/` 下的 `comparison.json` 与 `verification.json`。

~~~powershell
python -B -m benchmarks.compare_initial_fallback_holdout --training-verification reports/initial_fallback_ablation_123/verification.json --output-dir reports/initial_fallback_holdout_3751_3800_reproduction
~~~

### 独立 50 局中首轮失败的后继与名次

对上一节首轮未解出的 15 局重跑首轮，再按实际坐标搜索全部 513 个合法首步。每支上限 1,250 节点、深度 199，使用默认排序和对称去重。54 个获胜首步覆盖 8 局。启发式和四个模型的固定第二名合计只补回 3772、3799；其余 6 局具备可解后继，单分支的事后上限为 43/50 局。

直接搜索解出的 3776 有 5 个获胜首步。表中记录最早出现的获胜实际坐标，以及按对称类保留首个实际坐标后最早出现的获胜代表。

| 排序 | 3776 获胜首步的实际坐标名次 | 去重后获胜代表名次 |
| --- | ---: | ---: |
| 纯启发式 | 9 | 6 |
| 原比较，价值权重 0 | 9 | 7 |
| 原比较，价值权重 0.1 | 6 | 4 |
| 等量替换，价值权重 0 | 6 | 5 |
| 等量替换，价值权重 0.1 | 6 | 5 |

513 个后继分属 153 个对称类。4 局的 9 个对称类出现同类坐标间的胜负差异。按完整后继结果回看，原比较数据的两个模型若固定选第三名，各可补回 3 局，固定选第二名各补回 1 局。第三名在两组共同补回 3760、3773，另分别补回 3799、3789。这一名次比较使用了已知后继结果，下一组新发牌用于独立核对。

29 条归档分支与旧结果逐项一致。独立复核 2,565 个名次条目和全部 54 份胜局轨迹。逐局结果和复核记录见 `reports/initial_fallback_holdout_successors_3751_3800/` 下的 `successors.json` 与 `verification.json`。

~~~powershell
python -B -m benchmarks.analyze_initial_fallback_holdout --verification reports/initial_fallback_holdout_3751_3800/verification.json --output-dir reports/initial_fallback_holdout_successors_3751_3800_reproduction
~~~

### 第三名后继的新发牌验证

提交 `3aadedc` 预先固定 seed 3801–3850 与六种方案。两份原比较模型的摘要与上次一致。新发牌与训练、验证、前一批诊断及既有评估发牌无交集。两阶段均用 3,750＋1,250 节点、深度 200 和 199，按照指定名次选取对称不等价的后继。

| 方案 | 解出局数 | 展开节点 | 首轮 37 胜之外解出的发牌 |
| --- | ---: | ---: | --- |
| 5,000 节点直接搜索 | 38 | 70,358 | 3835 |
| 启发式第二名 | 38 | 67,246 | 3843 |
| 原比较，价值权重 0，第二名 | 39 | 65,998 | 3835、3843 |
| 原比较，价值权重 0，第三名 | 37 | 67,720 | — |
| 原比较，价值权重 0.1，第二名 | 39 | 66,257 | 3835、3843 |
| 原比较，价值权重 0.1，第三名 | 37 | 67,245 | — |

上一批回溯中两个模型各有 3 局由第三名补回。新批两组第三名均停留在首轮的 37 局，第二名各补回 2 局。固定第二名时，价值权重改变了 4 局的分支选择；固定第三名时改变了 5 局。两种名次各自的胜局发牌在两个价值权重下完全相同。

独立复算 13 局首轮失败后的 65 次选择，逐局核对 41 条实际坐标分支与配对差异。复跑报告和 77 份胜局轨迹逐字节一致。共享搜索代码调整后，上一批的完整报告与 73 份胜局轨迹也逐字节匹配。新批结果和核验见 `reports/initial_fallback_rank_comparison_3801_3850/` 下的 `comparison.json` 和 `verification.json`。

~~~powershell
python -B -m benchmarks.compare_initial_fallback_ranks --diagnostic-verification reports/initial_fallback_holdout_successors_3751_3800/verification.json --output-dir reports/initial_fallback_rank_comparison_3801_3850_reproduction
~~~

### 首轮失败后追加预算的三种用法

沿用 seed 3751–3850 中首轮 3,750 节点未解出的 28 局。首轮合计展开 80,358 个节点。追加 1,250 节点时，比较原队列续搜、从发牌起点换成低牌压埋优先，以及从已有第二名后继搜索。续搜与换排序深度为 200，单分支深度为 199，均启用对称去重。

| 追加预算用法 | 补回的发牌 | 追加展开 | 首轮已展开的实际牌面 | 首轮已展开的等价牌面 |
| --- | --- | ---: | ---: | ---: |
| 原队列续搜 | 3776、3835 | 27,447 | 3,696 | 5,729 |
| 低牌压埋优先重搜 | 3835 | 20,452 | 2,227 | 2,507 |
| 启发式第二名 | 3799、3843 | 21,944 | 9,130 | 11,854 |
| 原比较模型第二名，价值权重 0 | 3772、3835、3843 | 20,969 | 9,255 | 12,979 |
| 原比较模型第二名，价值权重 0.1 | 3772、3835、3843 | 21,253 | 6,996 | 12,831 |

两种重复量均按追加阶段的展开事件计数。实际牌面比较原坐标，等价牌面允许交换牌列与空当。续搜逐局复现归档直接搜索的结果、路径和计数。完整搜索的展开序列以首轮为前缀，独立用观察器核对了实际续搜的追加展开及重复量。3776 在原队列追加展开 22 个节点后找到解；两份模型的第二名都补回 3772、3835、3843。

五种方案的逐局结果与追加开销见 `reports/initial_fallback_budget_3751_3850/comparison.json`。140 项方案结果复核通过，完整报告和 7 份不同的胜局轨迹复跑逐字节一致。验收见同目录的 `verification.json`。

~~~powershell
python -B -S -m benchmarks.compare_initial_fallback_budget --holdout-verification reports/initial_fallback_holdout_3751_3800/verification.json --rank-verification reports/initial_fallback_rank_comparison_3801_3850/verification.json --output-dir reports/initial_fallback_budget_3751_3850_reproduction
~~~

### 用首轮归堆进度决定追加搜索

在上节 28 个发牌上，重跑首轮 3,750 节点，记录已展开牌面中最多归堆的张数。逐个测试整数阈值 0–53，达到阈值时沿首轮队列续搜，其余发牌用原比较对照模型的第二名后继。两种追加搜索都沿用 1,250 节点。择优顺序为补回局数由多到少、追加展开由少到多、阈值由高到低。

阈值 16–30 均补回 4 局，28–30 的追加展开最少，按约定冻结阈值 30。该规则只有 3776、3836 两局走续搜，其中 3776 解出。模型分支补回 3772、3835、3843。28 个发牌累计追加展开 20,557 个节点。

| 方案 | 补回的发牌 | 追加展开 |
| --- | --- | ---: |
| 始终续搜 | 3776、3835 | 27,447 |
| 始终选模型第二名 | 3772、3835、3843 | 20,969 |
| 归堆张数达到 30 时续搜 | 3772、3776、3835、3843 | 20,557 |

相对始终选模型第二名，本批新增的胜局只有 3776。剔除 3776 后，保持阈值 30 得到相同胜局，多展开 471 个节点。在其余 27 局重新校准则选中始终走模型分支。逐局报告记录了最高归堆数、模型实际坐标、两个既有结果，以及全部阈值的覆盖和展开量。seed 3851–3900 预留给冻结规则后的独立验证。

使用牌面观察器独立核对全部 28 个归堆峰值和 54 个阈值，重复构建报告逐字节一致。见 `reports/initial_fallback_foundation_calibration_3751_3850/` 下的 `calibration.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.calibrate_initial_fallback_foundation --verification reports/initial_fallback_budget_3751_3850/verification.json --output-dir reports/initial_fallback_foundation_calibration_3751_3850_reproduction
~~~

### 冻结归堆阈值的独立 50 局验证

提交 `e8f4866` 冻结阈值 30、原比较对照模型和预留的 seed 3851–3900。本批沿用 3,750＋1,250 节点预算，与始终续搜及始终选模型第二名逐局配对。运行前检查校准报告摘要、checkpoint 和发牌隔离。

首轮解出 30 局。20 个首轮失败的发牌中，最高归堆峰值是 seed 3870 的 24 张，阈值 30 未触发。阈值规则与模型第二名的逐局胜负、动作选择和累计展开一致。

| 方案 | 解出局数 | 首轮之外解出的发牌 | 总展开 |
| --- | ---: | --- | ---: |
| 始终续搜 | 31 | 3856 | 94,273 |
| 始终选模型第二名 | 31 | 3889 | 90,582 |
| 归堆达到 30 张时续搜 | 31 | 3889 | 90,582 |

续搜补回的 seed 3856 首轮最高归堆 22 张，低于冻结阈值。本批提供了阈值触发频率的独立记录。逐局峰值、分支、续搜结果和两组配对差异见 `reports/initial_fallback_foundation_holdout_3851_3900/comparison.json`，完整报告和 32 份胜局轨迹复跑逐字节一致，见同目录的 `verification.json`。

~~~powershell
python -B -m benchmarks.verify_initial_fallback_foundation --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --output-dir reports/initial_fallback_foundation_holdout_3851_3900_reproduction
~~~

### 冻结归堆阈值在早期 200 局中的触发频率

重跑早期 seed 3501–3700 中首轮未解出的 56 局，记录每局首轮的最高归堆张数。冻结阈值 30 仅在 seed 3692 触发，峰值 34 张。触发比例为全部发牌的 1/200，首轮失败发牌的 1/56。第二高峰值是 seed 3681 的 28 张。

在 3692 上，原队列续搜追加展开 20 个节点后解出，完整路径和计数与旧直接搜索一致。冻结的原比较对照模型选择第二个对称不等价后继，追加展开 808 个节点，在相同预算内未解出。模型选中的实际坐标结果与旧全后继报告一致。触发局的续搜净增 1 胜，少展开 788 个节点。

合并与校准发牌隔离的这 200 局和上一节预留的 50 局，阈值共触发 1 次，对应 1/250 个发牌和 1/76 个首轮失败发牌。56 个峰值和触发结果独立复核，报告和唯一胜局轨迹逐字节复跑。见 `reports/initial_fallback_foundation_triggers_3501_3700/` 下的 `comparison.json` 和 `verification.json`。

~~~powershell
python -B -m benchmarks.audit_initial_foundation_triggers --archive-verification reports/all_initial_fallbacks_3501_3700/verification.json --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --output-dir reports/initial_fallback_foundation_triggers_3501_3700_reproduction
~~~

### 求解器的轻量归堆峰值统计

`solve` 和 `solve_with_continuation` 可接收 `FoundationStats`。`peak_cards` 取已展开牌面中的最高归堆张数，新求解开始时重置，完成首轮后可读取，续搜会继续累积同一个对象。零次展开时值为 `None`。统计直接读已有状态键中四个归堆的长度，沿用共享未改动牌堆与等价目标去重。

验证覆盖归档中的 56 局阈值核查、28 局阈值校准和 20 局独立对照首轮失败。计时使用同一批 104 个发牌，按发牌与轮次交替执行开启和关闭峰值统计的首轮搜索。CPU 时间和墙钟时间分别记录。

104 局的首轮和续搜结果逐项一致，峰值与完整牌面观察器一致。3692 和 3776 的胜局轨迹与归档逐字节匹配，3836 精确复现未解出的结果。四轮共计时 832 次搜索。

| 轮次 | 关闭统计的 CPU 秒 | 开启统计的 CPU 秒 | 关闭统计的墙钟秒 | 开启统计的墙钟秒 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 26.50 | 26.28 | 26.55 | 26.37 |
| 2 | 52.75 | 51.91 | 118.63 | 128.04 |
| 3 | 32.05 | 32.28 | 32.27 | 32.55 |
| 4 | 28.88 | 29.00 | 29.05 | 29.21 |

每轮按开启减关闭计算。CPU 配对差中位数为 −0.047 秒，墙钟配对差中位数为 +0.218 秒。CPU 差值在两轮为负、两轮为正，第二轮墙钟时间整体偏高。原始记录和独立汇总见 `reports/solver_foundation_stats/` 下的 `comparison.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.verify_solver_foundation_stats --early-verification reports/initial_fallback_foundation_triggers_3501_3700/verification.json --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --holdout-verification reports/initial_fallback_foundation_holdout_3851_3900/verification.json --output-dir reports/solver_foundation_stats_reproduction
~~~

### 冻结阈值的单路径执行

`solve_foundation_routed_initial` 在一次 3,750 节点首轮搜索中取得峰值和续搜队列。首轮未解出时，峰值达到 30 张便续搜至总上限 5,000 节点，其余牌局用模型组合评分选第二个对称不等价后继，给该分支 1,250 节点。续搜结果的走法和计数从发牌开始，模型分支结果的走法从首步后开始，完整胜局轨迹包含首步。

验证使用预留的 seed 3851–3900 和三个已知触发发牌。记录实际求解、续搜和评分调用。30 局只执行首轮，20 局执行首轮和模型分支，3692、3776、3836 只执行首轮和原队列续搜。两个触发胜局和一个触发未解出结果均与归档一致。全部 53 局的所选路径、走法和计数一致，33 份胜局轨迹逐字节复跑。

相对原对照中的搜索工作，合计省下 88,981 次展开，其中 66,113 次来自省去取峰值的重复首轮，22,868 次来自不执行未选中的追加路径。统计以求解器实际展开数计。逐局调用记录、结果和轨迹见 `reports/foundation_routing_execution/`。

~~~powershell
python -B -m benchmarks.verify_foundation_routing --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --holdout-verification reports/initial_fallback_foundation_holdout_3851_3900/verification.json --early-verification reports/initial_fallback_foundation_triggers_3501_3700/verification.json --output-dir reports/foundation_routing_execution_reproduction
~~~

### 冻结阈值的终端入口

`autoplay.py --foundation-routed` 显式接收校准核验记录与 `--model`，校验报告摘要、规则及固定 checkpoint 摘要后以 CPU 单线程运行。终端输出首轮峰值、实际分流、搜索起点和累计展开。独立重跑胜局只需 trace 中的走法、搜索起点和预算。

同批 53 个真实终端进程逐局复核分流、峰值、走法和计数。3851 首轮获胜，3889 从模型分支获胜，3692 和 3776 沿原队列获胜，3856 和 3836 分别在模型分支和原队列续搜中耗尽预算。33 份胜局 trace 与归档逐字节一致，均用 `replay.py --reproduce-search` 重跑。预算用尽时保留原有目标文件。核验还覆盖命令参数冲突、校准和模型摘要变化，以及三个输入文件的同路径和硬链接冲突。现有直接搜索、启发式两阶段和存档续搜均通过终端回归。

逐局终端输出、胜局 trace 和输入拒绝记录见 `reports/autoplay_foundation_routing/`。以下命令复现代表发牌中的模型分支胜局。

~~~powershell
python -B autoplay.py --seed 3889 --foundation-routed reports/initial_fallback_foundation_calibration_3751_3850/verification.json --model reports/initial_fallback_ablation_123/original_no_value/policy.pt --save-trace traces/seed_003889_routed.json
python -B replay.py traces/seed_003889_routed.json --reproduce-search
~~~

### 终端模型的延迟加载

搜索前读取并验证 checkpoint 的 SHA-256。模型分支首次评分时，才从这一份已校验的字节加载权重并准备 CPU 单线程评分器。文件在搜索中被替换时，评分器仍使用校验时读到的内容。

同批 53 局的终端输出、33 份胜局轨迹及输入验证报告与前一轮逐字节一致。使用 `python -B -S` 隔离 PyTorch 后，3851 首轮解出，3692 续搜解出，3836 续搜耗尽预算。进入模型分支的 3889 和 3856 返回退出码 1，提示安装可选依赖并保留输出路径。首轮胜局 3851 使用错误的 checkpoint 仍在搜索前被拒绝。

计时以提交 `6e2496d` 为基准。同机对每条路径各预跑一次，再执行 8 对独立进程，轮换代表 seed 的顺序，并交替先跑基准版或改动版。计量从启动进程到命令退出的墙钟时间，包括求解和终端输出。计时期间省略轨迹写入，两版终端输出逐字节一致。

| 搜索路径 | 发牌 seed | 改动前中位数 | 改动后中位数 | 变化 |
| --- | ---: | ---: | ---: | ---: |
| 首轮解出 | 3851 | 2,093 ms | 196 ms | −90.6% |
| 原队列续搜 | 3692 | 2,711 ms | 502 ms | −81.5% |
| 模型分支 | 3889 | 2,388 ms | 2,395 ms | +0.3% |

复跑结果和原始计时样本见 `reports/autoplay_foundation_lazy/verification.json` 与 `reports/autoplay_foundation_lazy/startup_timing.json`。

### 三种固定预算方案的独立 50 局配对对照

在首次搜索前固定 seed 3901–3950。用冻结训练清单、checkpoint 的发牌划分、两批校准与前一批评估归档检查隔离。对本地既有报告和数据中的发牌字段做补充扫描，未发现重叠。三种方案逐局使用同一发牌、默认搜索排序、对称去重、深度 200 和 5,000 节点总上限。两个两阶段方案均设首轮 3,750 节点、追加 1,250 节点。选定首步后从子局面搜索的深度上限为 199。模型、组合评分与 30 张阈值沿用校准值。

| 方案 | 解出局数 | 实际展开节点 |
| --- | ---: | ---: |
| 直接搜索 | 38/50 | 64,726 |
| 启发式两阶段 | 39/50 | 62,017 |
| 冻结归堆规则 | 38/50 | 62,902 |

38 局首轮解出。冻结规则的 11 个模型分支和 1 个原队列续搜都用完预算，其胜局发牌与直接搜索相同。启发式两阶段独有的胜局是 3916，其启发式后继为列 0 → 空当 0，模型后继为列 2 → 空当 0。3919 是唯一达到阈值的首轮未解出发牌，峰值 31 张，续搜结果和节点计数与 5,000 节点直接搜索一致。

完整报告与 115 份胜局轨迹独立复跑后逐字节一致。借助展开观察器重算了 50 个峰值，并用实际终端命令复核胜负分歧、续搜和代表发牌的 12 个方案结果。逐局数据、测试输入和核验记录见 `reports/foundation_routing_holdout_3901_3950/`。

~~~powershell
python -B -m benchmarks.compare_foundation_routing_holdout --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --prior-routing-verification reports/foundation_routing_execution/verification.json --output-dir reports/foundation_routing_holdout_3901_3950_reproduction
~~~

### 三种固定预算方案的 100 局配对对照

在 seed 3851–3900 补齐启发式两阶段，并对所有发牌实际执行 5,000 节点直接搜索和冻结规则。两者的走法与计数逐局匹配已核验的归档。对原首轮胜局，直接搜索的新轨迹记录实际的 5,000 节点上限。seed 3901–3950 保留原始逐局结果，按摘要引用这一批的胜局轨迹。

| 方案 | 3851–3900 解出 | 3901–3950 解出 | 合计解出 | 合计实际展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 直接搜索 | 31/50 | 38/50 | 69/100 | 158,999 |
| 启发式两阶段 | 33/50 | 39/50 | 72/100 | 151,028 |
| 冻结归堆规则 | 31/50 | 38/50 | 69/100 | 153,484 |

启发式两阶段覆盖另外两种方案的全部胜局。相对直接搜索多解出 3882、3889 和 3916，少展开 7,971 个节点。相对冻结规则多解出 3856、3882 和 3916，少展开 2,456 个节点。直接搜索与冻结规则的胜局差异在 3856 和 3889。合计有 68 局首轮解出、31 局进入模型分支、1 局沿原队列续搜。唯一触发阈值的 3919 耗尽预算。

报告保留两批独立汇总和三组逐局配对差异。独立复跑逐字节复现报告和第一批归档的新轨迹。另逐项重跑 300 个结果，核对两个批次的 210 份胜局轨迹及全部归堆峰值。完整结果见 `reports/foundation_routing_pooled_3851_3950/`。

~~~powershell
python -B -m benchmarks.compare_foundation_routing_pooled --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --prior-routing-verification reports/foundation_routing_execution/verification.json --second-holdout-verification reports/foundation_routing_holdout_3901_3950/verification.json --output-dir reports/foundation_routing_pooled_3851_3950_reproduction
~~~

### 冻结分流中的价值监督对照

在上述 100 局实际进入模型分支的 31 个发牌上，配对比较冻结的 `original_no_value` 与 `original_value`。两份模型沿用相同监督数据、动作比较数据、随机 seed 123 与验证划分，价值损失权重分别为 0 和 0.1。发牌与两个 checkpoint 的训练及验证划分均无交叉。搜索沿用原首轮结果、组合评分、第二个对称不等价后继及 1,250 节点分支上限。

逐一比较了 1,079 个合法动作的原始分数与组合分数，两类分数均全部变化。3863、3880、3888、3891 和 3899 改选了不同对称类的首步，五局在两组中都耗尽预算。两份模型均只在 seed 3889 的追加分支解出，首步与胜局轨迹相同。

| 模型 | 31 个分支解出 | 分支实际展开节点 | 完整 100 局解出 | 完整 100 局实际展开节点 |
| --- | ---: | ---: | ---: | ---: |
| `original_no_value` | 1/31 | 26,486 | 69/100 | 153,484 |
| `original_value` | 1/31 | 26,301 | 69/100 | 153,299 |

分数、排序与 62 次追加搜索经独立复核。使用价值模型完整重跑 100 局，实际调用模型 31 次，两批胜局发牌均与原规则一致。报告及两份胜局轨迹逐字节复跑。逐动作分数、原始坐标和复核记录见 `reports/foundation_routing_value_3851_3950/`。

~~~powershell
python -B -m benchmarks.compare_foundation_routing_value --pooled-verification reports/foundation_routing_pooled_3851_3950/verification.json --training-verification reports/initial_fallback_ablation_123/verification.json --output-dir reports/foundation_routing_value_3851_3950_reproduction
~~~

### 两份冻结模型共同漏过的合法首步

选取 31 个模型分流发牌中两份模型均未解出的 30 局。从每个合法首步的实际坐标独立搜索，分支上限为 1,250 节点、深度 199，沿用默认搜索排序与搜索内部的对称去重。同一对称类的多个首步各自运行，记录原坐标的胜负。用已校验的原始模型分数重建两个组合排序，并同时计算启发式排序。

名次记录区分每个原坐标在完整排序中的位置、其所属对称类的顺位，以及该坐标本身作为代表时的去重后名次。首次获胜的实际代表名次用于核对能否被固定排名的策略选中。

共搜索 1,044 个合法首步。12 局有同预算可解首步，共 77 个，分布在 26 个对称类中。其余 18 局的所有首步均未在分支预算内解出。固定启发式第二名补回 3856、3882 和 3916，其余 9 局的可解首步都被三种固定第二名选择漏过。

324 个对称类中有 7 个出现原坐标胜负不同，涉及 3882、3895、3929 和 3940。3929 有 4 个可解坐标，三种排序各自保留的对称类代表均在预算内未解出。在同一批诊断发牌上，两个模型的去重后第七名分别覆盖 4 和 5 局。该名次将作为下一批独立发牌的固定对照。

报告与全部 77 份胜局轨迹独立复跑逐字节一致。另用两个 checkpoint 和实际启发式排序独立复核 3,132 个名次条目、90 个归档方案结果和全部胜局轨迹。逐局结果见 `reports/foundation_routing_successors_3851_3950/`。

~~~powershell
python -B -S -m benchmarks.analyze_foundation_routing_successors --value-verification reports/foundation_routing_value_3851_3950/verification.json --output-dir reports/foundation_routing_successors_3851_3950_reproduction
~~~

### 第二名与第七名的独立 50 局对照

在首次搜索前固定 seed 3951–4000、两份冻结模型及第二和第七个对称不等价后继。核对新发牌与训练、验证、校准和既往评估来源的隔离，本地归档的发牌字段补充扫描无重叠。所有新发牌至少有 8 个不同的合法后继对称类。

六种方案使用默认排序和对称去重，总节点上限为 5,000。模型方案共用 3,750 节点首轮和 30 张归堆阈值，进入模型分支后按固定名次选择首步，给子局面 1,250 节点及深度 199。相同首步得到的结果可复用，每个方案独立累计其阶段展开数。

| 方案 | 解出局数 | 实际展开节点 |
| --- | ---: | ---: |
| 直接搜索 | 42/50 | 54,297 |
| 启发式两阶段 | 41/50 | 53,890 |
| 无价值监督，第二名 | 41/50 | 53,574 |
| 无价值监督，第七名 | 41/50 | 53,788 |
| 有价值监督，第二名 | 41/50 | 53,951 |
| 有价值监督，第七名 | 41/50 | 53,626 |

41 局在首轮解出，其余 9 局的首轮归堆峰值最高为 14 张，均进入模型分支。换用第七名后，两组胜局发牌相同。无价值监督组多展开 214 个节点，有价值监督组少展开 325 个节点。直接搜索独有胜局 3957 的首轮峰值为 8 张。直接搜索展开 2,746 个节点解出，首轮预算耗尽时累计展开 2,654 个。

独立复跑逐字节复现报告与 124 份不同的胜局轨迹。用实际评分重算 36 个模型分支的后继名次，逐项核对六种方案的 300 个结果，并用现有求解入口复核无价值监督第二名的 50 局表现。逐局结果见 `reports/foundation_routing_ranks_3951_4000/`。

~~~powershell
python -B -m benchmarks.compare_foundation_routing_ranks --calibration-verification reports/initial_fallback_foundation_calibration_3751_3850/verification.json --diagnostic-verification reports/foundation_routing_successors_3851_3950/verification.json --output-dir reports/foundation_routing_ranks_3951_4000_reproduction
~~~

### 原队列续搜与启发式分支的预算分配

对已验收的 seed 3851–4000 做回溯诊断。109 局沿用首轮胜局，对剩余 41 局重新执行 3,750 节点首轮。先沿原队列提高保留节点上限至 4,000 或 4,250。续搜未解出时，从原发牌选择启发式第二个对称不等价后继，分别给子局面 1,000 或 750 节点及深度 199。两种安排的总上限均为 5,000。

| 方案 | 解出局数 | 实际展开节点 |
| --- | ---: | ---: |
| 直接搜索 | 111/150 | 213,296 |
| 启发式两阶段 | 113/150 | 204,918 |
| 冻结归堆规则 | 110/150 | 207,058 |
| 续搜 250，分支 1,000 | 109/150 | 205,726 |
| 续搜 500，分支 750 | 110/150 | 206,497 |

500 节点续搜让 3856 在原队列上追加展开 34 个节点后解出。250 节点续搜在累计上限 4,000 时仅展开 29 个追加节点。两种安排的启发式分支均未解出，3882、3889 和 3916 的原有分支胜局都丢失。3957 在两种续搜上限下分别追加展开 28 和 73 个节点，两种安排最终都未解出。启发式两阶段在这批发牌上胜局最多，实际展开量也最低。

独立复跑逐字节复现报告和新胜局轨迹。复核了 450 个归档方案结果、41 个首轮未解结果，以及 82 个续搜阶段和 81 个启发式分支阶段。逐局结果见 `reports/continuation_branch_budgets_3851_4000/`。

~~~powershell
python -B -S -m benchmarks.compare_continuation_branch_budgets --pooled-verification reports/foundation_routing_pooled_3851_3950/verification.json --ranks-verification reports/foundation_routing_ranks_3951_4000/verification.json --output-dir reports/continuation_branch_budgets_3851_4000_reproduction
~~~

### 追加阶段的最低保留节点上限

从已验收的 150 局中取出首轮未解、由任一原对照方案补回的全部发牌。对 5 个发牌上的 7 条不同获胜路径保留原排序和首步坐标，沿队列把保留节点上限逐个加一。原队列从 3,750 扫起，首步分支从 1 扫起，直到首次解出。保留节点数包含搜索起点和所有已生成并存入搜索树的节点。

| 发牌 seed | 获胜路径 | 首次解出的保留节点上限 | 追加阶段实际展开节点 |
| --- | --- | ---: | ---: |
| 3856 | 原队列续搜 | 4,034（追加 284） | 34 |
| 3856 | 启发式分支 | 1,016 | 262 |
| 3882 | 启发式分支 | 1,225 | 278 |
| 3889 | 启发式分支 | 1,098 | 419 |
| 3889 | 冻结模型分支 | 731 | 112 |
| 3916 | 启发式分支 | 1,208 | 434 |
| 3957 | 原队列续搜 | 4,482（追加 732） | 92 |

累计上限 4,000 的续搜差 34 个保留节点才能解出 3856，累计上限 4,250 的续搜差 232 个才能解出 3957。四条启发式胜局的保留节点上限均超过 1,000，因此把分支预算压到 1,000 或 750 后无法重现这些分支胜局。3889 在冻结模型所选的另一首步下用 731 个保留节点解出，可以量化首步选择带来的预算差异。

逐档扫过 6,289 个未解出上限。独立复核了 21 个临界值运行、12 个旧方案的阶段上限，以及对应的归档记录。每条路径在临界值减一耗尽预算，达到临界值及再加一时产生同一胜局。完整报告和 7 份胜局轨迹逐字节复现，轨迹也通过终端精确重跑。结果见 `reports/winning_node_limits_3851_4000/`。

~~~powershell
python -B -S -m benchmarks.measure_winning_node_limits --verification reports/continuation_branch_budgets_3851_4000/verification.json --output-dir reports/winning_node_limits_3851_4000_reproduction
~~~

### 更早切换分支的独立 50 局对照

首次搜索前固定 seed 4001–4050、5,000 节点总上限及两种启发式分配。训练、验证、校准和历史评估归档均与新发牌无交集，本地归档补充扫描也未发现重叠。两种分配在首轮未解时均从发牌选择同一个启发式第二个对称不等价后继，子局面深度上限为 199。其他搜索深度为 200，所有搜索使用默认排序和对称去重。

| 方案 | 首轮解出 | 分支补回 | 总计解出 | 实际展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 直接搜索 | 37 | — | 37/50 | 75,018 |
| 首轮 3,750，分支 1,250 | 35 | 1 | 36/50 | 72,269 |
| 首轮 3,500，分支 1,500 | 34 | 1 | 35/50 | 73,818 |

缩短首轮丢失了 4013 的首轮胜局，增加的分支预算未补回这局，也未补回新的发牌。两种启发式分配均由分支补回 4015。直接搜索另外解出了两种分配都漏过的 4008。与标准分配相比，较早切换少解一局，多展开 1,549 个节点。

完整报告与 108 份胜局轨迹独立复跑逐字节一致。逐项复核了 150 个方案结果、100 个首轮和 31 个后继分支。逐局结果及隔离核验见 `reports/heuristic_stage_budgets_4001_4050/`。

~~~powershell
python -B -S -m benchmarks.compare_heuristic_stage_budgets --verification reports/winning_node_limits_3851_4000/verification.json --output-dir reports/heuristic_stage_budgets_4001_4050_reproduction
~~~

### 固定预算换排序重搜的 200 局对照

沿用已核验的四批发牌 seed 3851–4050。默认排序用 3,750 节点解出 144 局。对首轮未解的 56 局，从原发牌换成低牌压埋优先再搜 1,250 节点，深度上限为 200。三种方案均启用对称去重，总上限为 5,000 节点，换排序方案累计两次搜索的实际展开量。

下表每格依次为解出局数与实际展开节点。

| 发牌 seed | 默认排序直接搜索 | 标准启发式两阶段 | 换排序重搜 |
| --- | ---: | ---: | ---: |
| 3851–3900 | 31 / 94,273 | 33 / 89,011 | 30 / 89,042 |
| 3901–3950 | 38 / 64,726 | 39 / 62,017 | 38 / 60,301 |
| 3951–4000 | 42 / 54,297 | 41 / 53,890 | 41 / 52,754 |
| 4001–4050 | 37 / 75,018 | 36 / 72,269 | 35 / 71,700 |
| 合计 | 148 / 288,314 | 149 / 277,187 | 144 / 273,797 |

56 次重搜均未解出。与标准启发式两阶段相比，换排序方案少展开 3,390 个节点，少解出 3856、3882、3889、3916 和 4015。直接搜索和标准两阶段的差异是前者独有 3957、4008，后者独有 3882、3889、3916。

报告独立复跑逐字节一致，复核了 400 个归档结果、56 个首轮结果和 56 次带展开观察器的重搜。换排序阶段未生成新的胜局轨迹，144 个首轮胜局保留已核验的归档轨迹。逐局结果见 `reports/buried_first_restart_3851_4050/`。

~~~powershell
python -B -S -m benchmarks.compare_buried_first_restart --previous-verification reports/continuation_branch_budgets_3851_4000/verification.json --latest-verification reports/heuristic_stage_budgets_4001_4050/verification.json --output-dir reports/buried_first_restart_3851_4050_reproduction
~~~

### 首轮末段归堆进展与追加路径

对已核验的 seed 3851–4050 中 56 个首轮未解发牌，重放默认排序、3,750 节点、深度 200 的首轮。只记录实际展开的牌面。对每局记录归堆峰值、第一次达到该值的展开序号，以及到首轮结束还有多少次展开。最后 250 次展开的峰值增量为全轮峰值减去前段峰值。

从同一首轮队列续搜至总上限 5,000，再从原发牌的启发式第二个对称不等价后继另搜 1,250 节点。逐局对比胜负、走法和计数是否匹配既有直接搜索及标准启发式两阶段，按两个结果分为直接搜索独有、启发式分支独有、两者均解和两者未解。

| 追加结果 | 发牌数 | 首轮峰值范围 | 首次峰值后剩余展开 | 末段刷新峰值 |
| --- | ---: | ---: | ---: | ---: |
| 仅续搜解出 | 2 | 8–29 | 0–10 | 2 |
| 仅启发式分支解出 | 3 | 6–16 | 2,305–3,263 | 0 |
| 两条路径均解出 | 2 | 22–30 | 0–3 | 2 |
| 两条路径均未解出 | 49 | 1–31 | 2–3,212 | 2 |

续搜独有胜局 3957、4008 在末段将归堆峰值分别提高 4、12 张。三个启发式分支独有胜局在前 625 次展开内就达到了最终峰值。4005、4011 虽在末段刷新峰值，两条追加路径仍均未解出。首轮峰值达到冻结阈值 30 张的只有 3919 和 4015，前者两条路径均未解出，后者两条路径都解出。这里的差异来自已观察的牌局，末段信号将用新发牌独立验证。

报告独立复跑逐字节一致。用克隆牌面的观察器重新核对了 160,191 次展开、112 个追加结果及 9 份既有胜局轨迹。逐局峰值里程碑见 `reports/first_stage_progress_3851_4050/`。

~~~powershell
python -B -S -m benchmarks.analyze_first_stage_progress --verification reports/buried_first_restart_3851_4050/verification.json --output-dir reports/first_stage_progress_3851_4050_reproduction
~~~

### 末段归堆进展分流的独立 50 局验证

首次搜索前固定发牌 seed 4051–4100 与分流规则。默认排序首轮用 3,750 节点。若首轮未解，且在最后 250 次实际展开中首次达到本轮最高归堆数，就沿原队列续搜至总上限 5,000。其余发牌用 1,250 节点搜索启发式第二个对称不等价后继。发牌与训练、验证、校准及既往评估记录均无交集，本地归档的补充扫描也未发现重叠。

求解器的可选归堆统计记录首次达到峰值的展开序号。每个发牌做一次带统计的首轮，验证时分别测量原队列续搜与固定分支。分流方法累计首轮及选中路径的实际展开量。两种搜索均采用默认排序及对称去重，初始牌面深度为 200，首步后的分支深度为 199。

| 方案 | 解出局数 | 实际展开节点 |
| --- | ---: | ---: |
| 默认排序直接搜索 | 36/50 | 77,934 |
| 标准启发式两阶段 | 34/50 | 76,542 |
| 末段归堆进展分流 | 35/50 | 75,901 |

34 局在首轮解出。16 个首轮未解发牌中只有 4088 刷新末段峰值，沿原队列续搜成功。分流比标准两阶段多解此局，少展开 641 个节点。直接搜索另外解出 4082，其首轮在结束前 2,286 次展开就达到归堆峰值，未触发续搜。

报告及 70 份不同的胜局轨迹独立复跑逐字节一致。用完整的克隆牌面观察记录复核了全部 50 个峰值和 150 个方案结果，并用历史上的三个发牌核对追加分流。逐局结果见 `reports/tail_progress_routing_4051_4100/`。

~~~powershell
python -B -S -m benchmarks.compare_tail_progress_routing --verification reports/first_stage_progress_3851_4050/verification.json --output-dir reports/tail_progress_routing_4051_4100_reproduction
~~~

### 末段归堆进展分流的第二批与百局汇总

在新发牌 seed 4101–4150 上沿用 3,750 节点首轮、末段 250 次展开和 5,000 节点总上限。首次搜索前核对这批发牌与训练、验证、校准和既往评估发牌的隔离。本地归档补充扫描无重叠。合并报告保留首批 seed 4051–4100 的逐局数据和已核验轨迹引用。

下表每格依次为解出局数与实际展开节点。

| 发牌 seed | 默认排序直接搜索 | 标准启发式两阶段 | 末段归堆分流 |
| --- | ---: | ---: | ---: |
| 4051–4100 | 36 / 77,934 | 34 / 76,542 | 35 / 75,901 |
| 4101–4150 | 34 / 90,422 | 31 / 88,206 | 33 / 87,365 |
| 合计 | 70 / 168,356 | 65 / 164,748 | 68 / 163,266 |

第二批有 19 局首轮未解。4124 在最后一次展开首次达到 44 张归堆，4150 在倒数第二次达到 8 张。两局都触发续搜并解出。4138 的峰值在结束前 1,911 次展开时已达到，只有直接搜索解出这局。

两批共有 35 个首轮未解发牌。规则仅在 4088、4124、4150 触发续搜，三局均解出。与标准两阶段相比，规则新增这三局，少展开 1,482 个节点。直接搜索多解出 4082 和 4138，比规则多展开 5,090 个节点。

完整报告和第二批 65 份胜局轨迹独立复跑逐字节一致。独立核对了两批的 300 个方案结果、100 个峰值时点和 135 份不同的胜局轨迹。按原命令单独运行首批，报告和轨迹也逐字节一致。逐局结果见 `reports/tail_progress_routing_4051_4150/`。

~~~powershell
python -B -S -m benchmarks.compare_tail_progress_routing --verification reports/first_stage_progress_3851_4050/verification.json --first-holdout-verification reports/tail_progress_routing_4051_4100/verification.json --output-dir reports/tail_progress_routing_4051_4150_reproduction
~~~

### 末段归堆分流的终端入口

`autoplay.py --tail-progress-routed` 从发牌起点运行一次 3,750 节点首轮，同时保留续搜队列并采集峰值时点。首轮未解时只执行选中的原队列续搜或启发式分支。使用默认排序、对称去重、深度 200，分支深度为 199。输出首轮归堆峰值、首次达到峰值的展开序号、分流和累计展开量。

在两批独立发牌 seed 4051–4150 上逐局记录实际搜索调用。100 局均只运行一次首轮，65 局首轮结束，3 局只续搜，32 局只开分支。68 份胜局轨迹逐字节匹配原实验，胜负和 163,266 个实际展开节点也一致。

真实终端核对了首轮胜局、三个续搜胜局、启发式分支胜局和预算耗尽。胜局用 `replay.py --reproduce-search` 精确重跑，预算耗尽的用例保留已有输出文件。另验证了参数冲突，以及现有直接搜索、固定启发式两阶段和冻结模型分流的真实用例。逐局记录见 `reports/autoplay_tail_progress_4051_4150/verification.json`。

### 交互终端的末段归堆分流提示

`main.py` 的 `ht` 在发牌起点运行同一分流规则。首轮或续搜解出时，提示取胜局轨迹首步。分支解出时，提示取进入分支的首步。预算耗尽时显示未找到提示。落子仍由玩家输入动作编号。

用 `python -B -S main.py --seed <seed> --save-session <临时路径>` 核验 seed 4051–4150 的全部 100 局，每局连续请求两次。65 局首轮胜出，3 局续搜胜出，显示的编号和动作均与通过文件指纹核验的胜局轨迹首步相符，落子后的存档各包含该步。32 局分支预算耗尽，存档均保留发牌起点。另用历史 seed 3916 核对分支胜局，提示动作 1。seed 4005 验证续搜预算耗尽。

真实进程还核对了落子、重做和恢复单步存档后的提示限制，以及撤销、同牌重玩和恢复起点存档后的提示。seed 3916 的 `hs` 和 `ht` 可在同一牌面分别请求。单元测试核对成功与失败提示的缓存，以及取消后可以重新求解。见 `reports/terminal_tail_progress_4051_4150/verification.json`。

### 交互终端的末段分流重试提示

`ht` 耗尽节点预算时会显示还能尝试的 `h+` 和 `h2`。两种重试各用 10,000 节点上限。`h+` 继续普通 `h` 留下的搜索队列，或从当前牌面重搜。`h2` 从当前牌面用低牌压埋优先排序重搜。同一输入轮次的缓存记录已经完成的尝试，包括在 `ht` 之前发起的重试。重复 `ht` 时会根据当前缓存刷新建议，取消的重试仍可再试。

在真实终端核对同一批 32 局末段分流预算未解牌的 64 次重试。两种输入顺序均有覆盖，每局重复请求 `ht` 和两个重试命令。14 次重试显示的动作与对应桌面胜局轨迹的首步一致，覆盖 12 局。12 局执行提示动作后存档各包含同一步，另外 20 局的存档均保留原发牌。4082 两种排序都显示可落子的提示。4138 的 `h2` 未解后只剩 `h+`，随后得到胜局首步。4054 两种排序均耗尽时，重复 `ht` 仍显示预算内未找到提示。

另核对历史续搜耗尽用例 4005、原 `ht` 分支胜局 3916，以及先尝试 `h2` 再运行 `ht` 的情形。使用 4054 验证落子清除建议、撤销回到起点重新提供建议，及恢复单步存档后仍按当前牌面判断。见 `reports/terminal_tail_retry_4051_4150/verification.json`。

### 桌面的末段归堆分流求解

在发牌起点点击「末段分流求解」，后台复用终端的分流规则。状态区显示实际路径和累计展开量，回放区显示解法对应的节点上限和深度。首轮轨迹的上限为 3,750、深度 200、起点第 0 步。续搜轨迹的上限为 5,000、深度 200、起点第 0 步。分支轨迹的上限为 1,250、深度 199、起点第 1 步，完整回放包含进入分支的首步。

在真实 Tk 窗口运行 seed 4051–4150。68 局完成回放并保存了与归档逐字节一致的 trace，包含 65 局首轮胜出和 3 局续搜胜出。32 局分支用完预算，均可保存未落子的原始牌局。窗口报告的累计展开量与终端一致，共 163,266 个节点。另用历史 seed 3916 核对分支胜局的第 1 步跳转，用 seed 4005 核对续搜预算耗尽。首轮、续搜和分支各有一份桌面 trace 经终端精确重跑。

在首轮、续搜和分支三个阶段点击「停止」均取消后台搜索，保留发牌起点并恢复按钮。在最小窗口尺寸核对了按钮可见性，并用安全归堆、撤销、重做和同牌重玩检查可用状态。逐局结果见 `reports/desktop_tail_progress_4051_4150/verification.json`。

### 桌面末段分流的手动重试

桌面的末段分流达到节点预算上限时，会启用已有的两个重试按钮。默认排序和低牌压埋优先都从发牌起点重新求解，上限为 10,000 节点、深度为 200。玩家选择后才开始重试。一次重试未解出时，仍可尝试另一种排序。重试期间可点击「停止」，落子或换局会清除已有的重试选项。

在真实 Tk 窗口重跑 seed 4051–4150 中首轮未解的 35 局。末段分流在其中 3 局解出，另外 32 局均启用重试。从这 32 个发牌各跑两种排序，共 64 次手动重试。默认排序解出 5 局，低牌压埋优先解出 9 局，两种排序合计覆盖 12 局，其中 2 局两种都解出。每个成功重试都完成回放，并按保存的轨迹精确重跑。

seed 4082 的两种重试分别得到 115 步和 120 步胜局。seed 4138 换排序耗尽预算后，默认排序仍可用并解出 141 步。历史 seed 4005 验证原队列续搜耗尽预算后也能重试，默认排序解出 133 步。这四份胜局轨迹与终端同设置的导出逐字节一致。seed 4054 两种重试均耗尽后，两个按钮都停用。

用真实窗口核对了取消后保留发牌起点、安全归堆和换局后清除重试选项，以及重新运行分流后可再次提供重试。撤销落子只恢复牌面，重新运行分流才会恢复此前的重试选项。结果见 `reports/desktop_tail_retry_4051_4150/verification.json`。

### 三种发牌求解的百局计时

沿用已核验的 seed 4051–4150，直接调用 5,000 节点默认排序、固定两阶段和末段分流的实际求解入口。依次运行六轮，每局的三种方案遍历六种顺序。计时包含重新发牌、求解和分支选步。逐局结果比对、胜局归档回放、写报告以及终端和 Tk 界面耗时均在计时区间外。三条代表路径用于暖机。

本机运行 Windows 11 和 Python 3.13.14。整批中位数取六轮累计用时的中位数。逐局中位数和第 95 百分位取每种方案的 600 个样本，第 95 百分位使用最近秩。

| 方案 | 每轮解出 | 每轮展开 | 整批中位数 | 逐局中位数 | 逐局第 95 百分位 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认排序直接搜索 | 70 | 168,356 | 17.968 秒 | 78.848 毫秒 | 441.333 毫秒 |
| 固定两阶段 | 65 | 164,748 | 17.621 秒 | 79.052 毫秒 | 416.049 毫秒 |
| 末段归堆分流 | 68 | 163,266 | 17.592 秒 | 80.153 毫秒 | 419.753 毫秒 |

末段分流的整批中位数比直接搜索少 2.1%，逐局中位数高 1.7%，第 95 百分位低 4.9%，解出数少 2 局。与固定两阶段相比，末段分流多解 3 局，整批中位数只差 29 毫秒。两种方案在六轮中各有跑得更快的轮次。65 个首轮胜局在三种方案中的整批中位数均在 4.46–4.49 秒，整批差异主要来自首轮未解的 35 局。结果保留为本机同批发牌的实测。

1,800 次运行逐局核对分流、胜负、走法和搜索计数。135 份不同的归档胜局轨迹通过文件指纹检查并完整回放。按原始记录独立复算每轮耗时、逐局分位数和首轮分组，并核对每局的六种运行顺序。见 `reports/tail_progress_timing_4051_4150/timings.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.time_tail_progress_routing --verification reports/tail_progress_routing_4051_4150/verification.json --output-dir reports/tail_progress_timing_4051_4150_reproduction
~~~

### 首轮暂停队列与五局续搜胜局

沿用 seed 4051–4150 中首轮未解的 35 局。记录 3,750 节点暂停时的当前牌面与堆里靠前的 20 个有效候选，包括归堆张数、深度、优先级和是否有可立即归堆的牌。26 局停在生成后继的途中，9 局刚从堆中取出当前牌面、尚未展开。续搜信号只使用待展开牌面，后者也包括尚未展开的当前牌面。堆排名按暂停时已有候选排序，新生成的候选随后仍可插到前面。

沿原队列续搜至 5,000 节点共解出五局。暂停时，五局的实际胜局前缀都已在堆中。逐步回放归档，核对前缀的完整动作和实际展开序号。

| 发牌 seed | 首轮旧峰值 | 胜局前缀的归堆张数 | 暂停时堆排名 | 续搜后展开该前缀 | 续搜后首次超过旧峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4082 | 15 | 14 | 10 | 第 14 次展开 | 第 29 次展开 |
| 4088 | 22 | 22 | 1 | 第 1 次展开 | 第 2 次展开 |
| 4124 | 44 | 45 | 1 | 第 1 次展开 | 第 1 次展开 |
| 4138 | 19 | 16 | 26 | 第 439 次展开 | 第 448 次展开 |
| 4150 | 8 | 9 | 1 | 第 1 次展开 | 第 1 次展开 |

4082 和 4138 的旧峰值分别在暂停前 2,286 和 1,911 次展开达到。两局恢复搜索后都从归堆数低于旧峰值的另一条路径开始走向胜局。现行末段峰值规则覆盖的三局，胜局前缀都已经排在堆首。

| 续搜条件 | 触发局数 | 续搜解出 | 触发但预算内未解出 |
| --- | ---: | ---: | ---: |
| 现行末段峰值规则 | 3 | 3 | 0 |
| 现行规则或待展开牌面的最高归堆数超过旧峰值 | 3 | 3 | 0 |
| 现行规则或待展开牌面的最高归堆数达到旧峰值 | 15 | 3 | 12 |
| 现行规则或前 20 个待展开牌面之一距旧峰值至多一张且可立即归堆 | 11 | 3 | 8 |
| 现行规则或待展开牌面的最高归堆数距旧峰值至多一张 | 28 | 4 | 24 |

最后一项额外覆盖 4082。表中的未解出按同一个 5,000 节点续搜上限计算。这些信号用已观察过的 35 局作诊断，新发牌留待独立验证。

采集前后的首轮结果和续搜结果逐局一致，完整搜索观察器也复现了归档走法与计数。独立检查逐一弹出暂停时堆的副本以核对候选顺序，并用游戏规则复核归堆动作及五条胜局路径。报告复跑逐字节一致。见 `reports/paused_frontier_4051_4150/analysis.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.analyze_paused_frontier --verification reports/tail_progress_routing_4051_4150/verification.json --output-dir reports/paused_frontier_4051_4150_reproduction
~~~

### 250 节点短探测的同预算回查

沿用首轮 3,750 节点和总上限 5,000。现行末段规则已选择续搜时，沿原队列继续。其余首轮未解发牌先将原队列提高到 4,000 节点。探测解出即返回，探测刷新旧峰值且仍有待续工作时推进到 5,000，其余用 1,000 节点搜索同一个启发式后继。候选仅用于离线回查。

| 已观察的发牌 | 方案 | 解出 | 实际展开节点 |
| --- | --- | ---: | ---: |
| seed 4051–4150 的 35 局首轮未解牌 | 直接搜索 | 5/35 | 135,775 |
| 同上 | 固定两阶段 | 0/35 | 132,167 |
| 同上 | 现行末段分流 | 3/35 | 130,685 |
| 同上 | 加 250 节点短探测 | 4/35 | 131,019 |
| 早期五局已知启发式分支胜局 | 现行末段分流 | 5/5 | 16,112 |
| 同上 | 加 250 节点短探测 | 2/5 | 16,654 |

新探测在 4082 上把峰值从 15 提高到 33，沿原队列继续后解出。4131 的峰值从 3 提高到 5，继续到上限后仍未解出。4138 的 250 节点探测实际增加 209 次展开，峰值仍为 19，转入分支后未解出。连同原有 65 局首轮胜局，同一百局的四个方案分别解出 70、65、68、69 局。

早期五局专用于检查原有分支胜局能否保留。3856 和 4015 按现行规则直接续搜，两局仍解出。3882、3889、3916 的探测均未刷新峰值，原来的 1,250 节点分支可以解出，缩至 1,000 节点时三局均未解出。三局的已知覆盖损失支持保留现行分流；250 节点探测留作离线对照。历史样本按已知分支胜局筛选，单列结果供复核。

用独立单次搜索重算 40 局的选路、峰值、展开计数和完整走法。逐局核对已分配与实际入树节点，计入每次搜索的起始节点。报告和六份候选胜局轨迹复跑逐字节一致。见 `reports/tail_progress_probe_4051_4150/comparison.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.compare_tail_progress_probe --frontier-verification reports/paused_frontier_4051_4150/verification.json --historical-verification reports/buried_first_restart_3851_4050/verification.json --output-dir reports/tail_progress_probe_4051_4150_reproduction
~~~

### 两种重试排序的等额预算分配

用 seed 4051–4150 中末段分流耗尽预算的 32 局作回查。每局评估默认排序及低牌压埋优先各四档预算，所有搜索均从发牌起点开始，深度为 200，启用对称去重。对照两个单排序 10,000 节点方案，以及两个执行顺序下的 2,500＋7,500、5,000＋5,000、7,500＋2,500 节点分配。首段解出就结束，否则才计入第二段。相同排序和预算的搜索结果跨方案复用，实际展开量只统计该方案执行的搜索。

| 首段 | 次段 | 解出 | 实际展开节点 |
| --- | --- | ---: | ---: |
| 默认 10,000 | — | 5/32 | 236,894 |
| 低牌压埋优先 10,000 | — | 9/32 | 196,455 |
| 默认 2,500 | 低牌压埋优先 7,500 | 8/32 | 210,706 |
| 默认 5,000 | 低牌压埋优先 5,000 | 8/32 | 224,279 |
| 默认 7,500 | 低牌压埋优先 2,500 | 9/32 | 228,281 |
| 低牌压埋优先 2,500 | 默认 7,500 | 9/32 | 214,140 |
| 低牌压埋优先 5,000 | 默认 5,000 | 8/32 | 203,848 |
| 低牌压埋优先 7,500 | 默认 2,500 | 8/32 | 196,407 |

双排序先按解出局数、再按累计展开量排序。最靠前的方案是先用 2,500 节点低牌压埋优先，未解时再用 7,500 节点默认排序。它在首段解出 4 局，次段补回 5 局。相对全额低牌压埋优先，新增 4118、4122、4138，少解 4062、4098、4103，多展开 17,685 个节点，约 9.0%。同样的排序配额若先跑默认 7,500，胜局集合相同，多展开 14,141 个节点。

这批牌已经用于前期验收。后续将冻结最靠前的双排序方案，用新发牌检验覆盖差异。独立用可续搜队列核对了 256 个单次搜索结果，重算了 256 个方案与发牌组合的阶段、预算和结果，并实跑代表性的首段胜局、次段胜局和两段未解。40 份胜局轨迹和报告复跑逐字节一致。见 `reports/tail_retry_allocations_4051_4150/comparison.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.compare_tail_retry_allocations --terminal-verification reports/terminal_tail_retry_4051_4150/verification.json --output-dir reports/tail_retry_allocations_4051_4150_reproduction
~~~

### 在新发牌上复核双排序重试

首次求解 seed 4151–4200 前，冻结低牌压埋优先 2,500 节点加默认排序 7,500 节点的双排序方案。与两个全额 10,000 节点单排序方案比较，仅对现行末段分流未解的发牌运行重试。正式归档链核对 87 个训练发牌、17 个验证发牌、100 个校准发牌及 650 个既往评估发牌。另复查 143 个可能含相关 seed 或区间的本地文本归档，两项检查均无重叠。检查结果见 `reports/tail_retry_holdout_design_4151_4200/isolation.json`。

末段分流共解出 34/50，包含 31 局首轮胜局、1 局续搜胜局和 2 局分支胜局，合计展开 88,355 个节点。下面的重试展开量只计入 16 个未解发牌上的追加搜索。

| 追加方案 | 重试解出 | 加上末段分流后的总覆盖 | 重试展开节点 |
| --- | ---: | ---: | ---: |
| 默认排序 10,000 | 9/16 | 43/50 | 107,098 |
| 低牌压埋优先 10,000 | 3/16 | 37/50 | 119,353 |
| 低牌压埋优先 2,500，未解再用默认排序 7,500 | 6/16 | 40/50 | 118,143 |

双排序的首段无胜局，六局均由次段解出。全额默认排序也解出了这六局，并额外解出 4171、4188 和 4200，累计少展开 11,045 个节点。全额低牌压埋优先独有 4182，两种全额单排序合计覆盖 10 个未解发牌。历史 32 局和新批 16 局的两种单排序相对表现不同，当前保留手动排序选择，冻结双排序留作离线对照。

用独立单次搜索复核了 50 个分流结果、64 次追加搜索和 48 个重试方案结果。报告及 52 份胜局轨迹复跑逐字节一致。模拟隔离记录出现重叠时，命令在创建输出目录前拒绝执行。见 `reports/tail_retry_holdout_4151_4200/comparison.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.verify_tail_retry_holdout --calibration-verification reports/tail_retry_allocations_4051_4150/verification.json --isolation reports/tail_retry_holdout_design_4151_4200/isolation.json --output-dir reports/tail_retry_holdout_4151_4200_reproduction
~~~

### 两种重试排序的首处分歧与胜局前缀

沿用 seed 4051–4150 的 32 局和 seed 4151–4200 的 16 局末段分流未解牌。两种排序都从发牌起点使用 10,000 节点、深度 200 和对称去重。观察器区分已生成入队、已实际展开和被判为重复的后继。对 18 局独有胜局，逐步核对归档路径在两种排序中的实际坐标及对称等价位置。

| 发牌区间 | 默认独有 | 低牌压埋优先独有 | 都解出 | 都未解出 |
| --- | ---: | ---: | ---: | ---: |
| 4051–4150 的 32 局 | 3 | 7 | 2 | 20 |
| 4151–4200 的 16 局 | 7 | 1 | 2 | 6 |
| 合计 | 10 | 8 | 4 | 26 |

首次不同牌面出现在第 2–18 次展开，中位数为第 3 次。48 局按实际坐标和对称等价判定的首处分歧一致。各局的两个分歧候选归堆数相同，默认候选的下一张归堆阻塞分数更低，低牌压埋优先候选的压埋惩罚更低。

18 局独有胜局中，落败排序最先漏掉的胜局前缀都有实际坐标或对称等价牌面入队，直到结束都未展开。14 局中，落败排序能展开的最深等价胜局位置在第 10 步以内。以 4062 为例，两种排序在根展开时均生成了最终胜局的第一步，低牌压埋优先在第 2 次展开取出该牌面。4138 同样在第 2 次展开，但由默认排序取出最终胜局的第一步。4182 的关键第 5 步在两种排序中都于第 5 次展开时生成，只有低牌压埋优先随后取出并展开。

额外回查了两个排序的前 250 次展开。只选归堆峰值更高的一方时，34 局能分出高低，18 个独有胜局中选对 8 局、选错 6 局，另外 4 局持平。峰值相同时加上「更早达到峰值」后，独有胜局中选对 9 局、选错 8 局，1 局持平。两种规则遇到持平都选默认，在两批分别覆盖 6 局和 8 局。固定默认分别覆盖 5 局和 9 局。该回查未将两次探测开销计入固定 10,000 节点预算，也未显示稳定覆盖增益。

96 个搜索的胜负、走法和计数均匹配归档。独立使用克隆牌面观察器复核 48 局的首处分歧和早期进度，并核验 18 条独有胜局轨迹在两种排序中的 4,394 个前缀记录。报告复跑逐字节一致。见 `reports/retry_order_divergence_4051_4200/analysis.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.analyze_retry_order_divergence --calibration-verification reports/tail_retry_allocations_4051_4150/verification.json --holdout-verification reports/tail_retry_holdout_4151_4200/verification.json --output-dir reports/retry_order_divergence_4051_4200_reproduction
~~~

### 首处分歧的双分支重试

沿用两批共 48 个历史未解发牌。两种排序从原发牌同步搜索，在首个选中不同对称类牌面的位置暂停，尚未为两个候选生成后继。根据各自的入树记录重建动作前缀。定位成本包括两棵树的起点及全部实际入树节点。从 10,000 节点上限扣除这些成本，将余量平分给两次从候选牌面开始的独立搜索。每支沿用产生候选的排序，剩余深度为 200 减去该前缀长度。比较两种分支顺序，首支解出时仅计入该支和定位成本。

| 方案 | 前批解出 / 32 | 后批解出 / 16 | 合计解出 / 48 | 合计展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 全额默认排序 | 5 | 9 | 14 | 343,992 |
| 全额低牌压埋优先 | 9 | 3 | 12 | 315,808 |
| 默认候选先搜 | 8 | 2 | 10 | 324,745 |
| 低牌压埋优先候选先搜 | 8 | 2 | 10 | 304,570 |

每局定位计入 20–164 个入树节点，共 2,828 个入树节点和 314 次展开。两种分支顺序解出的发牌相同。默认先搜有 3 局首支即解，低牌压埋优先先搜有 8 局首支即解，后者少展开 20,175 个节点。全额单排序的 18 个独有胜局中，双分支保留了默认独有的 1 局和低牌压埋优先独有的 6 局。双分支的十局都在两个全额单排序的胜局并集中。该离线分配的覆盖低于两个单排序基线，现有重试保留各自独立入口。

用单线程独立复核 96 次候选定位、96 次分支搜索及 96 个执行顺序结果。每个方案的实际入树量和已用配额都在 10,000 节点内。报告和 11 份胜局轨迹复跑逐字节一致。见 `reports/retry_divergence_branches_4051_4200/comparison.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.compare_retry_divergence_branches --divergence-verification reports/retry_order_divergence_4051_4200/verification.json --output-dir reports/retry_divergence_branches_4051_4200_reproduction
~~~

### 两种重试的牌列评分缓存

在两批共 48 个历史未解发牌上重跑默认和低牌压埋优先的全额 10,000 节点重试。基线使用提交 `9332090` 的 `solver.py`，两组共用同一份 `game_model.py`。用 `cProfile` 定位两个排序的共同开销，再为不可变牌列缓存尾部连续牌组长度和低牌压埋惩罚。每次搜索最多缓存 4,096 个牌列，续搜继续使用同一个缓存。归堆阻塞及其他牌面特征仍按各个牌面计算。

完整基线剖析逐局复现 96 次重试。默认排序的牌面评分累计约 26.45 秒，占受测搜索 16.8%。低牌压埋优先的牌面评分累计约 19.45 秒，占 17.5%。尾部连续牌组和压埋两项累计分别约 17.17 秒和 12.73 秒。此处累计值含分析开销，用于定位热点。另用五局两种排序的早期牌面直接比较 5,000 次评分，逐项一致。seed 4054 的缓存样例在两段续搜中命中 79,424 次、未命中 216 次，独立求解从新缓存开始。

正式计时在同一进程进行四轮配对，每局每种排序各有两轮先运行基线、两轮先运行缓存版本。CPU 时间和经过时间均在发牌后开始、求解返回时结束。每次计时之外检查完整动作、结束原因、展开数、探索数、生成数与最大队列大小。

| 排序 | 每轮求解数 | 基线 CPU 中位数 | 缓存版 CPU 中位数 | CPU 时间减少 |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 48 | 37.328 秒 | 34.211 秒 | 8.35% |
| 低牌压埋优先 | 48 | 36.398 秒 | 32.898 秒 | 9.62% |
| 两种合计 | 96 | 73.727 秒 | 67.109 秒 | 8.98% |

两种合计的经过时间中位数由 74.712 秒降至 68.026 秒。四轮中，两个排序的缓存版 CPU 累计用时均低于同轮基线。768 次计时求解的完整结果均与归档一致。独立复算四轮统计和实际执行顺序，并核对当前 `solver.py` 指纹。见 `reports/retry_scoring_optimization_4051_4200/profile.json`、`timings.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.measure_retry_scoring --verification reports/retry_order_divergence_4051_4200/verification.json --profile --output reports/retry_scoring_optimization_4051_4200_reproduction/profile.json
python -B -S -m benchmarks.measure_retry_scoring --verification reports/retry_order_divergence_4051_4200/verification.json --output reports/retry_scoring_optimization_4051_4200_reproduction/timings.json
~~~

### 按动作更新单步牌面键

已知上一牌面和成功执行的动作时，只更新变化的牌列、空当槽或归堆。其他不可变元组和牌的键直接复用。列移入空当时以旧牌面的首个空槽处理自动选位。求解与策略后继筛选都传入已执行的动作，并保留旧接口供只提供上一牌面键的调用使用。

从 26 条归档胜局提取 3,089 个牌面，逐个重放 54,847 个合法后继。五种移动的增量键均与完整重建一致，其中包括 8,447 次多张牌移动、9,662 次空当自动选位，自动选位有 6,126 次落入编号非 0 的空当。沿用两批共 48 个发牌，各用普通和对称等价判定运行启发式策略，96 次游玩的动作、访问量和结束原因均与旧调用路径一致。

配对基线使用 `d109d0a` 中的求解器和牌局模型，两个版本各用自己的牌局类型，确保命中各自的标准牌面路径。沿用 48 个归档发牌、两种排序和 10,000 节点上限，进行两轮交替顺序的计时。每次比较完整走法、结束原因与搜索计数。

| 排序 | 每轮求解数 | 基线 CPU 中位数 | 增量更新 CPU 中位数 | CPU 时间减少 |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 48 | 29.953 秒 | 24.492 秒 | 18.23% |
| 低牌压埋优先 | 48 | 28.766 秒 | 23.641 秒 | 17.82% |
| 两种合计 | 96 | 58.719 秒 | 48.133 秒 | 18.03% |

整批经过时间中位数从 59.250 秒降至 48.434 秒。384 次计时求解的动作、结束原因及计数都与归档一致。重新核对各组运行顺序、两份当前源码的指纹及时间统计。见 `reports/retry_state_key_optimization_4051_4200/timings.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.measure_retry_scoring --verification reports/retry_order_divergence_4051_4200/verification.json --baseline d109d0a --rounds 2 --output reports/retry_state_key_optimization_4051_4200_reproduction/timings.json
~~~

### 复用标准求解已校验的动作

标准牌局枚举候选时已检查牌序、落点和可搬张数。无观察器的标准搜索直接用这些候选构建下一牌面，与公开 `apply_move` 共用移动逻辑。公开调用先校验，观察器可编辑候选的搜索和自定义牌局仍使用公开接口。

从 26 条归档胜局的 3,089 个移动前牌面逐一比较 54,847 个候选执行后的完整牌面键，五种移动均一致，源牌面保持原样。候选包括 8,447 次多张牌移动和 9,662 次空当自动选位。公开接口拒绝 15,445 次跨五种移动类型的无效索引测试，牌面未改动。10 次搜索在 2,500 节点处暂停，上限提高至 10,000 节点后续搜，完整结果与归档一致。4 次带观察器的对照中，18,201 个子节点回调与基线一致，其中 4,782 条为观察器插入后被拒绝的候选。

在 Windows 11、Python 3.13.14 下与 `1a250e2` 配对计时。沿用 48 个归档发牌、两种排序、10,000 节点上限和两轮交替顺序。两版本各使用自己的求解器和牌局模型。表中的 CPU 时间为两轮整批累计值的中位数。

| 排序 | 每轮求解数 | 基线 CPU | 复用校验后 CPU | CPU 时间减少 |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 48 | 25.586 秒 | 23.672 秒 | 7.48% |
| 低牌压埋优先 | 48 | 24.781 秒 | 22.695 秒 | 8.42% |
| 两种合计 | 96 | 50.367 秒 | 46.367 秒 | 7.94% |

整批经过时间中位数由 50.726 秒降至 46.649 秒。384 次计时求解的完整走法、结束原因和搜索计数均与归档一致。已独立复算计时统计，并核对两份源码的指纹与配对顺序。见 `reports/retry_move_validation_4051_4200/timings.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.measure_retry_scoring --verification reports/retry_order_divergence_4051_4200/verification.json --baseline 1a250e2 --rounds 2 --output reports/retry_move_validation_4051_4200_reproduction/timings.json
~~~

### 逐张检查列尾可移动牌组

标准牌局枚举列尾牌组时，从单张开始逐张向前扩展。每次扩展只检查新增的相邻两张牌中靠前的一张是否大一且颜色相反，遇到首处不合规则的相邻牌就停止。自定义牌局及覆盖序列校验的实例继续调用各自的完整校验。空列容量与候选顺序沿用原规则。

与 `d46418b` 逐项比较 26 条归档胜局的 3,089 个牌面及 16 个固定种子游走产生的 769 个牌面，五种移动共 50,862 个候选的类型、坐标、张数和先后顺序均一致。在这些牌面上复算序列检查次数，相邻牌比较从 17,130 次降为 14,478 次，其中有 1,791 个通过校验的牌组至少包含三张牌。

在 Windows 11、Python 3.13.14 下与 `d46418b` 配对计时。沿用 48 个归档发牌、两种排序、10,000 节点上限和两轮交替顺序。下表的 CPU 时间取两轮整批累计值的中位数。

| 排序 | 每轮求解数 | 基线 CPU | 逐张检查后 CPU | CPU 时间减少 |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 48 | 24.961 秒 | 23.922 秒 | 4.16% |
| 低牌压埋优先 | 48 | 23.773 秒 | 22.805 秒 | 4.07% |
| 两种合计 | 96 | 48.734 秒 | 46.727 秒 | 4.12% |

整批经过时间中位数由 49.010 秒降至 46.930 秒。384 次计时求解的完整走法、结束原因和搜索计数均与归档一致，另核对了配对顺序、源码指纹和计时汇总。见 `reports/retry_suffix_scan_4051_4200/timings.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.measure_retry_scoring --verification reports/retry_order_divergence_4051_4200/verification.json --baseline d46418b --rounds 2 --output reports/retry_suffix_scan_4051_4200_reproduction/timings.json
~~~

### 三次搜索优化的独立 50 局对照

固定发牌 seed 4201–4250，从每局初始牌面直接求解，与前三项改动验收时的 48 局无重叠。使用已经有牌列评分缓存的 `d109d0a` 作为基线，与 `3c81615` 的求解器和牌局模型比较，度量增量牌面键、复用移动校验和逐张检查列尾牌组的合计收益。

两个版本各用自己的牌局类型。计时前逐局核对初始牌面，搜索使用 10,000 节点、深度 200 和对称判定。每局分别用默认及低牌压埋优先排序，做两轮配对，每个发牌和排序组合都有一轮基线先跑、一轮当前版先跑。CPU 时间和经过时间均从发牌后开始计量，到求解返回时结束。每次计时之外核对完整走法、结束原因、探索数、展开数、生成数和最大队列大小。

| 排序 | 两版各自解出 | 基线整批 CPU 中位数 | 当前版整批 CPU 中位数 | CPU 时间减少 |
| --- | ---: | ---: | ---: | ---: |
| 默认 | 39/50 | 11.414 秒 | 8.086 秒 | 29.16% |
| 低牌压埋优先 | 30/50 | 16.359 秒 | 11.602 秒 | 29.08% |
| 两种合计 | 69/100 | 27.773 秒 | 19.688 秒 | 29.11% |

Windows 11 和 Python 3.13.14 下，整批经过时间中位数由 27.900 秒降至 19.900 秒。在逐局合计两种排序并取两轮平均后，全部 50 局均节省 CPU 时间，中位数为 140.6 毫秒，第 10 和第 90 百分位分别为 15.6 和 392.2 毫秒。28 局两种排序都解出，11 局仅默认排序解出，2 局仅低牌压埋优先解出，9 局两种排序都用完预算。

400 次计时求解结果逐项一致。69 条胜局在两个版本各回放一次，核对 7,265 步的实际牌面。固定抽取五个发牌，在两种排序和两个版本上另做 20 次不计时重跑，结果均与保存的完整走法和计数一致。原始计时及完整结果见 `reports/search_optimization_holdout_4201_4250/timings.json`，逐局节省分布和核验记录见同目录的 `verification.json`。

~~~powershell
python -B -S -m benchmarks.measure_retry_scoring --seed-start 4201 --seed-count 50 --baseline d109d0a --rounds 2 --output reports/search_optimization_holdout_4201_4250_reproduction/timings.json
~~~

### 在独立 50 局比较 10,000 与 12,500 节点

固定发牌 seed 4251–4300。每个发牌从初始牌面分别运行默认和低牌压埋优先两种排序。用 `d109d0a` 的 10,000 节点作为 CPU 参照，与当前版的 10,000 和 12,500 节点同局对照，三组均用深度 200 和对称判定。

计时范围从发牌结束到求解返回，每组都独立从初始牌面搜索。总共三轮，每个发牌和排序组合中的每组各在第一、第二和第三位运行一次。两个版本的 10,000 节点结果按完整走法、结束原因、节点计数和最大队列大小逐项比较。12,500 节点档保留独立结果，用于核查新增和丢失胜局。

| 排序 | 10,000 节点胜局 | 12,500 节点胜局 | 旧版 10,000 CPU | 当前版 10,000 CPU | 当前版 12,500 CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 39/50 | 40/50 | 15.484 秒 | 10.703 秒 | 12.547 秒 |
| 低牌压埋优先 | 28/50 | 31/50 | 21.922 秒 | 15.875 秒 | 19.234 秒 |
| 任一排序解出，CPU 合计两种排序 | 45/50 | 46/50 | 37.641 秒 | 26.578 秒 | 31.781 秒 |

默认排序新增 seed 4252，低牌压埋优先新增 seed 4258、4269 和 4291。seed 4291 是唯一在 10,000 节点时两种排序都未解出、12,500 节点时解出的发牌。两种排序都保留原有胜局。

表中 CPU 时间取三轮整批累计值的中位数。Windows 11 和 Python 3.13.14 下，当前版 12,500 节点的整批 CPU 时间比旧版 10,000 节点少 15.57%，比当前版 10,000 节点多 19.58%。三档的整批经过时间中位数依次为 38.171、26.967 和 32.193 秒。

按每个发牌合计两种排序，再取三轮平均，当前版 12,500 节点相对旧版 10,000 节点在 50 局均节省 CPU 时间，中位数为 91.1 毫秒，第 10 和第 90 百分位为 15.6 和 234.4 毫秒。相对当前版 10,000 节点，41 局用时增加，3 局相同，6 局减少，逐局差值中位数为多用 85.9 毫秒。

900 次计时求解中，同预算的两个版本完整结果一致，各组在三轮间也复现同一结果。10,000 节点的 67 条胜局在两个版本分别回放，12,500 节点的 71 条胜局全部回放，其中原有 67 条路径逐项保留。另从 5,000 节点启动可续搜接口，43 次实际续搜至 10,000 节点，33 次从 10,000 节点继续至 12,500 节点。两档共 200 个分段结果与直接求解一致。逐局结果与耗时分布见 `reports/retry_node_budget_holdout_4251_4300/timings.json` 和 `verification.json`。

~~~powershell
python -B -S -m benchmarks.compare_retry_node_budgets --seed-start 4251 --seed-count 50 --baseline d109d0a --output reports/retry_node_budget_holdout_4251_4300_reproduction/timings.json
~~~

### 桌面和终端的 12,500 节点续搜

某个排序的 10,000 节点档用尽时，桌面相应按钮切换到该排序的续搜操作，终端则提示 `h++`（默认排序）或 `h2+`（低牌压埋优先）。操作复用对应的队列，累计上限为 12,500 节点。另一排序的重试或续搜仍可用，同一轮输入中重复成功的终端提示会显示缓存的走法。

在真实 Tk 窗口中，seed 4252 用默认排序从原队列解出 108 步并播放，seed 4291 用低牌压埋优先排序得到 92 步解法的首步提示。后者可以直接播放缓存的完整解法。两条 trace 的预算均为 12,500 节点，深度均为 200，排序、完整路径和搜索计数与实验归档一致。两条轨迹均在真实窗口重新加载并单步核对，与终端的精确重跑一致。

实际终端上，`h++` 与 `h2+` 分别为两局给出可输入的动作 17 和 22，重复提示一致。落子后再调用原续搜命令会提示先取得该牌面的 10,000 节点队列。另在真实窗口用停止按钮取消追加搜索，求解器返回 `cancelled`，牌面保持原样。同一窗口换到 seed 56 时，上一局的队列随界面状态清除。见 `reports/interactive_extended_retry/verification.json` 及其中引用的两份 trace。

seed 4291 同时保有两个追加队列时，所有播放控件在最小窗口宽度下均完整显示。默认排序用完 12,500 节点后，低牌压埋优先排序仍保有原队列，继续后解出该局。两份桌面导出保留 Windows 保存时的原始字节，便于按核验记录核对 SHA-256。

~~~powershell
python main.py --seed 4252
python main.py --seed 4291
python replay.py reports/interactive_extended_retry/seed_004252.json --reproduce-search
python replay.py reports/interactive_extended_retry/seed_004291.json --reproduce-search
~~~

第一局依次输入 `h`、`h+`、`h++`。第二局依次输入 `h2`、`h2+`。

### 从中途存档恢复追加续搜

从上轮胜局取合法落子前缀，在真实桌面窗口走牌并保存。seed 4291 的最后一轮以批量归堆完成两步。重新载入这两份中途存档后，选定排序的 10,000 节点都用尽，12,500 节点档沿同一队列得到下表的结果。完整后缀、结束原因、生成数、探索数、展开数和最大队列均与从恢复牌面独立求解一致。

| 发牌 | 排序 | 存档轮数 | trace 续搜起点 | 搜索后缀 | 生成节点 | 实际终端提示编号 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4252 | 默认 | 5 | 第 5 步 | 103 步 | 11,227 | 1 |
| 4291 | 低牌压埋优先 | 6 | 第 7 步 | 85 步 | 10,431 | 16 |

seed 4291 从第 7 步撤销整组归堆回到第 5 步，再重做回到第 7 步。桌面和终端均在切换牌面后清除两种排序的队列，重搜时重新产生各自的队列。终端可执行追加档给出的首步并保存，保留原有操作分组。重新加载完整 trace 后，桌面跳到续搜起点保存的存档，与终端按同一步号导出的存档逐字节一致。单步继续后的牌面也与独立求解的第一步相同。见 `reports/midgame_extended_retry/verification.json` 及其中的两份原始存档与 trace。

~~~powershell
python gui.py --resume reports/midgame_extended_retry/session_004291.json
python main.py --resume reports/midgame_extended_retry/session_004291.json
python replay.py reports/midgame_extended_retry/trace_004291.json --reproduce-search --at-step search-start --save-session reports/midgame_extended_retry_reproduction/search-start.json
~~~

终端在 seed 4291 输入 `h2`、`h2+`。seed 4252 使用同目录的 `session_004252.json`，依次输入 `h`、`h+`、`h++`。本次核验另将 seed 4291 的 trace 副本中生成数增加 1，验证现有重跑命令仍以路径是否相同判定成功。两份交付 trace 的实际节点计数已独立核对。

### 可选核对重跑的搜索计数

给 `replay.py --reproduce-search` 加 `--check-search-counts`，会同时比较完整路径和 trace 中的 `explored_nodes`、`generated_nodes`、`max_frontier`。命令逐项打印记录值与重跑值，`same_search_counts: True` 表示三项均匹配。需要三个非负整数计数。使用 `--save-session` 时，开启计数核对的命令通过后才导出。

两份 12,500 节点中途 trace 与三份早期归档均通过核对，覆盖默认排序、低牌压埋优先、从发牌开始、从分支或存档步号开始。seed 4291 从第 7 步重跑，探索 8,966、生成 10,431、最大队列 1,121。从同一步导出的存档与原路径核对模式导出的文件逐字节一致。

逐项把 seed 4291 副本的三个计数各增加 1、删除各个字段、使用无效计数或移除整组统计，开启计数核对都会返回退出码 `1`，已有导出文件保持原样。只重跑路径的老用法在计数改写和缺字段的副本上仍得到相同走法。见 `reports/replay_search_counts/verification.json`。

~~~powershell
python replay.py reports/midgame_extended_retry/trace_004291.json --reproduce-search --check-search-counts --at-step search-start --save-session reports/replay_search_counts_reproduction/search-start.json
~~~

### 批量复核 Git 跟踪的搜索 trace

以提交 `3c83829` 的文件清单为准，从 150 份已跟踪 JSON 中找到 113 份搜索 trace。逐份调用 `replay.py --reproduce-search --check-search-counts`，全部匹配完整路径、探索节点数、生成节点数和最大队列。覆盖默认排序 72 份、低牌压埋优先 41 份，节点上限从 1,250 到 12,500，共 16 档，其中 15 份从正数步号开始续搜。

命令记录每份 trace 的大小、SHA-256、退出状态和诊断。在两种 Git 自动换行设置下，113 份 trace 的检出字节一致，且与工作区复核前后字节相同。另独立比对既有清单中的 137 条文件引用，大小与 SHA-256 均吻合。按同一提交重跑生成的报告逐字节相同。报告见 `reports/tracked_search_trace_audit/verification.json`。

~~~powershell
python -B -S -m benchmarks.verify_tracked_search_traces --revision 3c83829 --output reports/tracked_search_trace_audit_reproduction/verification.json
~~~

### 价值损失首步选步的独立 50 局复核

固定 seed 4301–4350，复用原比较数据上的两个 v4 checkpoint，训练随机 seed 均为 123，价值损失权重为 0 和 0.1。核对两份 checkpoint 的 SHA-256、共有训练参数和监督、对比、验证划分。新发牌与两个 checkpoint 记录的训练、验证及辅助数据发牌隔离，也与九份既有归档中 seed 3751–4300 的 550 个评估发牌无重叠。

直接求解使用 5,000 节点。三个分支方案先执行相同的 3,750 节点搜索，失败后从启发式或模型组合评分排名第二的对称不等价后继搜索 1,250 节点。直接与首轮深度为 200，分支深度为 199。首轮解出 35 局，剩余 15 局的 45 次选步对应 26 个不同的实际分支。

| 方案 | 解出 | 累计实际展开 | 相对直接求解独有胜局 |
| --- | ---: | ---: | --- |
| 直接求解 | 36/50 | 74,987 | — |
| 启发式第二名 | 37/50 | 71,094 | 4327 |
| 原比较模型，价值权重 0 | 36/50 | 71,228 | — |
| 原比较模型，价值权重 0.1 | 36/50 | 71,684 | — |

两份模型在 50 个初始牌面的 1,749 个合法候选上给出不同的原始分数。价值权重改变了 seed 4311、4325、4338 的分支选择。两组模型解出同一组 36 局，权重 0.1 多展开 456 个节点。启发式保留直接求解的全部胜局，并补回 seed 4327。

独立重跑了 126 次搜索，重新计算了 45 次分支选步、四组逐局结果和配对汇总。73 份胜局 trace 全部验证并精确重跑，完整复跑的报告及轨迹逐字节一致。将既有评估发牌 4300、旧留出发牌 3751 或训练证据发牌 3701 加入新批次时，隔离检查均拒绝。见 `reports/initial_fallback_value_holdout_4301_4350/comparison.json` 和 `verification.json`。

~~~powershell
python -B -m benchmarks.compare_initial_fallback_value_holdout --training-verification reports/initial_fallback_ablation_123/verification.json --output-dir reports/initial_fallback_value_holdout_4301_4350_reproduction
~~~

复跑使用本地保存的训练归档、checkpoint 和九份既有评估归档。

### 价值损失独立批次的全首步诊断

对 seed 4301–4350 中首轮未解出的 15 局，按实际坐标逐一搜索 527 个合法首步。每个分支使用 1,250 节点、深度 199 和默认排序，分支内部开启对称判定。上轮已搜索的 26 个分支逐字段复现。这里有 167 个对称类，50 个获胜首步分布在 7 局、18 个对称类。若预知每局的获胜首步，单分支方案在这一批的上限为 42/50。

seed 4327 的唯一获胜首步是把第 1 列末尾两张牌移到第 7 列。启发式选中该动作，两份模型均选择把第 1 列顶牌放入空当 F0。获胜动作在三种排序中均是其对称类的代表。

| 排序 | 4327 获胜首步的实际坐标名次 | 去重后的代表名次 |
| --- | ---: | ---: |
| 启发式 | 2 | 2 |
| 原比较模型，权重 0 | 30 | 11 |
| 原比较模型，权重 0.1 | 33 | 11 |

四个对称类出现同类坐标的胜负差异，分别在 seed 4302、4315、4325、4337。seed 4337 的两个获胜首步把第 6 列顶牌移入 F2 或 F3，三种排序都把同类的 F0 保留为代表，该代表耗尽预算。对称去重在 45 次第二名选择中改变 4 次实际选步，各方法去重前后的第二名胜局名单一致。三种固定第二名方案共同漏过的可解发牌为 4302、4317、4318、4325、4337。

独立重跑 15 次首轮和 527 次分支搜索，重新计算三种排序各 527 条名次。50 份获胜轨迹重新回放并核对完整搜索结果，完整复跑的报告与轨迹逐字节一致。见 `reports/initial_fallback_value_successors_4301_4350/successors.json` 和 `verification.json`。复跑沿用上轮的核验记录及两份本地冻结 checkpoint。

~~~powershell
python -B -m benchmarks.analyze_initial_fallback_value_holdout --verification reports/initial_fallback_value_holdout_4301_4350/verification.json --output-dir reports/initial_fallback_value_successors_4301_4350_reproduction
~~~

### 后继状态价值与动作组合评分的对照

对已核验的 15 局、527 个首步后继使用权重 0.1 的原比较 v4 checkpoint。动作组合评分仍从初始牌面给合法动作打分，再加同一启发式调整。后继状态价值在实际落子后的牌面上读取价值输出，按分数降序排列，并在并列时采用合法动作原顺序。价值训练的目标是 `1 − 剩余步数 / 深度` 截断至 `[0, 1]`，本轮用既有 1,250 节点分支的实际胜负评价排序。

在同一发牌内，每个获胜后继与失败后继配对。获胜分数较高计 1 分，并列计 0.5，失败分数较高计 0 分。实际坐标比较包含全部后继，去重代表比较使用各评分方法实际保留的坐标。

| 度量 | 动作组合评分 | 后继状态价值 |
| --- | ---: | ---: |
| 按实际坐标合计，获胜分数较高 | 367/1,033（35.5%） | 740/1,033（71.6%） |
| 按各自去重代表合计，获胜分数较高 | 33/113（29.2%） | 70/113（61.9%） |
| 实际坐标的逐局平均一致率（7 局） | 31.0% | 66.9% |
| 去重代表的逐局平均一致率（6 局） | 31.7% | 60.8% |
| 实际坐标第二名补回的发牌 | 4315 | 4302、4315、4318 |
| 去重后第二名补回的发牌 | 4315 | 4302 |

从 7 局可解发牌看，首个获胜坐标在状态价值排序下有 6 局前移，4315 保持第一。4327 唯一获胜坐标从第 33 移到第 21，代表名次从第 11 移到第 10。四个胜负混合的对称类中，两种评分保留的代表逐类相同，4337 的两个获胜坐标仍未被保留。

在 PyTorch 2.12.1 CPU 单线程下，独立核对了 527 个分数和两套共 1,054 条名次，用另一组动作特征重算时价值输出逐项一致。既有动作组合排名逐局复现，并重新统计了两种配对口径。完整复跑报告逐字节相同。见 `reports/initial_fallback_state_value_4301_4350/analysis.json` 和 `verification.json`，复跑沿用本地权重 0.1 checkpoint。

~~~powershell
python -B -m benchmarks.analyze_initial_fallback_state_value --verification reports/initial_fallback_value_successors_4301_4350/verification.json --output reports/initial_fallback_state_value_4301_4350_reproduction/analysis.json
~~~

### 后继状态价值选步的独立 50 局复核

对预先固定的 seed 4351–4400，用同一份原比较 v4 checkpoint 比较两种评分各自的前两个对称不等价后继。训练 seed 为 123，价值损失权重为 0.1，checkpoint SHA-256 与上一批诊断一致。新发牌与监督训练、比较训练、价值训练、验证发牌及 3751–4350 的 600 局归档均无交集。动作组合评分给初始牌面的合法动作排序。后继状态价值直接读取实际落子后牌面上的价值输出，分数并列时保持合法动作原顺序。两种方法均在排序后取每个对称类的第一个实际坐标。

直接搜索使用 5,000 节点和深度 200。五种选步方案共用同一份 3,750 节点首轮，未解时各取一个首步，在其后继上另搜 1,250 节点，余下深度 199。各次搜索使用默认优先级及对称去重。下表累计各方案自己的实际展开节点数。

| 方案 | 解出局数 | 展开节点 |
| --- | ---: | ---: |
| 直接搜索 | 39/50 | 67,496 |
| 启发式第二名 | 38/50 | 64,938 |
| 动作组合评分第一名 | 38/50 | 65,591 |
| 动作组合评分第二名 | 39/50 | 65,109 |
| 后继状态价值第一名 | 38/50 | 65,062 |
| 后继状态价值第二名 | 38/50 | 65,151 |

首轮解出 38 局，余下 12 局产生 60 次选步和 48 次实际分支搜索。两种评分在各自同名次上逐局都选择了不同的实际坐标。直接搜索补回 4352，动作组合评分第二名补回 4357，其余四种方案保留首轮的 38 局。上一批后继状态价值的排序改善在本批两个预定名次上均未带来额外胜局。

独立复算了 403 个合法后继的排名、60 次选步及 148 次搜索，核对完整走法、计数和逐局配对。训练、验证及已评估发牌的重叠输入均在创建输出目录前被拒绝。另在 PyTorch 2.12.1 CPU 单线程下复跑完整命令，报告和 78 份胜局轨迹逐字节一致。详见 `reports/initial_fallback_state_value_holdout_4351_4400/comparison.json` 和 `verification.json`。复跑需保留本地冻结 checkpoint 和训练归档，并使用新的输出目录。

~~~powershell
python -B -m benchmarks.compare_initial_fallback_state_value_holdout --verification reports/initial_fallback_state_value_4301_4350/verification.json --output-dir reports/initial_fallback_state_value_holdout_4351_4400_reproduction
~~~

### 后继状态价值独立批次的全首步诊断

复跑 seed 4351–4400 里首轮未解的 12 局。对 403 个合法首步的每个实际坐标分别搜索 1,250 节点，深度 199，沿用默认优先级与搜索内部的对称去重。逐条核对独立批次原有的 48 个分支和五种方案共 60 次选步。403 个首步分属 115 个对称类，14 个获胜坐标落在 3 局的 5 个类里。若每局预先知道该选哪个获胜首步，这批两阶段搜索最多可解 41/50 局。

| 发牌 seed | 获胜首步 | 动作组合评分的首个获胜坐标／代表名次 | 后继状态价值的首个获胜坐标／代表名次 |
| --- | ---: | ---: | ---: |
| 4353 | 4 | 16／6 | 15／6 |
| 4357 | 6 | 3／2 | 15／6 |
| 4387 | 4 | 12／6 | 13／5 |

动作组合评分第二名命中 4357，4353 和 4387 都被五种固定选步方案漏过。另有 9 局在固定分支预算内的全部首步均未解出，其中 4352 可由 5,000 节点直接搜索解出。两种评分在唯一含胜负混合坐标的对称类中，都选中 4357 的获胜坐标 15。两个排序都保留了所有有获胜坐标的对称类中的获胜代表。

按上一批相同的同局胜负配对口径，动作组合评分和后继状态价值在实际坐标上的一致率分别为 210/410（51.2%）和 125/410（30.5%），在各自对称代表上分别为 23/41（56.1%）和 11/41（26.8%）。本批哪种评分更常把获胜首步排在失败首步之前的结果，与 seed 4301–4350 的诊断相反。两批一致率各自只来自少数含获胜首步的发牌。

独立复算了 12 次首轮、403 次首步搜索、806 条模型排名和汇总。14 份胜局轨迹逐条复放并精确复搜，完整报告和全部胜局轨迹的第二次运行逐字节一致。见 `reports/initial_fallback_state_value_successors_4351_4400/successors.json` 和 `verification.json`。复跑沿用独立对照引用的本地冻结 checkpoint。

~~~powershell
python -B -m benchmarks.analyze_initial_fallback_state_value_holdout --verification reports/initial_fallback_state_value_holdout_4351_4400/verification.json --output-dir reports/initial_fallback_state_value_successors_4351_4400_reproduction
~~~

### 两批首步的最低获胜节点上限

在 seed 4301–4400 两批已观察的 27 局首轮失败中，扫描全首步诊断记录的 64 个获胜首步和 2 个直接搜索补回局。沿用合法首步的实际坐标、默认排序、对称去重和原深度，分支从 1 个保留节点开始，直接搜索从 3,750 个保留节点开始，各沿原队列逐个增加上限，直到首次解出。保留节点含起点及已生成且入树的节点。每条路径均用独立搜索核对临界值减一、临界值和临界值加一，并与来源报告的完整获胜路径和计数核对。

| 单个首步分支上限 | 获胜首步数 | 可补回的不同发牌 |
| ---: | ---: | ---: |
| 625 | 0 | 0 |
| 750 | 21 | 3 |
| 1,000 | 28 | 4 |
| 1,250 | 64 | 10 |

获胜首步需要 683 至 1,247 个保留节点。930 个合法首步各给 625 节点重新搜索，均未解出，因而把额外预算平分给两个首步在这 27 局能补回 0 局。4315 直接搜索首次解出需累计 4,837 个保留节点，4352 需累计 4,543 个，分别比首轮上限多 1,087 和 793 个节点。预先知道每局获胜首步时，追加 250 给原队列再给首步 1,000 的覆盖上限为 4 局，追加 500 再给首步 750 的覆盖上限为 3 局，两种分配的原队列均未达到补回所需的预算。把 1,250 全给原队列可补回 2 局，全给单个首步的覆盖上限为 10 局。这些覆盖上限来自已观察发牌和实际搜索策略。

逐档扫描覆盖 64,293 个未解出的上限。独立重跑 198 次临界搜索，另在 750 和 1,000 两档复查 64 个已知获胜首步。复放并复搜了 66 份来源轨迹及 66 份临界预算轨迹。完整报告与新轨迹的第二次运行逐字节一致。用下列命令可从已入库的两份全首步诊断复跑，无需加载模型。

~~~powershell
python -B -S -m benchmarks.measure_initial_opening_node_limits --verification reports/initial_fallback_value_successors_4301_4350/verification.json reports/initial_fallback_state_value_successors_4351_4400/verification.json --output-dir reports/initial_opening_node_limits_4301_4400_reproduction
~~~

结果及核验记录见 `reports/initial_opening_node_limits_4301_4400/limits.json` 和 `verification.json`。

### 固定预算的后继状态价值数据

使用训练专用 seed 3701–3750 的已核验归档。重新搜索 50 个发牌的首轮，再按实际坐标重跑 12 局首轮失败的全部 414 个合法首步。每行用落子后的完整牌面和精确牌面键作为输入。在默认排序、搜索内部对称去重、1,250 保留节点和深度 199 下解出记 `1.0`，预算内未解出记 `0.0`。37 条正例来自 4 局，另有 377 条负例。`opening_move` 记录从原发牌落子的来源，训练输入使用状态特征并将动作特征置零。

414 个实际后继在发牌内的精确牌面键和状态特征均各自唯一。3718 的第 2 个和第 8 个对称类含有不同的胜负标签。第 2 类坐标 5 解出而 6、7、8 未解出，第 8 类坐标 24、25、26 解出而 23 未解出。JSONL 保留各实际坐标及其标签。

将 4 个有正例的发牌按 seed 排序分到四折，将 8 个无正例发牌按 seed 排序轮转分配。每折有 9 个训练发牌和 3 个验证发牌，验证集均包含正例。每个实际后继恰好在一个验证折出现。

| 折 | 验证发牌 seed | 训练行数 | 验证行数 | 验证正例 |
| ---: | --- | ---: | ---: | ---: |
| 1 | 3701、3710、3714 | 310 | 104 | 17 |
| 2 | 3705、3718、3721 | 312 | 102 | 8 |
| 3 | 3706、3722、3724 | 311 | 103 | 4 |
| 4 | 3708、3740、3742 | 309 | 105 | 8 |

验证了训练加载器四折划分、缓存的输入特征和价值损失梯度。另用原动作监督及其原验证划分，从 `train_policy.py` 入口跑一轮兼容性检查，读取并使用了全部 414 个新价值样本。四个新折的训练与评分留给下一项实验。seed 4401–4450 已预留，与样本发牌、来源归档的既有拆分和 seed 3751–4400 的 650 局评估记录无交集。

重新构建的 JSONL 及清单逐字节一致。构建需本地训练首步证据及其轨迹，无需加载模型。输出和核验记录见 `reports/initial_opening_value_dataset_3701_3750/`。

~~~powershell
python -B -S -m benchmarks.build_initial_opening_value_dataset --verification reports/initial_fallback_training_3701_3750/verification.json --output-dir reports/initial_opening_value_dataset_3701_3750_reproduction
~~~

### 固定预算价值监督的四折训练对照

沿用数据清单的四个发牌折。每折从同一份原比较、价值权重 0.1 的冻结 v4 checkpoint 出发。训练前固定随机 seed 123、CPU 单线程、Adam、20 轮、批大小 32、学习率 0.001 和未加权价值均方误差。两组使用相同的样本顺序和固定轮数，动作与进度输出层均冻结。只更新价值头的一组保留原共享状态编码器，另一组同时更新价值头和共享状态编码器。每个发牌只在所属验证折评分一次，合计 12 局、414 个合法首步。

| 方案 | 后继价值 RMSE | 后继价值同局坐标胜负配对 | 后继价值对称代表胜负配对 | 动作原始分数变化 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 v4 | 0.5014 | 306/869（35.2%） | 29/77（37.7%） | 0/414 |
| 只更新价值头 | 0.3120 | 549/869（64.6%） | 49/69（71.0%） | 0/414 |
| 更新价值头与共享编码器 | 0.3297 | 360/869（41.4%） | 34/77（44.2%） | 414/414 |

胜负配对只来自含正例的 4 局。对称代表使用各自排序后保留的实际坐标，所以代表配对数量可随排序变化。按后继价值选对称代表时，仅更新价值头的第一名和第二名分别命中 3710 和 3740，同时更新编码器的第二名命中 3718，冻结模型的两个名次均未命中。

同时更新编码器后，动作原始分数平均绝对变化为 1.077。加固定启发式调整后，第一代表逐局相同，第二代表仅在 3708 变化，该局全部首步在分支预算内未解出。四个含正例的发牌中，动作组合评分的首个获胜代表名次均保持为 2、3、7、7，三个版本的动作组合评分第二名都命中 3710。

8 份 checkpoint 通过独立复训和张量逐项核对。另重算 1,242 个后继价值、1,242 个动作原始分数和 2,484 条排名。各折的训练与验证发牌、冻结模型原训练拆分及预留 seed 4401–4450 已核对，训练使用各自的发牌集合。完整复跑的报告和 8 份 checkpoint 逐字节一致。结果及核验见 `reports/initial_opening_value_folds_3701_3750/`，复跑需保留原比较的本地冻结 checkpoint 和训练归档。

~~~powershell
python -B -m benchmarks.train_initial_opening_value_folds --verification reports/initial_opening_value_dataset_3701_3750/verification.json --training-verification reports/initial_fallback_ablation_123/verification.json --output-dir reports/initial_opening_value_folds_3701_3750_reproduction
~~~

### 固定预算价值训练后的独立 50 局对照

沿用四折的固定参数，用全部 414 个训练后继分别重训价值头和价值头加共享编码器，起点为同一份原冻结 v4。两份权重和十个对照方案在首次搜索前写入冻结清单。预留 seed 4401–4450 与训练、验证、校准来源及 3751–4400 的 650 个既有评估发牌隔离。两份 checkpoint 独立复训后张量逐项相同，冻结清单和 checkpoint 完整复跑逐字节一致。

直接搜索使用 5,000 节点和深度 200。其余方案共用 3,750 节点首轮，未解时选定一个首步，另搜 1,250 节点和深度 199。搜索使用默认优先级与对称去重。各个名次按实际坐标评分排序，然后留下每个对称类的第一个坐标，分数并列时保留合法动作原顺序。

| 方案 | 解出局数 | 首轮之外解出的 seed | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 36 | — | 73,637 |
| 启发式第二名 | 37 | 4443 | 70,191 |
| 原冻结，动作组合第二名 | 37 | 4443 | 69,422 |
| 更新共享编码器，动作组合第二名 | 37 | 4443 | 69,422 |
| 原冻结，后继价值第一名 | 37 | 4443 | 69,716 |
| 原冻结，后继价值第二名 | 36 | — | 69,763 |
| 只更新价值头，后继价值第一名 | 37 | 4443 | 69,682 |
| 只更新价值头，后继价值第二名 | 36 | — | 69,667 |
| 更新共享编码器，后继价值第一名 | 38 | 4438、4443 | 69,604 |
| 更新共享编码器，后继价值第二名 | 37 | 4421 | 69,121 |

首轮解出 36 局。更新共享编码器的后继价值第一名相对原冻结同名次多解 4438，第二名相对原冻结同名次多解 4421。两个名次各运行单一分支。只更新价值头的两个名次与原冻结各自的胜局集合相同。对 50 局的全部 1,727 个合法首步独立评分时，更新共享编码器改变了全部动作原始分数，平均绝对变化 1.310。14 局首轮未解发牌的动作组合评分第二名逐局相同，两个版本的搜索路径及计数也相同。

独立核对 126 次选步、191 次搜索和逐局配对，报告及 76 份胜局轨迹完整复跑逐字节一致。核验记录分别见 `reports/initial_opening_value_frozen_4401_4450/verification.json` 与 `reports/initial_opening_value_holdout_4401_4450/verification.json`。冻结需原比较的本地训练归档及 checkpoint。用两个新输出目录可重跑。

~~~powershell
python -B -m benchmarks.compare_initial_opening_value_holdout freeze --fold-verification reports/initial_opening_value_folds_3701_3750/verification.json --output-dir reports/initial_opening_value_frozen_4401_4450_reproduction
python -B -m benchmarks.compare_initial_opening_value_holdout compare --manifest reports/initial_opening_value_frozen_4401_4450_reproduction/manifest.json --output-dir reports/initial_opening_value_holdout_4401_4450_reproduction
~~~

如果要逐字节比对第二份报告，应使用原冻结清单路径运行 `compare`，因为报告记录了引用的相对文件路径。

### 固定预算价值选步的第二批复核

预先固定 seed 4451–4500，复用上一批的三份冻结权重与十个方案。运行前核对训练、验证、校准及截至 seed 4450 的 700 个既往评估发牌。直接搜索上限为 5,000 节点，分阶段搜索共用 3,750 节点首轮，未解时用相同排序规则选一个后继另搜 1,250 节点。第二批首轮解出 36 局，两批共解出 72 局。

| 方案 | seed 4451–4500 | 两批共 100 局 | 两批展开节点 |
| --- | ---: | ---: | ---: |
| 直接搜索 | 38 | 74 | 146,238 |
| 启发式第二名 | 36 | 73 | 140,923 |
| 原冻结，动作组合第二名 | 36 | 73 | 139,907 |
| 更新共享编码器，动作组合第二名 | 36 | 73 | 139,389 |
| 原冻结，后继价值第一名 | 36 | 73 | 140,326 |
| 原冻结，后继价值第二名 | 36 | 72 | 139,924 |
| 只更新价值头，后继价值第一名 | 36 | 73 | 140,230 |
| 只更新价值头，后继价值第二名 | 36 | 72 | 140,337 |
| 更新共享编码器，后继价值第一名 | 36 | 74 | 139,980 |
| 更新共享编码器，后继价值第二名 | 37 | 74 | 138,818 |

在第二批，直接搜索补回 4487、4492，更新共享编码器后的后继价值第二名补回 4494。第一名在首轮之外未再解出胜局。合并两批后，更新共享编码器的第一名和第二名相对原冻结同名次分别多解 4438，以及 4421、4494。以共享首轮的 72 局为起点，直接搜索补回 4487 和 4492，共享编码器的后继价值第一名补回 4438 和 4443，第二名补回 4421 和 4494。这三个方案各自补回的发牌互不重复。

共享编码器更新后，第二批的 1,740 个原始动作分数全部变化。动作组合评分第二名在 4455 和 4492 改选首步，两种选择均在分支预算内未解。两份模型按该名次有相同的 73 个胜局，更新后的模型少展开 518 个节点。第二批的 126 次选步及 197 次搜索已独立复核，两批逐局配对重新统计。报告和 75 份胜局轨迹的完整复跑逐字节一致。共用搜索入口提取后，第一批报告及其 76 份轨迹也逐字节复现。

复跑沿用本地冻结模型。结果及 100 局配对明细见 `reports/initial_opening_value_holdout_4451_4500/comparison.json` 和 `verification.json`。

~~~powershell
python -B -m benchmarks.replicate_initial_opening_value_holdout --verification reports/initial_opening_value_holdout_4401_4450/verification.json --output-dir reports/initial_opening_value_holdout_4451_4500_reproduction
~~~

### 冻结价值模型两批发牌的全首步回查

取 seed 4401–4500 中首轮未解的 28 局。对 970 个合法首步逐一按实际坐标搜索，每个分支上限为 1,250 节点、深度 199，沿用默认排序及搜索内部的对称去重。与原两批报告中的 188 个分支和 252 次选步核对。970 个首步分属 298 个对称类，32 个获胜坐标分布在 7 局的 11 个类中。若预先知道每局该选哪个获胜首步，单分支方案在这 100 局上的胜局上限为 79 局。

| Seed | 获胜首步数 | 原冻结的首个获胜代表 | 只更新价值头 | 更新共享编码器 |
| --- | ---: | ---: | ---: | ---: |
| 4421 | 3 | 无 | 11 | 2 |
| 4438 | 3 | 无 | 无 | 1 |
| 4443 | 5 | 1 | 1 | 1 |
| 4454 | 4 | 5 | 4 | 4 |
| 4477 | 8 | 4 | 3 | 9 |
| 4486 | 5 | 7 | 7 | 9 |
| 4494 | 4 | 7 | 6 | 2 |

表中名次来自三份模型的后继状态价值排序。「无」表示该排序留下的实际坐标代表均未解出。固定方案都漏过 4454、4477 和 4486，这三局在两批的直接搜索中也未解出。直接搜索补回的 4487、4492 的所有首步在分支预算内均未解出。

4421、4438 和 4477 各有一个包含胜负两种坐标的对称类。4421 的原冻结排序保留失败坐标 24，更新共享编码器后保留获胜坐标 25 并排在第二。4438 的原冻结和只更新价值头模型都保留失败坐标 18，共享编码器模型保留获胜坐标 21 并排在第一。4477 的只更新价值头模型为混合类保留获胜坐标，另外两份模型为该类保留失败坐标。同局按实际坐标配对时，原冻结、只更新价值头、更新共享编码器把获胜首步排在失败首步前的次数分别为 541/969、484/969、533/969。按各自保留的代表配对，分别为 36/78、37/96、56/98。

独立复算全部 970 次分支搜索、28 次首轮和 28 次直接搜索，核对 2,910 条模型排名和全部选步。完整报告和 32 份胜局轨迹复跑逐字节一致。结果见 `reports/initial_opening_value_successors_4401_4500/successors.json` 和同目录的 `verification.json`。复跑沿用本地冻结模型及两批核验归档。

~~~powershell
python -B -m benchmarks.analyze_initial_opening_value_holdouts --verification reports/initial_opening_value_holdout_4451_4500/verification.json --output-dir reports/initial_opening_value_successors_4401_4500_reproduction
~~~

### 冻结价值选步的最低获胜预算与分配回查

对 seed 4401–4500 中已验收的 32 个获胜首步和两条直接搜索补回路径扫描最低保留节点上限。继续使用实际首步坐标、默认优先级及原深度。分支从 1 个保留节点起扫，直接路径从 3,750 节点起扫。逐档扫描 34,141 个未解出的上限。每条路径独立核对临界值减一、临界值、临界值加一，并核对来源轨迹与最低预算轨迹。

| 单个首步分支上限 | 获胜首步数 | 可补回的发牌 |
| ---: | ---: | --- |
| 625 | 0 | 无 |
| 750 | 0 | 无 |
| 1,000 | 10 | 4443、4477、4486 |
| 1,250 | 32 | 4421、4438、4443、4454、4477、4486、4494 |

获胜首步的预算为 962–1,211 节点。8 个对称类的实际坐标有不同预算门槛。4421 的获胜坐标 25 需要 1,013 节点，26 和 27 各需要 1,211 节点，24 在 1,250 节点内未解出。4443 的同类坐标 29、30 分别需要 1,055、962 节点。沿原队列继续，4487 首次解出需累计 3,826 节点，4492 需 3,764，分别比首轮上限多 76 和 14。

在更新共享编码器后的后继价值第一、第二名之间，测试了 250/1,000、500/750、625/625、750/500、1,000/250 五种分配，均未补回胜局。先续搜 250、500 或 625 节点，再把其余额度给固定第一或第二名，各自只补回原队列的两局。若能事先选中最快的获胜坐标，250＋1,000 分配的上限为 5 个补回局，其中 3 个来自首步。固定名次需要更高的分支预算。

用已观察到的临界值回查，若要保留两个直接搜索补回局以及固定第一名的全部补回局，可分给原队列的追加预算为 76–82 节点。固定第二名对应 76–183 节点。额外实跑 100＋1,150 时，使用第一名补回 4487、4492、4443，使用第二名补回 4487、4492、4421、4494，合计分别解出 75 和 76 局。该分配依据本批结果选定，独立复核留给下一批发牌。

独立复搜 970 个首步在 625 和 750 节点两档的结果，核对 102 次临界搜索、308 条固定分配逐局结果和 56 条 100＋1,150 回查结果。完整报告及 34 份最低预算轨迹逐字节复跑一致。结果见 `reports/initial_opening_value_limits_4401_4500/limits.json` 和 `verification.json`。复跑只需已入库的搜索归档。

~~~powershell
python -B -S -m benchmarks.measure_frozen_opening_value_limits --verification reports/initial_opening_value_successors_4401_4500/verification.json --output-dir reports/initial_opening_value_limits_4401_4500_reproduction
~~~

### 短续搜加单首步的独立 50 局对照

在 seed 4501–4550 首次搜索前固定五个方案，核对与训练、验证、校准及截至 seed 4500 的 750 局历史评估发牌隔离。分阶段方案共用 3,750 节点首轮。原分配在首轮未解时直接给一个首步 1,250 节点；新分配沿原队列提高上限至 3,850，仍未解时对相同坐标首步给 1,150 节点。首步由启发式或冻结共享编码器的后继价值排序，取第二个对称不等价后继。直接搜索上限为 5,000 节点。所有搜索使用默认优先级和对称去重，初始牌面深度为 200，首步后继深度为 199。

| 方案 | 解出局数 | 超出首轮的胜局 seed | 实际展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 35/50 | 4536 | 73,349 |
| 启发式第二名，单支 1,250 | 37/50 | 4514、4515、4549 | 69,416 |
| 启发式第二名，续搜 100＋单支 1,150 | 37/50 | 4514、4515、4549 | 69,791 |
| 后继价值第二名，单支 1,250 | 34/50 | 无 | 71,223 |
| 后继价值第二名，续搜 100＋单支 1,150 | 34/50 | 无 | 71,298 |

首轮解出 34 局。剩余 16 局的续搜累计增加 1,456 次展开，未补回胜局。两种选步在新旧分配中的胜局集合逐局相同。新分配下，启发式和后继价值两个方案分别多展开 375 和 75 个节点。两种评分在 16 局中逐局选择不同的实际首步；启发式补回 4514、4515、4549，4536 仍仅由直接搜索解出。

独立复核 180 次有界搜索、16 次实际队列续搜和 32 次排名选步，逐局核对路径及计数。报告和 75 份胜局轨迹完整复跑逐字节一致。结果见 `reports/opening_continuation_holdout_4501_4550/comparison.json` 和同目录的 `verification.json`。复跑沿用本地冻结模型及关联归档。

~~~powershell
python -B -m benchmarks.compare_opening_continuation_holdout --verification reports/initial_opening_value_limits_4401_4500/verification.json --output-dir reports/opening_continuation_holdout_4501_4550_reproduction
~~~

### 短续搜批次的两档预算全首步回查

对 seed 4501–4550 的 16 局首轮失败发牌逐一枚举 559 个实际坐标首步。每个首步独立运行 1,150 和 1,250 节点两档，深度均为 199，沿用默认优先级和搜索内部的对称去重。两档共 1,118 次分支搜索，包括上一轮的 64 个分支。按启发式、原冻结 v4 的动作组合评分及共享编码器的后继价值排序，保留每个对称类的首个实际坐标。

较短预算下有 6 局共 44 个获胜首步，较长预算下有 8 局共 57 个获胜首步。缩短预算使 13 个获胜坐标在短档未解，其中 4529 和 4542 失去全部获胜首步。启发式第二名在两档都命中 4514、4515、4549，其余两种评分的第二名在两档均未命中。原两个选步方案漏过长档有获胜首步的 4508、4529、4536、4538 和 4542。

| Seed | 获胜首步数，1,150／1,250 | 1,250 节点下启发式首个获胜代表 | 原冻结动作组合 | 共享编码器后继价值 |
| --- | ---: | ---: | ---: | ---: |
| 4508 | 8／10 | 9 | 6 | 4 |
| 4514 | 9／9 | 2 | 1 | 6 |
| 4515 | 11／11 | 2 | 1 | 1 |
| 4529 | 0／3 | 无 | 无 | 5 |
| 4536 | 4／4 | 8 | 7 | 6 |
| 4538 | 1／5 | 5 | 3 | 1 |
| 4542 | 0／4 | 6 | 4 | 10 |
| 4549 | 11／11 | 2 | 3 | 3 |

「无」表示该评分保留的实际坐标代表均未解。4529 的 1,250 节点胜路都在同一类，原冻结动作组合和启发式保留了失败坐标 28，后继价值保留了获胜坐标 31。4538 在 1,150 节点下只剩获胜坐标 9，它是动作组合和启发式保留的代表。后继价值为这个类保留的坐标 10 未解出。两档使用同一份评分和名次，胜负和代表覆盖按各自预算计算。

4536 的原队列从 3,750 节点开始逐档扫描，在 4,146 节点未解，首次解出需要累计 4,147 节点及 48 次追加展开。相对短续搜的 3,850 节点上限还差 297 个保留节点。该局四个获胜首步在两档均可解，三种评分的前两名都未命中。

独立复算两档全部分支、48 次初始牌面有界搜索、16 次队列续搜、4536 的 3 次临界复核以及 3,354 条排名。报告和 102 份胜局轨迹完整复跑逐字节一致。结果见 `reports/opening_continuation_successors_4501_4550/successors.json` 与同目录的 `verification.json`，复跑需本地冻结模型及关联归档。

~~~powershell
python -B -m benchmarks.analyze_opening_continuation_holdout --verification reports/opening_continuation_holdout_4501_4550/verification.json --output-dir reports/opening_continuation_successors_4501_4550_reproduction
~~~

### 融合对称类排名的独立 50 局对照

首次搜索前固定 seed 4551–4600、两份冻结模型和排序规则，并核对训练、验证、校准及截至 seed 4550 的 800 局既有评估发牌。先用原冻结动作组合评分和共享编码器的后继价值各自排序，按每类的首个实际坐标确定类名次。给同一对称类相加两个名次，名次和较小的优先，并列时按原冻结动作组合的类名次。固定取融合后的第二类，分别用两种排序留下的实际代表续搜。直接搜索给 5,000 节点，其余方案共用 3,750 节点首轮，失败时给选定首步 1,250 节点及深度 199。所有搜索启用默认优先级和内部对称去重。

| 方案 | 解出局数 | 首轮之外补回的 seed | 实际展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 36/50 | 4560、4571、4580、4597 | 79,270 |
| 启发式第二名 | 34/50 | 4554、4566 | 77,256 |
| 动作组合第二名 | 34/50 | 4554、4597 | 77,573 |
| 后继价值第二名 | 34/50 | 4564、4575 | 78,748 |
| 融合第二类，取动作组合代表 | 36/50 | 4554、4564、4566、4575 | 76,840 |
| 融合第二类，取后继价值代表 | 36/50 | 4554、4564、4566、4575 | 76,795 |

首轮解出 32 局，两种融合方案的四个补回局与直接搜索的四个补回局完全不同。相对原动作组合第二名，融合取动作代表多解 4564、4566、4575，少解 4597。相对原后继价值第二名，融合取价值代表多解 4554、4566。18 局需要分支搜索，8 局的融合第二类存在并列名次和，四个融合补回局均在其中。两种代表选法在 8 局选了同类的不同坐标，胜负逐局相同，其中 4566 和 4575 的两种代表都解出。

独立核对 90 次选步、161 次搜索、完整类排序及代表坐标。报告与 75 份胜局轨迹完整复跑逐字节一致。结果见 `reports/opening_rank_fusion_holdout_4551_4600/comparison.json` 和同目录的 `verification.json`，复跑沿用本地冻结模型和关联归档。

~~~powershell
python -B -m benchmarks.compare_opening_rank_fusion_holdout --verification reports/opening_continuation_successors_4501_4550/verification.json --output-dir reports/opening_rank_fusion_holdout_4551_4600_reproduction
~~~

### 融合对称类排名的第二批复核

预先固定 seed 4601–4650，复用第一批的两份冻结权重、类名次求和及并列规则、六个方案和搜索预算。运行前核对训练、验证、校准及截至 seed 4600 的 850 个历史评估发牌。第二批首轮解出 30 局，两批共 62 局。

| 方案 | seed 4601–4650 | 两批共 100 局 | 两批展开节点 |
| --- | ---: | ---: | ---: |
| 直接搜索 | 33/50 | 69/100 | 170,484 |
| 启发式第二名 | 30/50 | 64/100 | 165,964 |
| 动作组合第二名 | 30/50 | 64/100 | 166,679 |
| 后继价值第二名 | 31/50 | 65/100 | 166,815 |
| 融合第二类，取动作组合代表 | 30/50 | 66/100 | 165,627 |
| 融合第二类，取后继价值代表 | 30/50 | 66/100 | 165,603 |

第二批直接搜索补回 4602、4609、4616，后继价值第二名补回 4638，两种融合方案均未补回发牌。两批合计，两种融合方案解出同一组 66 局，相对后继价值第二名多解 4554、4566，少解 4638。直接搜索和融合的首轮外胜局集合互不相交，分别有 7 局和 4 局。

两批共 38 局需要分支搜索，融合第二类与其他类的名次和并列出现在 14 局，融合补回的四局都来自第一批的这类发牌。两种代表在第二批的 13 局及两批合计的 21 局选择了同一类的不同坐标，逐局胜负均相同。第二批报告含原始类排名、各方案配对及合计 100 局的并列与代表统计。

独立复算第二批 100 次选步和 173 次搜索，重新统计两批配对。报告与 64 份胜局轨迹完整复跑逐字节一致。共用搜索入口提取后，第一批报告及其 75 份轨迹也逐字节一致。结果见 `reports/opening_rank_fusion_holdout_4601_4650/comparison.json` 与同目录的 `verification.json`，复跑沿用本地冻结模型及关联归档。

~~~powershell
python -B -m benchmarks.replicate_opening_rank_fusion_holdout --verification reports/opening_rank_fusion_holdout_4551_4600/verification.json --output-dir reports/opening_rank_fusion_holdout_4601_4650_reproduction
~~~

### 融合第二类并列的坐标回查

在已经观察的 seed 4551–4650 中，取融合第二类的名次和值与其他类并列的 14 局。逐一搜索与第二类同分的 34 个对称类、133 个实际坐标。另搜索 4638 的融合第二类和原后继价值第二类的全部 8 个坐标。每个坐标独立使用 1,250 节点和深度 199，沿用默认优先级与搜索内的对称去重。复算了两份冻结模型的类排名。29 个已归档的同坐标分支全部匹配。

| 并列类的选法 | 14 局中命中 | 命中的 seed |
| --- | ---: | --- |
| 并列时优先使用动作类名次 | 4 | 4554、4564、4566、4575 |
| 并列时优先使用后继价值类名次 | 3 | 4571、4575、4622 |
| 每局事先选到一个已知获胜的并列类 | 6 | 4554、4564、4566、4571、4575、4622 |

两种并列规则在 12 局选了不同的类，共同命中的是 4575。在已搜索的 36 个类中，同一类内的实际坐标在这档预算下胜负一致，所以两种代表选法得到相同的上表结果。原规则在 4571 选的融合第二类全部失败，而并列第一类的四个坐标都解出。4622 的原融合第二类全部失败，表中的替代规则将有四个获胜坐标的并列第三类排到第二。

4638 的融合第二类为第 9 类，两个评分的类名次为 3 与 5，名次和为 8，四个坐标均未解。原后继价值第二名选第 11 类，其动作类名次为 9，名次和为 11，在原融合排序排第三。该类 32–35 四个坐标均解出。更换融合第二类的代表或并列规则都保留第 9 类，漏解来自类的名次。

独立复算了 15 次首轮、141 次分支搜索和两种并列规则的覆盖。完整报告与 28 份胜局轨迹复跑逐字节一致。结果见 `reports/opening_rank_fusion_ties_4551_4650/diagnosis.json` 和同目录 `verification.json`。复跑沿用原冻结模型及两批归档。

~~~powershell
python -B -m benchmarks.analyze_opening_rank_fusion_ties --verification reports/opening_rank_fusion_holdout_4601_4650/verification.json --output-dir reports/opening_rank_fusion_ties_4551_4650_reproduction
~~~

### 三种融合并列规则的独立 50 局对照

首次搜索前固定 seed 4651–4700、原冻结动作模型和共享编码器后继价值模型，核对训练、验证、校准及截至 seed 4650 的 900 局既往评估发牌。三种融合方案均对两个类名次等权求和并取第二类，代表一律取该类的动作组合代表。并列时分别优先动作类名次、后继价值类名次，或两个类名次中较差者的较小值。第三种规则仍有并列时按动作类名次处理。直接搜索使用 5,000 节点，其余方案共用 3,750 节点首轮、失败后使用 1,250 节点单支。搜索均用默认优先级及对称去重。

| 方案 | 解出局数 | 首轮之外补回的 seed | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 40/50 | 4693 | 64,036 |
| 启发式第二名 | 40/50 | 4687 | 62,022 |
| 动作组合第二名 | 40/50 | 4687 | 61,902 |
| 后继价值第二名 | 40/50 | 4687 | 62,034 |
| 融合第二类，动作名次优先 | 39/50 | 无 | 62,298 |
| 融合第二类，后继价值名次优先 | 39/50 | 无 | 62,330 |
| 融合第二类，较差名次较小优先 | 39/50 | 无 | 62,298 |

在 11 局首轮未解发牌中，有 6 局的融合第二类名次和并列。后继价值名次优先在全部 6 局改选类，较差名次规则与动作名次优先在 11 局的选类逐局相同。三种并列规则的胜局集合完全相同。4687 的三个单独排序各自选中不同类的获胜坐标 28、29、4。三种融合都选了另一类的坐标 9，未解出。4693 在六个两阶段方案的已选首步中均未解。

独立复算 118 个类名次、66 次选步和 142 次搜索，逐局重新统计配对。报告与 82 份胜局轨迹复跑逐字节一致。完整结果见 `reports/opening_fusion_tie_rules_holdout_4651_4700/`，复跑沿用本地冻结模型及关联归档。

~~~powershell
python -B -m benchmarks.compare_opening_fusion_tie_rules_holdout --verification reports/opening_rank_fusion_ties_4551_4650/verification.json --output-dir reports/opening_fusion_tie_rules_holdout_4651_4700_reproduction
~~~

### 融合并列对照的全首步回查

对 seed 4651–4700 的 11 局首轮失败发牌逐个搜索 382 个合法首步。每个实际坐标都使用 1,250 节点、深度 199、默认优先级和对称去重。沿用已验收的冻结排名，把各并列规则的第一、第二类与坐标级结果逐一对齐，复核上一轮的 42 个已搜分支。

| Seed | 可解首步 | 可解对称类 | 融合排序与直接搜索 |
| --- | ---: | ---: | --- |
| 4667 | 8/34 | 3 | 三种规则的首个可解类排第 3、4、3。原六个两阶段方案均漏过。 |
| 4687 | 22/36 | 7 | 三种规则的第一类均为类 1，四个坐标均解出。第二类均为类 3，四个坐标均未解。 |
| 4693 | 0/35 | 0 | 原队列累计 4,593 节点仍未解，4,594 首次解出，比首轮上限多 844 节点。 |

其余 8 局也没有在预算内可解的首步。4667 的类 1 是唯一胜负混合类，坐标 2、3、4 解出，坐标 1 未解。三种并列规则的第二类在全部 11 局均无可解坐标。按穷举结果计算，这批单分支预算能补回至多 2 局，总覆盖上限为 41/50。

独立重搜全部 382 个坐标，复核三种规则的 66 条前两类记录，并检查 4693 的每个中间队列上限及临界点相邻预算。报告和 31 份胜局轨迹复跑逐字节一致，轨迹包含 30 个胜步和 1 条原队列临界胜路。见 `reports/opening_fusion_tie_successors_4651_4700/verification.json`。

~~~powershell
python -B -m benchmarks.analyze_opening_fusion_tie_rules_holdout --verification reports/opening_fusion_tie_rules_holdout_4651_4700/verification.json --output-dir reports/opening_fusion_tie_successors_4651_4700_reproduction
~~~

### 融合第一与第二类的独立 50 局对照

在首次搜索前固定 seed 4701–4750、原冻结动作模型和共享编码器后继价值模型。核对此前的 950 局评估及训练、验证、校准发牌隔离。对两种类名次等权求和，动作类名次打破并列，两种融合方案均用入选类的动作组合代表。直接搜索为 5,000 节点，两阶段方案共用 3,750 节点首轮及 1,250 节点单分支预算，沿用默认优先级、对称去重和深度 200、199。

| 方案 | 解出局数 | 首轮之外补回的 seed | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 36/50 | 4742 | 77,323 |
| 启发式第二名 | 35/50 | 无 | 74,333 |
| 动作组合第二名 | 37/50 | 4701、4742 | 73,469 |
| 后继价值第一名 | 36/50 | 4701 | 73,742 |
| 后继价值第二名 | 36/50 | 4742 | 74,868 |
| 融合第一类 | 37/50 | 4701、4745 | 73,217 |
| 融合第二类 | 37/50 | 4701、4742 | 73,888 |

35 局首轮解出。其余 15 局中，两个融合名次逐局选了不同的类。两者合计覆盖 38 局，其中 36 局共同解出。4701 分别通过坐标 13、5 解出，4742 只有第二类的坐标 9 解出，4745 只有第一类的坐标 19 解出。4745 也是全部七种方案中融合第一类独有的胜局。两种方案的胜局总数相同，第一类少展开 671 个节点。

独立复算实际首步的动作、后继价值输出及类排序，并核对 90 次选择和 170 次搜索。报告和 77 份胜局轨迹复跑逐字节一致。依次用已有评估、价值训练、冻结验证和校准诊断发牌替换新发牌，均在创建输出目录前被拒绝。见 `reports/opening_fusion_class_ranks_holdout_4701_4750/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_fusion_class_ranks_holdout --verification reports/opening_fusion_tie_successors_4651_4700/verification.json --output-dir reports/opening_fusion_class_ranks_holdout_4701_4750_reproduction
~~~

### 融合前两类的全首步回查与双分支预算

对 seed 4701–4750 中首轮失败的 15 局，每个实际坐标按 1,250 节点、深度 199、默认优先级和对称去重搜索。520 个合法首步中有 32 个胜步，分属 3 局的 8 个对称类。预算内同类坐标的胜负一致，全部可补回的牌局都曾被至少一种已归档的单分支方案解出。

| Seed | 可解首步 | 第一融合类已选坐标的最低上限 | 第二融合类已选坐标的最低上限 | 原队列最低累计上限 |
| --- | ---: | ---: | ---: | ---: |
| 4701 | 16/33 | 993 | 1,163 | 5,000 节点内未解 |
| 4742 | 12/34 | 1,250 节点内未解 | 1,010 | 4,221 |
| 4745 | 4/36 | 1,037 | 1,250 节点内未解 | 5,000 节点内未解 |

4742 的融合第一类、4745 的融合第二类均无预算内可解坐标。两局各自可解的融合分支要求总配额至少为 2,047 节点，因此给这两个分支固定分配 1,250 节点无法同时覆盖它们。4742 的原队列在首轮之外至少需要 471 节点。

在 15 局上分别实搜两个入选坐标的全部五档。按先运行第一类、第一类失败才运行第二类的顺序计算实际展开量。

| 第一类节点 | 第二类节点 | 补回发牌 | 解出局数 | 展开节点 |
| ---: | ---: | --- | ---: | ---: |
| 250 | 1,000 | 无 | 35/50 | 73,117 |
| 500 | 750 | 无 | 35/50 | 72,824 |
| 625 | 625 | 无 | 35/50 | 72,721 |
| 750 | 500 | 无 | 35/50 | 72,668 |
| 1,000 | 250 | 4701 | 36/50 | 72,523 |

独立重搜 520 个全预算首步和 150 个拆分预算分支，核对 70 个既有分支、4 条首步临界路径及 1 条原队列临界路径。报告与 38 份胜局轨迹复跑逐字节一致。见 `reports/opening_fusion_class_rank_successors_4701_4750/verification.json`。

~~~powershell
python -B -m benchmarks.analyze_opening_fusion_class_ranks --verification reports/opening_fusion_class_ranks_holdout_4701_4750/verification.json --output-dir reports/opening_fusion_class_rank_successors_4701_4750_reproduction
~~~

### 融合前两类的单分支选类回查

恢复 seed 4551–4750 四批归档的固定首轮、直接搜索和开局类排序。首轮未解的 64 局各有两个候选，都使用类内动作组合代表及完整 1,250 节点。128 个候选首步中，110 个已有相同设置的分支结果，另外 18 个需要补跑，其中 4649 的融合第一类坐标 29 解出。

五种规则各选一个类。固定方案始终取第一或第二类。其余三种分别在两个候选中选择动作名次较小、后继价值名次较小、或两种名次中较差者较小的类，仍并列时选融合第一类。候选只按前两批 100 局的胜局数、再按实际展开量由少到多选定，后两批仅回顾核对。

| 方案 | 前两批胜局 | 前两批展开节点 | 后两批胜局 | 后两批展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 直接搜索 | 69/100 | 170,484 | 76/100 | 141,359 |
| 固定融合第一类 | 64/100 | 166,423 | 77/100 | 135,051 |
| 固定融合第二类 | 66/100 | 165,627 | 76/100 | 136,186 |
| 动作名次优先 | 65/100 | 165,753 | 76/100 | 136,060 |
| 后继价值名次优先 | 65/100 | 165,913 | 77/100 | 134,885 |
| 较差名次较小优先 | 63/100 | 167,277 | 77/100 | 135,041 |

前两批确定固定第二类为候选。回顾后两批时，该候选与直接搜索局数相同，各自独有 4701 和 4693。相对固定第一类，候选独有 4742，固定第一类独有 4687 和 4745。后继价值名次优先与固定第一类的胜局发牌逐一相同，在 8 局改选首步，少展开 166 个节点。该回顾结果随报告保存，seed 4751–4800 留作独立验证。

独立重搜 128 个首步，核对 174 条来源分支记录和 320 次选步。11 份胜局轨迹均经回放核验，报告与本轮新生成的 1 份轨迹复跑逐字节一致。见 `reports/opening_fusion_route_calibration_4551_4750/verification.json`。

~~~powershell
python -B -m benchmarks.calibrate_opening_fusion_route --verification reports/opening_fusion_class_rank_successors_4701_4750/verification.json --output-dir reports/opening_fusion_route_calibration_4551_4750_reproduction
~~~

### 单分支选类的独立 50 局验证

在首次搜索前固定 seed 4751–4800，并核对此前 1,000 局评估、模型训练、验证与校准发牌的隔离。按前两批历史结果冻结固定第二类作为候选，固定第一类与直接搜索为主对照。另预先加入按后继价值名次在前两类中选类，以及三种独立排名的第二名。沿用两个冻结模型、等权名次和、动作类名次打破并列及动作组合代表。直接搜索用 5,000 节点，两阶段方案用 3,750＋1,250 节点。深度、搜索优先级和对称去重保持实验设置一致。

| 方案 | 解出局数 | 首轮之外补回的 seed | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 39/50 | 4772 | 72,090 |
| 固定融合第一类 | 38/50 | 无 | 70,312 |
| 固定融合第二类 | 38/50 | 无 | 70,500 |
| 融合前两类中后继价值名次优先 | 38/50 | 无 | 70,511 |
| 启发式第二名 | 38/50 | 无 | 70,401 |
| 动作组合第二名 | 38/50 | 无 | 70,059 |
| 后继价值第二名 | 38/50 | 无 | 69,774 |

两种固定融合方案在 12 局首轮失败发牌上均选不同的类。后继价值优先在六局选第一类，在另外六局选第二类，三种方案解出同一组首轮胜局。固定第二类比固定第一类多展开 188 个节点，后继价值优先比固定第二类多展开 11 个。4772 的全部已选首步均未解，其余合法坐标留待穷举。

独立重算模型输出、类名次和 72 次选步，核对 145 次搜索。报告及 77 份胜局轨迹复跑逐字节一致。用既有评估、训练、验证及校准发牌替换预留发牌，以及改换冻结候选，均在创建结果目录前被拒绝。见 `reports/opening_fusion_route_holdout_4751_4800/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_fusion_route_holdout --verification reports/opening_fusion_route_calibration_4551_4750/verification.json --output-dir reports/opening_fusion_route_holdout_4751_4800_reproduction
~~~

### 选类验证批次的全首步回查

在 seed 4751–4800 的 12 局首轮失败发牌上，逐一搜索全部 418 个合法坐标。每个首步用 1,250 节点、深度 199、默认优先级和对称去重。找到分属 2 局、6 个对称类的 14 个可解首步。其余 10 局没有在这个预算内可解的首步。按穷举结果计算，能为每局选出胜步时，固定单分支总覆盖上限为 40/50。

| 发牌 | 可解首步 | 回查结果 |
| --- | ---: | --- |
| 4772 | 11/35 | 融合第一类是类 3，坐标 9、10、11 未解，仅 12 解出。动作组合代表为 9，后继价值代表为 10。 |
| 4783 | 3/34 | 唯一可解类排在融合第 9 名，坐标 1、2、3 解出，坐标 4 未解。六种方案均选了其他类。 |

4772 中，固定融合第一类、后继价值优先选类、启发式第二名和动作组合第二名都选了坐标 9。固定融合第二类和独立后继价值第二名均选到了无胜步的类。沿原队列继续时，累计上限 4,248 节点仍未解，4,249 首次解出，比首轮上限多 499 节点。

独立重搜 418 个首步及 24 次初始搜索，复核 45 个已归档分支、130 条类名次和 72 次选步的分类。原队列临界上限与相邻预算均实测。报告和 15 份胜局轨迹复跑逐字节一致。见 `reports/opening_fusion_route_successors_4751_4800/verification.json`。

~~~powershell
python -B -m benchmarks.analyze_opening_fusion_route_holdout --verification reports/opening_fusion_route_holdout_4751_4800/verification.json --output-dir reports/opening_fusion_route_successors_4751_4800_reproduction
~~~

### 末段归堆与暂停队列的预算分流回查

利用 seed 4651–4800 三批归档，重放 38 局首轮失败牌的 3,750 节点暂停与原队列续搜，复用已经穷举核验的融合第一类动作代表结果。每局只给选中的一条路线完整追加 1,250 节点。末段规则在首轮最后 250 次展开首次达到正归堆峰值时选择原队列，其余局选择融合第一类。

三条附加信号都检查前 20 个待展开牌面。刚从队列取出且尚未展开的当前牌面进入第一个位置，展开到一半的当前牌面不计入。三条信号分别检查最高归堆超过旧峰值、距峰值至多一张且可立即归堆，以及最高归堆距峰值至多一张。每次只把一条附加信号与末段规则取并集。

| 方案 | 前 100 局解出 | 前 100 局展开节点 | 后 50 局解出 | 后 50 局展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 始终续搜 | 76 | 141,359 | 39 | 72,090 |
| 始终选融合第一类 | 77 | 135,051 | 38 | 70,312 |
| 末段规则 | 78 | 134,325 | 39 | 69,634 |
| 末段规则或待展开新峰值 | 78 | 134,325 | 39 | 69,634 |
| 末段规则或可立即归堆的近峰牌面 | 78 | 134,697 | 39 | 70,220 |
| 末段规则或待展开归堆距峰值至多一张 | 76 | 139,847 | 39 | 70,957 |

按前 100 局胜局数、展开量及并列时的预定规则顺序，保留末段规则配合融合第一类。它在前两批沿原队列补回 4742，用融合第一类保住 4687、4701、4745。4693 的归堆峰值早于暂停 2,217 次展开，四种规则均漏过。最后一批回顾中，末段规则选择续搜两次并补回 4772。增加队列新峰值信号时逐局选路一致，另外两条信号均未补回新增胜局。结果来自既有发牌，独立验证留至 seed 4801–4850。

逐局核对 38 次暂停和续搜、760 个待展开牌面及 228 次分流决策。用独立直接搜索记录首次达到归堆峰值的位置，用实际游戏规则复核待展开牌面的归堆动作。核验既有的六份胜局轨迹，报告复跑逐字节一致。见 `reports/opening_queue_route_calibration_4651_4800/verification.json`。

~~~powershell
python -B -m benchmarks.calibrate_opening_queue_routes --verification reports/opening_fusion_route_successors_4751_4800/verification.json --output-dir reports/opening_queue_route_calibration_4651_4800_reproduction
~~~

### 末段分流与融合首步的独立 50 局验证

首次搜索前固定 seed 4801–4850，核对前 1,050 局评估、模型训练、验证及校准发牌的隔离。候选在首轮最后 250 次展开首次达到正归堆峰值时给原队列完整追加 1,250 节点，其余以同一预算搜索融合第一类的动作组合代表。直接搜索用 5,000 节点，两阶段首轮用 3,750 节点，深度 200 与 199、默认优先级及对称去重沿用原设置。

| 方案 | 解出局数 | 首轮之后补回的发牌 | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 35/50 | 4848 | 86,227 |
| 固定启发式第二名 | 35/50 | 4809 | 82,072 |
| 固定融合第一类 | 35/50 | 4809 | 82,543 |
| 末段规则＋启发式第二名 | 35/50 | 4809 | 82,072 |
| 末段规则＋融合第一类 | 35/50 | 4809 | 82,543 |

首轮解出 34 局。其余 16 局均未触发续搜，候选与固定融合第一类逐局选择相同的坐标，实际展开量也相同。融合首步和启发式首步在 11 局不同，共同命中 4809。候选比直接搜索少展开 3,684 个节点，双方各有一局独有胜局。

候选通过现有末段分流入口单独执行。首轮解决或沿原队列继续时，融合选步器均未调用。独立核查 50 局的实际搜索调用、127 次基准搜索及 32 次首步选择，另用历史 seed 4772 验证续搜分支确实只恢复队列，不调用融合选步或新开分支。报告与 70 份胜局轨迹复跑逐字节一致。见 `reports/opening_queue_route_holdout_4801_4850/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_queue_routes_holdout --verification reports/opening_queue_route_calibration_4651_4800/verification.json --output-dir reports/opening_queue_route_holdout_4801_4850_reproduction
~~~

### 末段分流批次的全首步及队列回查

对 seed 4801–4850 中首轮未解的 16 局，按 1,250 节点及深度 199 逐一搜索 550 个合法首步。16 个可解首步分属 3 局、7 个对称类，其中 4 个类有同类坐标胜负差异。理想单分支选择最多能补回 3 局，整批覆盖上限为 37/50。

| 发牌 | 可解首步 | 回查结果 |
| --- | ---: | --- |
| 4809 | 11/34 | 固定融合第一类与启发式第二名均选坐标 27，最低需要 939 节点。 |
| 4822 | 3/37 | 两个固定方案均选到无可解坐标的类。 |
| 4840 | 2/34 | 两个固定方案均漏过唯一可解类，胜步为坐标 33、34。 |
| 4848 | 0/34 | 原队列累计 4,771 节点仍未解，4,772 首次解出，比首轮上限多 1,022 节点。 |

重放首轮暂停快照后，用原有三种信号分别扩展末段规则。给选中的单条路线完整 1,250 节点，开局分支统一使用融合第一类。4848 已展开归堆峰值为 38，靠前的待展开牌面有归堆 37 张且能立即归堆的牌面。4809 的归堆峰值为 10，前 20 个待展开牌面均归堆 9 张，都不能立即归堆。

| 分流规则 | 续搜局数 | 补回发牌 | 整批胜局 | 展开节点 |
| --- | ---: | --- | ---: | ---: |
| 末段规则 | 0 | 4809 | 35/50 | 82,543 |
| 末段规则或待展开新峰值 | 0 | 4809 | 35/50 | 82,543 |
| 末段规则或可立即归堆的近峰牌面 | 5 | 4809、4848 | 36/50 | 83,256 |
| 末段规则或待展开归堆距峰值至多一张 | 13 | 4848 | 35/50 | 85,731 |

近峰且可立即归堆的信号还在 4822 选择续搜，续搜与已选开局分支均未解出此局。穷举找到的 4822 胜步需要另选坐标。表中新增的胜局来自本批回查，独立验证留至 seed 4851–4900。

独立复核 550 个首步、27 个既有分支、16 次暂停和续搜、320 个待展开牌面与两条临界路径。报告和 18 份胜局轨迹复跑逐字节一致。见 `reports/opening_queue_route_successors_4801_4850/verification.json`。

~~~powershell
python -B -m benchmarks.analyze_opening_queue_routes_holdout --verification reports/opening_queue_route_holdout_4801_4850/verification.json --output-dir reports/opening_queue_route_successors_4801_4850_reproduction
~~~

### 近峰归堆信号的独立 50 局验证

首次搜索前固定 seed 4851–4900，核对前 1,100 局评估和训练、验证、校准发牌的隔离。候选在末段规则触发，或前 20 个待展开牌面中存在距已展开归堆峰值至多一张且可立即归堆的牌面时续搜。其余首轮失败发牌走融合第一类的动作组合代表。各方案按原设置使用 3,750 节点首轮和 1,250 节点单路线，直接搜索为 5,000 节点。

| 方案 | 解出局数 | 首轮之后补回的发牌 | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 38/50 | 4855、4880、4883、4886 | 80,915 |
| 固定融合第一类 | 34/50 | 无 | 80,558 |
| 末段规则＋融合第一类 | 36/50 | 4880、4886 | 79,638 |
| 末段或近峰归堆信号＋融合第一类 | 36/50 | 4880、4886 | 81,726 |

新增信号把 4851、4876、4898、4899 从开局分支改为原队列，四局在两条路线都未解出，合计多展开 2,088 个节点。两种分流共同漏过原队列可解的 4855 和 4883。两局均有待展开牌面归堆数距峰值至多一张，但前 20 个待展开牌面中没有同时满足立即归堆条件的牌面。

执行入口按选中的单路线调用搜索和模型。核对全部 50 局实际调用、100 次基准初始搜索、16 次分支搜索和 320 个待展开牌面。历史 4848 验证了新增信号会恢复原队列并跳过模型选步。旧 150 局校准报告和本批报告均逐字节复跑一致，本批同时核对 72 份胜局轨迹。见 `reports/opening_pending_home_holdout_4851_4900/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_pending_home_holdout --verification reports/opening_queue_route_successors_4801_4850/verification.json --output-dir reports/opening_pending_home_holdout_4851_4900_reproduction
~~~

### 近峰归堆批次的全首步与续搜临界

穷举 seed 4851–4900 中首轮失败的 16 局。按 1,250 节点、深度 199、默认搜索优先级和对称去重搜索 561 个实际首步。49 个可解首步分属 4871、4876、4898、4899 的 14 个类，其中 3 个类内有胜负差异。固定融合第一类在这 4 局均选到了无胜步的类。

| 发牌 | 原队列最低累计上限 | 首轮之外追加上限 | 预算内可解首步 |
| --- | ---: | ---: | ---: |
| 4855 | 4,413 | 663 | 0/34 |
| 4880 | 4,347 | 597 | 0/35 |
| 4883 | 4,659 | 909 | 0/35 |
| 4886 | 4,157 | 407 | 0/35 |

四局原队列胜局均无预算内可解首步。原末段规则漏过的 4855 和 4883 分别在首轮结束前 527 和 1,106 次展开首次达到归堆峰值。被近峰归堆信号改走续搜的 4851 没有预算内可解首步。4876、4898、4899 分别有 14、8、12 个可解首步，需要选择其他类。

沿用固定融合第一类时，末段规则及近峰归堆扩展均解出 36/50 局。把待展开归堆距峰值至多一张作为额外触发条件，回查中覆盖四个原队列胜局，共 38/50 局，展开 79,607 个节点。始终续搜解出相同的 38 局，展开 80,915 个节点。上批 4801–4850 已观察到这项宽松规则会漏掉由开局分支解出的 4809。

独立重搜 561 个首步并核对 16 个既有分支、16 次暂停、320 个待展开牌面和四条临界路径。报告及 53 份胜局轨迹复跑逐字节一致。见 `reports/opening_pending_home_successors_4851_4900/verification.json`。

~~~powershell
python -B -m benchmarks.analyze_opening_pending_home_holdout --verification reports/opening_pending_home_holdout_4851_4900/verification.json --output-dir reports/opening_pending_home_successors_4851_4900_reproduction
~~~

### 末段窗口的五批历史回查

复用 seed 4651–4900 的首轮、原队列续搜和融合第一类动作代表结果。首轮有正归堆峰值，且距首次达到峰值的展开次数小于窗口时，原队列获得完整 1,250 节点。其余首轮失败局把预算给融合第一类。窗口以展开次数计，首轮和追加预算以保留节点上限计。分别计算三种既有暂停队列信号、始终续搜和始终选融合第一类的对照。

| 方案 | 前 150 局解出 | 前 150 局展开节点 | 后 100 局解出 | 后 100 局展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 始终续搜 | 115 | 213,449 | 73 | 167,142 |
| 始终选融合第一类 | 115 | 205,363 | 69 | 163,101 |
| 250 | 117 | 203,959 | 71 | 162,181 |
| 500 | 117 | 203,959 | 71 | 162,880 |
| 750 | 117 | 204,156 | 72 | 162,261 |
| 1,250 | 117 | 204,540 | 73 | 162,717 |
| 2,000 | 117 | 206,650 | 73 | 163,414 |
| 2,500 | 118 | 206,940 | 73 | 164,949 |
| 2,750 | 117 | 208,575 | 74 | 165,444 |
| 3,000 | 116 | 210,781 | 74 | 165,790 |
| 末段规则或待展开新峰值 | 117 | 203,959 | 71 | 162,181 |
| 末段规则或可立即归堆的近峰牌面 | 117 | 204,917 | 72 | 164,982 |
| 末段规则或待展开归堆距峰值至多一张 | 115 | 210,804 | 73 | 165,338 |

按前 150 局的胜局数优先、展开量次之，最终并列取较短窗口，选定 2,500。它比现行 250 次窗口多解 4693，保留全部三个开局分支胜局。2,750 在前 150 局改走原队列而漏掉 4701，3,000 还漏掉 4687。后 100 局仅用于回顾，2,500 保住 4809，并比 250 多解 4855、4883，与始终续搜同为 73 局。始终续搜独有 4848，2,500 独有 4809，累计少展开 2,193 个节点。候选将按已选窗口在新发牌验证。

从归档独立复算 70 局的 560 次窗口决策和 280 次信号对照，核对每批胜局、展开量及分流差异。报告复跑逐字节一致。见 `reports/opening_tail_window_calibration_4651_4900/verification.json`。

~~~powershell
python -B -m benchmarks.calibrate_opening_tail_windows --verification reports/opening_pending_home_successors_4851_4900/verification.json --output-dir reports/opening_tail_window_calibration_4651_4900_reproduction
~~~

### 末段窗口的独立 50 局验证

首次搜索前固定 seed 4901–4950，检查此前 1,150 局评估以及训练、验证、校准发牌的隔离。主配对只改变归堆峰值距暂停的展开次数窗口。两种窗口都使用正峰值、首次达到峰值和严格小于窗口的条件。共用 3,750 节点首轮与 1,250 节点单路线预算，开局沿用同一冻结模型和融合第一类动作代表。

| 方案 | 解出局数 | 首轮之外补回的发牌 | 展开节点 |
| --- | ---: | --- | ---: |
| 直接搜索 | 36/50 | 4920、4928 | 80,195 |
| 固定融合第一类 | 35/50 | 4928 | 76,070 |
| 250 次窗口 | 36/50 | 4920、4928 | 75,212 |
| 2,500 次窗口 | 36/50 | 4920、4928 | 77,918 |

首轮解出 34 局。两个窗口均沿原队列解出 4920 和 4928。扩窗另把 4906、4913、4924、4934、4935、4942、4945 改走原队列，七局均未解，两种窗口胜局发牌完全相同。扩窗相对现行窗口多展开 2,706 个节点，相对直接搜索少展开 2,277 个节点。

两种窗口在每局各自独立执行，核对 100 次执行的搜索调用、116 次基准搜索和 16 次融合首步。用历史 4693 核对严格窗口边界，在 2,217 时走开局分支，在 2,218 时只恢复原队列。报告与 71 份胜局轨迹复跑逐字节一致。见 `reports/opening_tail_window_holdout_4901_4950/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_tail_window_holdout --verification reports/opening_tail_window_calibration_4651_4900/verification.json --output-dir reports/opening_tail_window_holdout_4901_4950_reproduction
~~~

### 末段窗口第二批复核与 100 局配对

预留 seed 4951–5000 原样复核两个窗口，运行前核对前 1,200 局评估以及训练、验证、校准发牌的隔离。沿用冻结模型、融合第一类动作代表、首轮 3,750 节点、单路线 1,250 节点及 5,000 节点直接搜索。

| 方案 | 第二批胜局 | 第二批展开节点 | 两批胜局 | 两批展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 直接搜索 | 41/50 | 59,675 | 77/100 | 139,870 |
| 固定融合第一类 | 40/50 | 57,742 | 75/100 | 133,812 |
| 250 次窗口 | 40/50 | 57,742 | 76/100 | 132,954 |
| 2,500 次窗口 | 41/50 | 58,859 | 77/100 | 136,777 |

第二批首轮完成 39 局。250 次窗口未触发续搜，以融合首步补回 4992。2,500 次窗口在六局选择续搜，补回 4965、4985，并漏掉 4992。两批合计时，扩窗让 13 局改走原队列，共同解出 75 局，候选独有 4965、4985，原窗口独有 4992。候选多展开 3,823 个节点，按胜局数优先的事前规则选定 2,500。它与直接搜索逐局胜负相同，少展开 3,093 个节点。

独立复核第二批 100 次单路线执行、111 次基准搜索和 11 个融合首步，逐局复算两批汇总。第二批报告及 81 份胜局轨迹逐字节复跑一致，第一批报告及 71 份轨迹也经回归复跑。见 `reports/opening_tail_window_holdout_4951_5000/verification.json`。

~~~powershell
python -B -m benchmarks.replicate_opening_tail_window_holdout --verification reports/opening_tail_window_holdout_4901_4950/verification.json --output-dir reports/opening_tail_window_holdout_4951_5000_reproduction
~~~

### 第二批末段窗口的全首步与临界预算回查

对 seed 4951–5000 首轮未解的 11 局逐一搜索 381 个合法首步。每个子牌面沿用 1,250 节点、深度 199、默认排序和对称去重。20 个获胜坐标分属 7 个对称类，覆盖 4952、4983、4992。4952 有 13 个获胜坐标，原融合首步所在类均未解。4983 的胜步为坐标 16、17，同类其他坐标未解。

扩大窗口改走原队列的六局中，4983 和 4992 有预算内的替代首步。4992 从第 5 列移到第 3 列的坐标 18 属于第 6 类，移到任一空当的坐标 19–22 属于第 7 类，五个坐标均可解。固定融合首步为坐标 19。4965 和 4985 的全部首步均未解，原队列续搜可以补回这两局。

| 发牌 | 核对路径 | 首次获胜的节点上限 | 占用追加额度 |
| --- | --- | ---: | ---: |
| 4965 | 原队列 | 累计 4,581 | 831 |
| 4985 | 原队列 | 累计 4,631 | 881 |
| 4992 | 固定融合首步 | 分支 981 | 981 |

统一给所有牌局分配同一组队列和首步额度，要同时覆盖这三条路径，至少需要 881＋981＝1,862 个追加节点。现行追加额度为 1,250。这个下界针对上述固定路径，下一轮用既有牌局检验是否可在同一总预算下依据首轮峰值张数和时间选择路径。

核对了 11 次暂停和独立直接搜索、22 个分流决策、11 个既有首步及三条临界路径。禁用第三方包复跑时，报告与 23 份胜局轨迹逐字节一致。见 `reports/opening_tail_window_successors_4951_5000/verification.json`。

~~~powershell
python -B -S -m benchmarks.analyze_opening_tail_window_holdout --verification reports/opening_tail_window_holdout_4951_5000/verification.json --output-dir reports/opening_tail_window_successors_4951_5000_reproduction
~~~

### 末段窗口叠加归堆峰值门槛的回查

沿用 3,750 节点首轮与 1,250 节点单路线追加预算。首轮未解时，若归堆峰值在最近 2,500 次展开内首次达到，并且峰值张数达到门槛，就续搜原队列。其余发牌沿用融合第一类动作代表。用 seed 4651–4800 的归档逐一对照 1–52 张门槛。先按胜局数排序，再按实际展开量和门槛从小到大排序，选出 14 张。14 和 15 张在校准时逐局使用相同的路径。14 张保留现行窗口的全部 118 个胜局，少展开 1,084 个节点。

固定 14 张门槛后，回顾 seed 4801–5000 的既有结果。

| 发牌 seed | 始终续搜 | 始终融合首步 | 现行 2,500 次窗口 | 窗口加 14 张门槛 |
| --- | ---: | ---: | ---: | ---: |
| 4801–4850 | 35 | 35 | 35 | 35 |
| 4851–4900 | 38 | 34 | 38 | 36 |
| 4901–4950 | 36 | 35 | 36 | 36 |
| 4951–5000 | 41 | 40 | 41 | 42 |
| 合计 | 150 | 144 | 150 | 149 |

相对现行窗口，14 张门槛少展开 1,441 个节点，保留原队列胜局 4965、4985，并用融合首步补回 4992，同时失去原队列胜局 4855、4883。三个有争议的发牌均已处于 2,500 次窗口之内，峰值依次为 4855 的 10 张、4883 的 13 张、4992 的 11 张。要保住 4855，门槛须至多 10 张；要让 4992 走融合首步，门槛须高于 11 张。一道峰值门槛无法同时满足两项。保留现行分流，seed 5001–5050 继续预留。

独立复算 97 次首轮暂停、52 档门槛在校准段的 1,976 个暂停分流决定，以及固定门槛和现行窗口在 350 局的逐局选择。禁用第三方包重跑报告逐字节一致。见 `reports/opening_tail_peak_floor_4651_5000/verification.json`。

~~~powershell
python -B -S -m benchmarks.calibrate_opening_tail_peak_floor --verification reports/opening_tail_window_holdout_4951_5000/verification.json --output-dir reports/opening_tail_peak_floor_4651_5000_reproduction
~~~

### 融合分流的两档短探测回查

沿用 seed 4651–5000 的 350 局归档。在 97 局首轮未解的发牌上，沿同一原队列依次提高到 3,875、4,000 和 5,000 节点。记录追加 125 与 250 个节点时的实际展开、归堆峰值和待展开队列。若探测已解出便返回；若转去原融合首步，两档分别给子牌面 1,125 和 1,000 节点，含探测的总上限仍为 5,000。两档有 1 局及 2 局在探测中解出，分别有 9 局及 13 局刷新归堆峰值。

前 150 局在每档都比较五种决定。探测后始终切换、峰值增长才续搜、待展开峰值超过首轮峰值才续搜、待展开近峰且可归堆才续搜，以及满足原窗口或峰值增长便续搜。按胜局优先、实际展开较少优先，选出 **125 节点＋原窗口或峰值增长**。它在前 150 局仍解出同一组 118 局，多展开 122 个节点。固定后回顾 200 局仍解出同一组 150 局，多展开 197 个节点。现行分流继续作为正式入口。

| 发牌 | 追加 125 节点后的峰值增量 | 追加 250 节点后的峰值增量 | 原队列至 5,000 | 融合首步用 1,000 |
| --- | ---: | ---: | --- | --- |
| 4855 | 6 | 12 | 解出 | 未解 |
| 4883 | 0 | 4 | 解出 | 未解 |
| 4992 | 0 | 0 | 未解 | 解出 |

用本轮测量结果另行回看一项组合规则。原窗口内达到 14 张就直接续搜，其余先探测 250 节点，刷新峰值后继续原队列，否则转用剩下的 1,000 节点搜索融合首步。它在前 150 局因首步预算缩减失去 4745，在后 200 局保住现有胜局并补回 4992。两段合计与现行窗口同为 268 胜，少展开 3,622 个节点。这是看到旧发牌结果后提出的候选，下一批用预留发牌独立验证。

独立核对了 194 次原队列探测、191 次缩减预算的首步搜索及 191 份探测后暂停快照。报告和 9 份胜局轨迹复跑逐字节一致。见 `reports/opening_fusion_probes_4651_5000/verification.json`。

~~~powershell
python -B -S -m benchmarks.compare_opening_fusion_probes --verification reports/opening_tail_peak_floor_4651_5000/verification.json --output-dir reports/opening_fusion_probes_4651_5000_reproduction
~~~

### 归堆门槛与短探测组合的独立 50 局验证

在预留 seed 5001–5050 启用事前固定的参数。首轮 3,750 节点后，若峰值至少 14 张且在最近 2,500 次展开内首次达到，直接续搜至 5,000。否则先沿原队列探测至 4,000，已解出则返回，峰值增长且仍可续搜时继续至 5,000，其余用剩下的 1,000 节点搜索冻结融合第一类的动作代表。运行前核对 1,250 局既有评估及冻结模型的训练、验证和校准发牌。

| 方案 | 胜局 | 实际展开节点 |
| --- | ---: | ---: |
| 5,000 节点直接搜索 | 39/50 | 66,474 |
| 1,250 节点固定融合首步 | 39/50 | 65,469 |
| 现行 2,500 次窗口 | 39/50 | 66,609 |
| 14 张门槛与 250 节点探测 | 39/50 | 64,988 |

首轮解出 38 局。组合规则与现行窗口、直接搜索逐局胜负一致，分别少展开 1,621 和 1,486 个节点。组合规则两局直接续搜，10 局实际探测后改走融合首步。10 局均未刷新归堆峰值，本批测到的节省来自对失败局的预算分配，仍需后续批次确认。

5010 是全额融合首步的独有胜局，组合规则把相同首步的额度缩到 1,000 后未解。5035 则由三种保留原队列的方案解出，固定融合首步未解。下一轮回查这两条胜路的首次获胜上限，以及其余首轮未解发牌是否还有可换的首步。终端和桌面仍以现行窗口为正式规则。

逐局复核两条分流的选步调用与节点账目，独立重搜首轮、直接路径、12 个全额融合首步和 10 组探测及缩减预算分支。重复运行生成的报告和 117 份胜局轨迹逐字节一致。故意重用历史发牌及训练、验证、校准发牌时，四组输入均在创建输出前被拒。见 `reports/opening_fusion_probe_holdout_5001_5050/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_fusion_probe_holdout --verification reports/opening_fusion_probes_4651_5000/verification.json --output-dir reports/opening_fusion_probe_holdout_5001_5050_reproduction
~~~

### 组合规则独立批次的两档全首步回查

对 seed 5001–5050 中首轮未解的 12 局，逐个重搜 416 个合法首步。两档均用深度 199、默认排序与对称去重，同一对称类内仍分别搜索各个坐标。1,000 节点发现的胜步在 1,250 节点逐一复现了动作与搜索计数。

| 每个首步的节点上限 | 获胜坐标 | 获胜对称类 | 有胜步的发牌 |
| ---: | ---: | ---: | --- |
| 1,000 | 15 | 5 | 5010、5014、5035 |
| 1,250 | 32 | 11 | 5010、5014、5015、5035 |

组合规则相对现行窗口改走分支的五局中，只有 5010 有预算内的替代首步。该局固定融合首步是第 7 类坐标 16，最低需 **1,016 节点**。把第 6 列最后一张牌移入任一空当，对应第 10 类坐标 25–28，四步均在 1,000 节点内解出。5014 在两档都有替代胜步，但当前两种分流均选择了原队列且未解。5015 的可解首步只出现在全额档。

5035 的原队列从 3,750 节点起逐档扫描，到累计 **4,334 节点**首次解出，即需追加 584 个保留节点，实际追加展开 33 次。该局同样有 1,000 节点的首步胜路，固定融合首步在两档均未解。其第 12 类只有部分坐标可解，后续选步比较需同时看对称类与代表坐标。

完整核验 832 次首步搜索、22 个既有分支、10 次短探测和两条临界路径。禁用第三方包复跑后，报告和 49 份轨迹逐字节一致。见 `reports/opening_fusion_probe_successors_5001_5050/verification.json`。

~~~powershell
python -B -S -m benchmarks.analyze_opening_fusion_probe_holdout --verification reports/opening_fusion_probe_holdout_5001_5050/verification.json --output-dir reports/opening_fusion_probe_successors_5001_5050_reproduction
~~~

### 两档首步预算下的选类和代表坐标

沿用冻结动作与后继价值模型。重建 seed 4651–5050 中 109 局首轮未解牌面的类排名，对照融合前两类的动作代表、价值代表，以及单独按后继价值排序的第一类代表。所有坐标均用深度 199，分别核对 1,000 和 1,250 节点结果。同一发牌的重复坐标只搜索一次，已有同预算报告时核对坐标、类和轨迹后复用。

按胜局数、实际展开量、固定选法顺序选优。在校准段 4651–4800 的 38 局首轮未解发牌上，如果固定走 1,000 节点首步，融合第一类的两种代表各解 2 局，价值代表整体展开较少。组合规则实际转到首步的 28 局中，两种代表仍各解同样的 2 局，动作代表少展开 33 个节点，因此该入口的首步选择保留动作代表。全额 1,250 节点档也选动作代表。

| 首步选法 | 校准段 28 次组合分支胜局 | 回顾段 44 次组合分支胜局 | 回顾段组合规则总胜局 |
| --- | ---: | ---: | ---: |
| 融合第一类动作代表 | 2 | 2 | 190/250 |
| 融合第一类价值代表 | 2 | 2 | 190/250 |
| 融合第二类动作代表 | 0 | 0 | 188/250 |
| 融合第二类价值代表 | 0 | 0 | 188/250 |
| 单独按后继价值选第一类 | 1 | 3 | 191/250 |

回顾段单独按后继价值多解 4933，校准段却少解 4687。冻结的组合选法回顾段比现行窗口多解 4992、少展开 4,646 节点。5010 的 1,000 节点可胜类排融合第六、后继价值第三，五种选法均未命中。5035 的融合第一类中，动作代表坐标 30 未解，价值代表坐标 33 在两档均获胜。该局实际走原队列，所以这个类内差异未改变组合规则的胜局。

独立重建 109 局选步，复查 509 个复用搜索与 301 个新增搜索。报告与 9 份新增胜局轨迹复跑逐字节一致，30 份复用胜局轨迹也逐份核验。见 `reports/opening_budget_selectors_4651_5050/verification.json`。

~~~powershell
python -B -m benchmarks.calibrate_opening_budget_selectors --verification reports/opening_fusion_probe_successors_5001_5050/verification.json --prior-opening-scan reports/opening_tail_window_successors_4951_5000/verification.json --output-dir reports/opening_budget_selectors_4651_5050_reproduction
~~~

### 全部合法首步的两档预算标签

补齐 seed 4651–5050 中 109 局首轮未解发牌的全部合法首步。3,785 个坐标在 1,000 和 1,250 节点各有一条深度 199、默认排序、对称去重的真实搜索结果。共复用 4,056 条同预算结果，新搜 3,514 条。同一档若有两份已有记录，动作、计数和胜局轨迹字节均须一致。1,000 档所有胜步在 1,250 档复现了相同动作和计数。

| 数据分区 | 牌局 | 首步坐标 | 1,000 节点胜步／有胜步发牌 | 1,250 节点胜步／有胜步发牌 |
| --- | ---: | ---: | ---: | ---: |
| 训练候选 4651–4800 | 38 | 1,320 | 29／4 | 76／7 |
| 回顾 4801–5050 | 71 | 2,465 | 104／16 | 181／23 |
| 合计 | 109 | 3,785 | 133／20 | 257／30 |

两个预算分别有 12 和 23 个对称类出现类内胜负差异。固定融合第一类动作代表只覆盖 5 和 7 个存在胜步的发牌。训练候选文件与回顾文件物理分开，每行附带发牌 seed、动作坐标、对称类、完整后继牌面、冻结模型的类名次、两档实际结果和可用的胜局轨迹摘要。`manifest.json` 记录分区边界及每份文件的 SHA-256。seed 5051–5100 保留作独立验证，未生成标签。

训练候选在 1,000 节点档只有 4 局正例发牌。下一阶段按发牌分组验证模型，确保同局及同类的坐标归在同一折。清单、两份数据文件和 168 份新增轨迹逐字节复跑一致，另有 222 份复用胜局轨迹通过精确重跑。实验归档见 `reports/opening_budget_labels_4651_5050/verification.json`。

~~~powershell
python -B -S -m benchmarks.build_opening_budget_labels --verification reports/opening_budget_selectors_4651_5050/verification.json --output-dir reports/opening_budget_labels_4651_5050_reproduction
~~~

### 两档预算后继价值的发牌四折验证

用 seed 4651–4800 的 38 局训练候选做四折，1,000 节点档四局有胜步的发牌各进一个验证折，同一发牌的全部首步始终在同一侧。共享编码器与动作头冻结，1,000 和 1,250 节点各训练一个线性价值输出。先让每局总权重相同、每局内各对称类总权重相同，再分别归一化正负标签，使两类各占最终总权重的一半。训练只读训练分区。按折外首选坐标胜数、选中可胜类数、展开量和固定顺序，在 10、40 轮与三种选法中选优。全训练分区重拟合并冻结两个输出后，才读取 4801–5050 的 71 局回顾数据。

| 预算与分区 | 原冻结后继价值 | 原冻结融合首步 | 新价值评分 |
| --- | ---: | ---: | ---: |
| 1,000 节点，38 局折外 | 1 | 2 | 2 |
| 1,000 节点，71 局回顾 | 3 | 3 | 3 |
| 1,250 节点，38 局折外 | 2 | 3 | 3 |
| 1,250 节点，71 局回顾 | 6 | 4 | 5 |

1,000 节点档选 **40 轮、按新价值与动作名次融合后取价值代表**。回顾时相对冻结融合补回 4876、漏掉 4992。4876 当时未转入短探测首步，实际组合分支覆盖从 2 局降为 1 局，整批由 190/250 降至 189/250。1,250 节点档选 **10 轮、单独取新价值最高类的代表**。它相对冻结融合多解一局，仍低于原冻结后继价值。两档都未命中 5010 的低预算可胜类。保留现行窗口和冻结选步。

核对 18 次拟合的 seed 清单、152 次折外排序和从导出权重重建的 142 次回顾排序。报告与两档线性权重逐字节复跑一致。权重文件记录冻结编码器摘要和拟合用的 seed，seed 5051–5100 未进入这轮训练或回顾。见 `reports/opening_budget_value_folds_4651_5050/verification.json`。

~~~powershell
python -B -m benchmarks.train_opening_budget_values --verification reports/opening_budget_labels_4651_5050/verification.json --output-dir reports/opening_budget_value_folds_4651_5050_reproduction
~~~

### 组合分流的第二批独立验证与百局配对

在预留 seed 5051–5100 原样复核 14 张门槛和 250 节点探测，融合分支继续用原冻结第一类动作代表。运行前核对 1,300 个既有评估发牌，冻结模型的训练、验证及校准发牌，以及两档价值模型训练、验证和回顾发牌的隔离。

| 方案 | 5051–5100 胜局 | 第二批实际展开 | 5001–5100 胜局 | 两批实际展开 |
| --- | ---: | ---: | ---: | ---: |
| 5,000 节点直接搜索 | 37/50 | 84,558 | 76/100 | 151,032 |
| 1,250 节点固定融合首步 | 37/50 | 82,667 | 76/100 | 148,136 |
| 现行 2,500 次窗口 | 39/50 | 81,801 | 78/100 | 148,410 |
| 14 张门槛与 250 节点探测 | 36/50 | 82,359 | 75/100 | 147,347 |

两种分流共同解出 75 局，共同未解 22 局。现行窗口独有 **5061、5063、5099**，组合规则没有独有胜局。5061、5063 的固定融合首步在全额 1,250 节点解出，组合路径的同一首步在 1,000 节点未解。5099 由现行窗口沿原队列解出，组合规则探测后改走首步。第二批组合规则有一局直接续搜，14 局探测均未刷新归堆峰值。按胜局优先的事前准则，继续使用现行窗口。

独立核对全部 50 局的调用、节点账目及逐局结果，重算两批配对。第二批报告和 110 份胜局轨迹复跑逐字节一致；抽出共享批处理函数后，第一批报告与 117 份轨迹也逐字节复现。故意复用历史、训练、验证和校准发牌时，输入在创建输出前被拒。见 `reports/opening_fusion_probe_holdout_5051_5100/verification.json`。

~~~powershell
python -B -m benchmarks.replicate_opening_fusion_probe_holdout --verification reports/opening_fusion_probe_holdout_5001_5050/verification.json --value-verification reports/opening_budget_value_folds_4651_5050/verification.json --output-dir reports/opening_fusion_probe_holdout_5051_5100_reproduction
~~~

### 第二批组合分流的两档全首步与临界预算

穷举 seed 5051–5100 首轮未解 15 局的 515 个合法首步。两档均采用深度 199、默认排序和对称去重，同一对称类的各坐标仍分别搜索。

| 每个首步的节点上限 | 获胜坐标 | 获胜对称类 | 有胜步的发牌 |
| ---: | ---: | ---: | --- |
| 1,000 | 10 | 3 | 5056、5059、5061 |
| 1,250 | 35 | 12 | 5056、5059、5061、5063 |

5061 的固定融合首步至少需要 **1,157 节点**，另有坐标 6 和 7 在 1,000 节点内获胜。5063 的固定融合首步至少需要 **1,230 节点**，1,000 节点档无可胜首步。5099 的所有首步在两档均未解，其原队列累计 **4,706 节点**首次获胜，须在首轮后追加 956 个节点。5073 的原队列在累计 **3,975 节点**获胜，需追加 225 个节点。

把两批已测临界路径一起核算，5010、5061、5063 若保留各自的固定融合首步，允许的探测上限分别为 234、93、20 个节点。固定支出至多 20 个节点才能同时给这三条首步保留足额。已测的三个原队列胜局最快也要追加 225 个节点才能直接解出，5099 又在既定的 250 节点探测内没有刷新峰值。缩短探测可缓解固定首步预算的损失，5099 仍须决定继续原队列。此处是六条固定路径的预算核算，实际分流仍沿用现行窗口。

核对 1,030 次首步搜索、29 个已有分支、14 次短探测及四条临界路径。第二批报告与 49 份轨迹逐字节复跑一致，第一批报告及 49 份轨迹也通过共享扫描函数复跑。见 `reports/opening_fusion_probe_successors_5051_5100/verification.json`。

~~~powershell
python -B -S -m benchmarks.analyze_opening_fusion_probe_replication --verification reports/opening_fusion_probe_holdout_5051_5100/verification.json --first-scan reports/opening_fusion_probe_successors_5001_5050/verification.json --output-dir reports/opening_fusion_probe_successors_5051_5100_reproduction
~~~

### 融合分流原队列未解后的手动重试对照

在预留 seed 5101–5150 执行现行 2,500 次窗口。仅对它选择原队列且实际用完 5,000 节点的发牌执行两种重试，分别用冻结融合首步搜索 1,250 节点，以及从发牌起点按默认排序重搜 10,000 节点。初次求解统一解出 33 局、展开 81,459 个节点，11 局符合重试条件。

| 同一组触发发牌的重试 | 补回 | 额外实际展开 | 含初次求解的整批胜局 |
| --- | ---: | ---: | ---: |
| 冻结融合首步，1,250 节点 | 0 | 8,970 | 33/50 |
| 默认重搜，10,000 节点 | 3 | 83,890 | 36/50 |

默认重搜补回 5104、5127、5132。此前用于提出重试方案的 100 局中，同条件触发 10 局，冻结融合首步曾补回 5010。这次独立批次未复现融合首步的增益，界面继续保留默认重试。附加离线核验让 11 个原队列在 5,000 节点暂停后直接续搜至 10,000，逐局路径、结果和计数均与从头重搜相同，实际追加展开 41,141 个节点，避免再展开已经处理的 42,749 个节点。下一项交付将这一队列复用接入桌面的原有重试按钮。

运行前核对 1,350 个既有评估发牌及训练、验证隔离。50 次初次求解、22 次独立重试及 36 份胜局轨迹已核验，报告和轨迹复跑逐字节一致。见 `reports/fusion_opening_retry_holdout_5101_5150/verification.json`。

~~~powershell
python -B -m benchmarks.compare_fusion_opening_retry_holdout --verification reports/opening_fusion_probe_holdout_5051_5100/verification.json --output-dir reports/fusion_opening_retry_holdout_5101_5150_reproduction
~~~

### 融合分流的终端入口

`autoplay.py --fusion-tail-routed` 接收 4901–5000 两批配对的核验记录，检查窗口选择和所用模型。冻结动作组合评分与后继价值评分共用实验的类名次融合实现，动作名次用于打破并列和选择融合第一类的代表。首轮、原队列和模型分支按各自的固定预算运行。只在开局分支读取并核对权重，再执行一次融合选步。

| 发牌 | 实际路径 | 展开节点 | 保存的搜索设置 |
| --- | --- | ---: | --- |
| 4802 | 首轮解出，85 步 | 91 | 初始牌面，3,750 节点 |
| 4965 | 原队列续搜解出，115 步 | 2,563 | 第 0 步，5,000 节点，深度 200 |
| 4809 | 融合首步分支解出，99 步 | 3,575 | 第 1 步，1,250 节点，深度 199 |
| 4992 | 原队列达到上限 | 3,451 | 保留已有输出文件，空目标路径不生成文件 |

种子 4802 和 4965 均用 `python -S` 实测。另将核验归档复制到独立目录，在两份权重均缺失的情况下复现了 4965，同样条件下 4809 报告缺少权重。4809 正常运行时加载两份权重各一次，融合评分调用一次。两条胜局与历史轨迹逐字节一致，终端回放逐条核对路径及搜索计数。

七个输入文件的同路径和硬链接输出均在启动搜索前被拒绝。独立副本中的改写权重、等长改写报告和四组冲突搜索参数均被拒绝。本次共享评分重构后，100 局配对的两个单批报告和共 152 份胜局轨迹逐字节复跑一致。见 `reports/fusion_tail_routed_cli/verification.json`。

~~~powershell
python autoplay.py --seed 4965 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json --save-trace traces/seed_004965_fusion.json
python autoplay.py --seed 4809 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json --save-trace traces/seed_004809_fusion.json
python replay.py traces/seed_004809_fusion.json --reproduce-search --check-search-counts
~~~

### 融合分流的桌面入口

可用 `gui.py --fusion-tail-routed` 传入终端使用的百局核验记录。记录通过校验后，窗口在初始牌面提供「融合分流求解」，使用同一 2,500 次展开窗口及延迟载入的模型。求解走既有后台线程和取消机制，胜局继续使用现有播放、跳步与保存入口。

在 Tk 8.6.15 窗口中，4965 沿原队列解出并从第 0 步播放，4809 从融合首步续搜并可跳到第 1 步。两条播放都正常走到获胜。桌面保存文件与终端归档逐字节一致。取消 4809 的后台求解后，原牌面保留，迟到的求解结果未进入播放。4992 达到 5,000 节点上限后的默认重试结果及计数与独立直接搜索一致，该局在 10,000 节点仍未解出，换排序入口仍可用。

保存 trace 和牌局时，验收确认同路径和硬链接均受核验输入保护。真实窗口验收及两份胜局文件复跑逐字节一致。见 `reports/fusion_tail_routed_gui/verification.json`。

~~~powershell
python gui.py --seed 4809 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json
python -B -m benchmarks.verify_fusion_tail_gui --terminal-verification reports/fusion_tail_routed_cli/verification.json --output-dir reports/fusion_tail_routed_gui_reproduction
~~~

### 桌面融合分流复用原队列重试

桌面融合分流选择原队列且到累计 5,000 节点未解时，保留暂停的搜索。玩家点击原有的「加大预算重试」后，同一个后台队列继续到累计 10,000 节点。出现胜局后照常播放或保存。换排序使用该排序的独立队列；融合首步分支耗尽预算后的默认重试从发牌起点开始。

| 发牌 seed | 默认重试累计展开 | 点击重试后的追加展开 | 避免重复展开 |
| --- | ---: | ---: | ---: |
| 5104 | 5,292 | 1,775 | 3,517 |
| 5127 | 6,588 | 1,829 | 4,759 |
| 5132 | 5,939 | 2,428 | 3,511 |

三局均在真实 Tk 窗口从暂停队列解出，动作与计数和独立重搜相同。保存文件与从头重搜后使用同一桌面格式导出的文件逐字节一致；桌面格式省略默认的第 0 步搜索起点，补入该字段后也和实验归档一致。重试原队列时不会调用融合评分。

真实窗口还验证了停止正在重试的队列、换牌后丢弃已经算出的迟到胜局、空闲时换牌清除暂停队列，以及换排序失败后仍保留默认队列。5102 的融合首步分支失败后仍可按默认排序重搜并获胜。另在禁用第三方包的运行中，4992 在 10,000 节点仍未解后，可在同一队列继续到 12,500，结果与独立搜索一致。桌面报告与三条新轨迹复跑逐字节一致，早期窗口验收报告和两条轨迹也保持一致。见 `reports/fusion_retry_gui/verification.json`。

~~~powershell
python gui.py --seed 5104 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json
python -B -m benchmarks.verify_fusion_retry_gui --retry-verification reports/fusion_opening_retry_holdout_5101_5150/verification.json --output-dir reports/fusion_retry_gui_reproduction
~~~

### 原队列续搜与换排序的独立 50 局对照

在预留 seed 5151–5200 原样执行现行融合分流。初次解出 32 局，展开 81,413 个节点。10 局选择原队列且用完 5,000 节点，在同一队列继续到 10,000，逐局与默认独立重搜的结果、路径和计数完全相同。补回 5152、5155，整批达到 34/50。该阶段追加展开从独立重搜的 76,306 降至 39,831，避免重复展开 36,475 个节点。

对默认 10,000 节点后仍未解的同一组 8 局配对。

| 下一次重试 | 追加展开 | 独有胜局 |
| --- | ---: | --- |
| 同一默认队列续到 12,500 节点 | 14,574 | 5156 |
| 低牌压埋优先，从头搜 10,000 节点 | 55,887 | 5165、5169 |

按第一种失败再用第二种的顺序核算，两种顺序均达到 37/50。先续默认队列，再对未解局换排序，这一阶段追加展开 61,716；反向顺序追加 66,065。当前仍由玩家选择重试顺序。

运行前核对 1,400 个既有评估发牌及训练、验证隔离。50 次初次求解、10 次默认重试、8 次延长及 8 次换排序已独立复核。报告和 37 份轨迹逐字节复现，共享初次求解的归档代码抽出后，上一批报告与 36 份轨迹也逐字节一致。见 `reports/fusion_queue_retry_holdout_5151_5200/verification.json`。

~~~powershell
python -B -m benchmarks.compare_fusion_queue_retry_holdout --gui-verification reports/fusion_retry_gui/verification.json --output-dir reports/fusion_queue_retry_holdout_5151_5200_reproduction
~~~

### 短续搜与换排序的顺序校准

取 seed 5101–5150 与 5151–5200 中默认 10,000 节点后仍未解的各 8 局。六种顺序在换排序前分别停在 10,000、10,250、10,500、11,000、11,500 或 12,500。若仍未解，用低牌压埋优先从头搜 10,000 个节点；两种排序都未解且默认队列仍可续搜，回到同一默认队列继续至 12,500。停在 10,000 表示立刻换排序。

| 换排序前默认队列累计上限 | 校准批额外展开 | 回顾批额外展开 |
| ---: | ---: | ---: |
| 10,000 | 68,145 | 66,065 |
| 10,250 | 68,425 | 57,750 |
| 10,500 | 68,686 | 58,165 |
| 11,000 | 69,178 | 59,073 |
| 11,500 | 69,680 | 60,051 |
| 12,500 | 70,691 | 61,716 |

校准批六种顺序均只补回 5116，固定候选为直接换排序。回顾批各补回 5156、5165、5169。先短续至 10,250 在回顾批少展开 8,315 个节点，主要因为 5156 在默认队列累计 **10,224** 节点即可解出，省去了该局的换排序尝试。低牌压埋优先的三条胜路分别在 5116 的 **8,487**、5165 的 **6,432**、5169 的 **3,558** 节点首次解出。回顾批已经用于观察短续搜效果，下一批将预先固定三种顺序并作独立对照。

独立核对 96 个默认预算结果、16 次换排序、四条临界路径及 32 次实际交替执行。禁用第三方包复跑报告与八份轨迹逐字节一致，较早的四条临界预算诊断和其 49 份轨迹也复跑一致。见 `reports/fusion_queue_retry_order_5101_5200/verification.json`。

~~~powershell
python -B -S -m benchmarks.calibrate_fusion_queue_retry_order --verification reports/fusion_queue_retry_holdout_5151_5200/verification.json --output-dir reports/fusion_queue_retry_order_5101_5200_reproduction
~~~

### 三种重试顺序的独立 50 局验证

在预留 seed 5201–5250 上冻结三种顺序。现行融合分流初次解出 36 局，四局原队列耗尽后继续到 10,000，均未解出。对这四局实际执行三种顺序，换排序均从发牌起点按低牌压埋优先搜 10,000 节点。短续搜或换排序失败后，需要再用默认排序时沿同一暂停队列继续到 12,500。

| 换排序前默认队列累计上限 | 补回发牌 | 10,000 节点之后的追加展开 | 整批胜局 |
| ---: | --- | ---: | ---: |
| 10,000，立刻换排序 | 5205、5220 | 24,142 | 38/50 |
| 10,250，短续搜后换排序 | 5205、5220 | 24,599 | 38/50 |
| 12,500，完整续搜后换排序 | 5205、5220 | 28,610 | 38/50 |

三种顺序的两局胜利均来自换排序。立刻换排序比先续到 10,250 少展开 457 个节点，比先续完 12,500 少展开 4,468 个节点。上一批回顾中，先续到 10,250 曾少展开 8,315 个节点。各批的触发局数有限，桌面保留由玩家选择的重试顺序。

运行前核对 1,450 个既有评估发牌及训练、验证隔离。独立重搜 50 次初次求解和四次默认重试，重复实跑 12 条重试顺序，逐条核对 24 次搜索调用，其中 12 次在同一默认队列上续搜，12 次换排序重新搜索。报告与 42 份胜局轨迹逐字节复跑一致。见 `reports/fusion_retry_order_holdout_5201_5250/verification.json`。

~~~powershell
python -B -m benchmarks.compare_fusion_retry_order_holdout --verification reports/fusion_queue_retry_order_5101_5200/verification.json --output-dir reports/fusion_retry_order_holdout_5201_5250_reproduction
~~~

### 桌面重试的预算和队列提示

每个可用的重试按钮同时显示排序、续搜或重搜以及节点上限。启动时状态栏显示从当前牌面重搜，或继续暂停队列并注明累计上限。两种排序可以同时处于不同预算档。点击或使用原有的 `Shift+F1`、`Ctrl+F1`，启动的是对应按钮显示的搜索。

在真实 Tk 8.6.15 窗口中，5220 先沿默认队列从 5,000 续至 10,000，再以低牌压埋优先重搜，点击与快捷键的按钮文字、启动状态、预算和结果逐项一致。5156 保持同一默认队列续至 12,500 获胜。两局胜路与归档的动作、节点计数一致。5229 两种排序同时显示 12,500 节点，在最小窗口宽度可操作；分别停止和切换发牌后，旧按钮、队列和快捷键都已清除。5102 的融合首步耗尽后，两种排序都从初始牌面重搜。全量 631 项测试通过，桌面核验报告复跑逐字节一致。

~~~powershell
python -B -m benchmarks.verify_desktop_retry_budgets --holdout-verification reports/fusion_retry_order_holdout_5201_5250/verification.json --output-dir reports/desktop_retry_budgets_reproduction
~~~

核验见 `reports/desktop_retry_budgets/verification.json`。

### 换排序的列评分缓存配对计时

使用 seed 5101–5250 三批归档中默认队列累计 10,000 节点仍未解的 20 局，分别有 8、8、4 局。逐局重建默认队列，经 3,750、5,000、10,000 三档后，从发牌起点用低牌压埋优先重搜至 10,000。若仍未解，继续原默认队列至 12,500。两组分别用各自的列评分缓存和同牌面共享的列评分缓存，容量均为每个缓存 4,096 项。每种排序独立搜索，队列、去重记录和排序规则各自照常工作。

本机用标准库环境暖机后运行六轮，每轮 20 个同牌面对照。交替两组的运行顺序，每局各有三次先跑独立缓存和三次先跑共享缓存。CPU 时间、经过时间分别计量，计时区间为实际搜索调用。发牌、缓存对象准备、归档校验和写报告在计时之外。

| 20 局一轮的统计 | 各自缓存 | 同牌面共享 |
| --- | ---: | ---: |
| 换排序重搜的经过时间中位数 | 8.96 秒 | 9.05 秒 |
| 换排序重搜的 CPU 时间中位数 | 8.86 秒 | 9.04 秒 |
| 重搜及其后的默认续搜经过时间中位数 | 11.10 秒 | 11.19 秒 |
| 换排序重搜的缓存命中率 | 99.72% | 99.87% |
| 换排序重搜的缓存未命中 | 3,791 | 1,853 |
| 换排序完成时单局缓存条目数峰值 | 521 | 371 |

共享减少了 51.1% 的重搜未命中。单轮重搜经过时间的变化在 −4.92% 到 +2.61% 之间，六轮中位数增加约 1.06%。样本内散布比中位差值更大，现行求解继续使用各自的缓存。120 对实测逐阶段匹配归档中的走法和全部搜索计数。共享与各自缓存均在换排序时补回 5116、5165、5169、5205、5220，另由默认追加补回 5156。另跑两轮核对了缓存计数，并用 35 次独立搜索复核两类重试、精确复跑六条原有胜局轨迹。

~~~powershell
python -B -S -m benchmarks.time_fusion_retry_column_cache --verification reports/fusion_retry_order_holdout_5201_5250/verification.json --output-dir reports/fusion_retry_cache_reproduction
~~~

原始计时见 `reports/fusion_retry_cache/timings.json`，复核见同目录的 `verification.json`。

### 低牌队列追加一档的独立 50 局验证

在预留 seed 5251–5300 上冻结现行融合分流。只有初次沿原队列续搜且用完 5,000 节点的牌局进入本次重试对照。默认队列续至 10,000 仍未解时，从发牌起点用低牌压埋优先重搜至 10,000。若未解，恢复暂停的默认队列续至 12,500。最后只对仍未解且保有低牌队列的牌局，继续该队列至累计 12,500。

| 阶段 | 尝试局数 | 新增胜局 | 本阶段额外展开 | 整批累计胜局 |
| --- | ---: | --- | ---: | ---: |
| 初次融合分流 | 50 | 34 局 | 82,612 | 34 |
| 默认队列续至 10,000 | 8 | 5270、5276、5286 | 23,636 | 37 |
| 低牌压埋优先重搜至 10,000 | 5 | 5252 | 30,308 | 38 |
| 默认原队列续至 12,500 | 4 | 5296 | 7,667 | 39 |
| 低牌压埋优先原队列续至 12,500 | 3 | 无 | 7,313 | 39 |

最后一档在 5257、5278、5291 上分别追加展开 1,992、2,670、2,651 个节点，三局都到达节点上限。当前样本支持保留手动入口。整批最终仍有 11 局未解，其中 8 局走融合首步分支，3 局耗尽了两种排序的追加预算。

执行前核对 1,500 个历史评估发牌和训练、验证隔离。独立重算 50 局首轮与分流结果，重跑 8 条实际重试序列和 20 个分阶段结果，核对两种排序各自保留的队列。报告和 39 份胜局轨迹复跑逐字节一致。见 `reports/fusion_alternate_extension_holdout_5251_5300/verification.json`。

~~~powershell
python -B -m benchmarks.compare_fusion_alternate_extension_holdout --verification reports/fusion_retry_order_holdout_5201_5250/verification.json --output-dir reports/fusion_alternate_extension_holdout_5251_5300_reproduction
~~~

### 两种队列重试后未解牌局的全首步回查

对 seed 5251–5300 最终未解的 11 局，逐个搜索全部 379 个合法首步的实际坐标。每个后继用默认排序、对称去重、1,250 节点和深度 199。8 局融合首步分支失利共试搜 275 个坐标，5265 和 5268 找到 7 个获胜坐标。耗尽两种排序追加预算的三个牌局共试搜 104 个坐标，在此预算内均未找到胜路。

| 发牌 | 获胜坐标 | 最靠前的获胜融合代表 | 最靠前的含胜步价值类 | 最靠前的获胜价值代表 |
| ---: | --- | ---: | ---: | ---: |
| 5265 | 14 | 11 | 7 | 7 |
| 5268 | 10、23–26、34 | 5 | 5 | 7 |

坐标编号沿用每局合法走法的生成顺序，从 1 开始。379 个坐标构成 115 个对称类，其中 4 个类含胜步。5268 的两个类同时含胜步与未解的坐标，后继价值排序第 5 的类能解出的坐标是 34，该类的固定价值代表是 31。按价值代表试搜时，这局最靠前的胜路在第 7 类。

报告复跑逐字节一致。独立重跑 379 次坐标求解，并从冻结权重重算三种排序和代表坐标，核对全部 115 个类、8 条原分支记录和 7 份胜局轨迹。本批用于回顾诊断，下一次候选探测对照采用预留 seed 5301–5350。

~~~powershell
python -B -m benchmarks.analyze_fusion_alternate_extension_successors --verification reports/fusion_alternate_extension_holdout_5251_5300/verification.json --output-dir reports/fusion_alternate_extension_successors_5251_5300_reproduction
~~~

详见 `reports/fusion_alternate_extension_successors_5251_5300/verification.json`。

### 八候选短探测的独立 50 局对照

预留 seed 5301–5350，保持现行 3,750 节点首轮和末段 2,500 次展开的分流规则。仅在进入融合首步分支时对照两个 1,250 节点方案。短探测先加入融合第一类的动作代表，再按冻结后继价值顺序补齐至八个对称不等价候选。逐个探测到 50 节点，有解即结束。否则在仍可续搜的队列中优先选归堆峰值最高、最早达到峰值者，仍相同则按探测顺序。八个候选都探测后，该队列续至累计 900 节点。

| 50 局对照 | 现行融合首步 | 八候选短探测 |
| --- | ---: | ---: |
| 胜局 | 36 | 36 |
| 9 局实际首步分支的展开 | 8,040 | 5,820 |
| 整批展开 | 75,438 | 73,218 |

两组胜局为同一批首轮胜局。实际触发的 9 局都未解，短探测在这些分支少展开 2,220 个节点，约 27.6%。这批的分支样本均为失利牌局。下一次用已知同时有成功与失败候选的档案检验如何选续搜队列。

| 回顾发牌 | 本次探测的已知胜步 | 实际续搜坐标 | 独立搜索已知胜步至 900 节点 |
| ---: | ---: | ---: | --- |
| 5265 | 14 | 12 | 解出 |
| 5268 | 23 | 17 | 解出 |

两局回顾与独立批次分开统计。两条获胜坐标都进入短探测，归堆规则续搜的队列均失利。独立重算 50 局分流、88 次探测及 11 次原队列续搜，核对总预算和 1,550 个历史评估发牌及训练验证隔离。报告与 36 份胜局轨迹复跑逐字节一致。

~~~powershell
python -B -m benchmarks.compare_opening_shortlist_probe_holdout --verification reports/fusion_alternate_extension_successors_5251_5300/verification.json --output-dir reports/opening_shortlist_probe_holdout_5301_5350_reproduction
~~~

见 `reports/opening_shortlist_probe_holdout_5301_5350/verification.json`。

### 八候选探测后的三种续搜选择

使用 seed 4801–5050 中已归档的 71 局首轮失利发牌。逐局构造与独立短探测相同的八候选名单，每个探测至 50 节点，把每条原队列分别续到累计 900 节点，用于核对名单可达到的覆盖上限。对照三种选择规则时，每个方案只计八次探测和所选队列的额外展开，总节点上限为 1,250。三种选择都只使用暂停前可取得的信息。

状态价值方案使用冻结的共享编码器价值头，对每条队列首个待展开的牌面评分。暂停时尚未展开当前节点就用该节点。暂停时已开始展开，则用堆顶未展开节点，堆为空时用当前节点。按状态价值从高到低选择，同分沿用探测顺序。

| 续搜选择 | 解出发牌 | 在 7 局有可解候选的发牌中漏掉 | 71 局分支展开 |
| --- | --- | ---: | ---: |
| 归堆峰值、最早达到峰值、探测顺序 | 4898 | 6 | 41,937 |
| 原后继价值类名次 | 无 | 7 | 40,734 |
| 暂停牌面的冻结状态价值 | 4933、5035 | 5 | 41,995 |

71 局的 568 个候选坐标中，10 个在本档解出，覆盖 7 局。另有 16 局在全首步 1,250 节点归档中有胜路，其中 4 局的已知胜步全部在名单外，12 局的名单中有已知胜步但在累计 900 节点内未解出。全量回顾中，原融合首步单独使用 1,250 节点可解 4 局。另测 5265、5268，两局都再次找到名单内的已知胜步，三种规则均选了其他队列。

按胜局数、展开量、固定顺序冻结暂停牌面估值，供预留批次与两条既有基线做独立对照。本批使用已归档回顾发牌。独立重跑包含两局诊断的 584 个坐标，复核每条原队列的暂停位置和状态价值，报告与 12 份胜局轨迹复跑逐字节一致。

~~~powershell
python -B -m benchmarks.compare_opening_probe_queue_selectors --labels-verification reports/opening_budget_labels_4651_5050/verification.json --shortlist-verification reports/opening_shortlist_probe_holdout_5301_5350/verification.json --output-dir reports/opening_probe_queue_selectors_4801_5050_reproduction
~~~

见 `reports/opening_probe_queue_selectors_4801_5050/verification.json`。

### 暂停牌面状态价值的独立 50 局对照

预留 seed 5351–5400，使用与回顾相同的冻结模型。三组共用首轮搜索和融合分流。触发首步分支时，现行方案把 1,250 节点给单个融合首选，另两组各自实际执行八次 50 节点探测，再按归堆峰值或暂停牌面状态价值选择原队列续至 900。两组的起始队列、探测结果和暂停位置逐一相同。另从每个候选的实际坐标独立搜索至 900，测量名单可覆盖的胜局。

| 50 局对照 | 现行融合首步 | 短探测后按归堆峰值 | 短探测后按暂停牌面估值 |
| --- | ---: | ---: | ---: |
| 胜局 | 40 | 40 | 40 |
| 3 局触发首步分支的展开 | 3,031 | 2,160 | 2,150 |
| 整批展开 | 61,867 | 60,996 | 60,986 |

三组胜局为同一批首轮胜局。5359、5381、5397 触发首步分支，两条探测规则在这三局都选择了不同的队列。名单中 24 个候选在累计 900 节点内均未解出，这批没有可用于比较选中胜路能力的牌局。暂停估值方案比归堆规则少展开 10 个节点，比现行融合首步少展开 881 个节点。现行分流和首步规则继续使用。

执行前核对 1,600 个历史评估发牌及训练、验证隔离。独立复核了 50 局分流、24 个暂停牌面的价值、24 个名单覆盖搜索及 6 次实际原队列续搜。报告和 40 份胜局轨迹复跑逐字节一致。抽出共用探测逻辑后，前一轮 71 局报告及其 12 份轨迹也能逐字节复跑。

~~~powershell
python -B -m benchmarks.compare_opening_pending_value_holdout --verification reports/opening_probe_queue_selectors_4801_5050/verification.json --output-dir reports/opening_pending_value_holdout_5351_5400_reproduction
~~~

见 `reports/opening_pending_value_holdout_5351_5400/verification.json`。

### 八候选两批独立对照的全首步回查

选取 seed 5301–5350、5351–5400 中实际进入融合首步分支的 9 局和 3 局。逐个搜索 415 个合法首步的实际坐标，分别用累计 900 和 1,250 节点上限、深度 199、默认排序和对称去重。重跑现行融合首选、固定八候选与两条续搜选择，核对已有对照的走法、探测结果和搜索计数。

| 批次 | 分支牌局 | 合法首步 | 900 节点解出 | 1,250 节点解出 |
| --- | ---: | ---: | --- | --- |
| 5301–5350 | 9 | 313 | 0 局 | 5309、5340 |
| 5351–5400 | 3 | 102 | 0 局 | 0 局 |

5309 的第 14 个坐标与 5340 的第 26 个坐标是两条胜路，两步都在八候选名单内。独立从对应坐标试搜，分别在 1,051 和 1,081 个保留节点时复现胜路，低一节点时达到上限，1,110 节点时也复现相同走法和计数。其余 10 局在 1,250 节点内均未找到胜路。本批没有胜路在八候选之外才出现，也没有在 900 节点内可解但被两条选择规则漏掉的牌局。

逐档独立复核 830 次搜索与 96 个暂停牌面估值。报告和两份胜局轨迹复跑逐字节一致。保留 seed 5401–5450 作缩短探测预算的独立对照。

~~~powershell
python -B -m benchmarks.analyze_opening_probe_holdout_successors --verification reports/opening_pending_value_holdout_5351_5400/verification.json --output-dir reports/opening_probe_holdout_successors_5301_5400_reproduction
~~~

见 `reports/opening_probe_holdout_successors_5301_5400/verification.json`。

### 每条探测 20 与 50 节点的独立对照

在预留 seed 5401–5450 上，固定融合分流及 1,250 节点分支上限。现行方案全给单个融合首步。两种探测方案沿用相同的八候选与冻结的暂停牌面价值，唯一实验变量是每条探测的节点上限。候选全部探测后，分别继续选中的原队列至累计 900 或 1,110 节点。独立搜索每个候选在对应档的结果，核对名单的可解覆盖。

| 50 局对照 | 现行融合首步 | 每条先探测 50 节点 | 每条先探测 20 节点 |
| --- | ---: | ---: | ---: |
| 胜局 | 39 | 39 | 39 |
| 3 局触发首步分支的展开 | 2,978 | 2,192 | 2,567 |
| 整批展开 | 63,105 | 62,319 | 62,694 |

两种探测方案在 5405、5409、5446 触发首步分支，三局的名单在两个预算内均未覆盖胜步。20 节点方案相对 50 节点方案多展开 375 个节点，相对现行融合首步少展开 411 个节点。

| 单列回顾 | 1,110 节点内可解坐标 | 50 节点探测选择 | 20 节点探测选择 |
| ---: | ---: | --- | --- |
| 5309 | 14 | 14，900 节点未解 | 19，未解 |
| 5340 | 26 | 18，未解 | 26，解出 |

5309 与 5340 均排除出独立批次的统计。执行前核对 1,650 个历史评估发牌及训练、验证隔离。独立核对全部 50 局分流、80 次探测的估值与两档名单搜索，以及 10 次同队列续搜。报告与 42 份轨迹逐字节复跑一致。参数化探测后，上一批 5351–5400 的旧报告及 40 份轨迹仍逐字节一致。

~~~powershell
python -B -m benchmarks.compare_opening_probe_budgets_holdout --verification reports/opening_probe_holdout_successors_5301_5400/verification.json --output-dir reports/opening_probe_budgets_holdout_5401_5450_reproduction
~~~

见 `reports/opening_probe_budgets_holdout_5401_5450/verification.json`。

### 两档短探测的两次复测与 150 局汇总

固定现行融合分流、冻结模型、八候选与暂停牌面估值，原样复测预留 seed 5451–5500 和 5501–5550。两种探测档仍各用 1,250 节点总预算。统一汇总时只包含三批独立发牌，5309、5340 的历史回顾单列。

| 批次 | 触发首步分支 | 现行融合首步 | 每条探测 50 | 每条探测 20 |
| --- | ---: | ---: | ---: | ---: |
| 5401–5450 | 3 | 39 | 39 | 39 |
| 5451–5500 | 2 | 44 | 44 | 44 |
| 5501–5550 | 6 | 39 | 39 | 40 |
| 合计胜局 | 11 | 122/150 | 122/150 | 123/150 |
| 合计展开 |  | 174,793 | 171,212 | 173,130 |

累计 900 节点的名单没有胜步。累计 1,110 节点的名单在 5458 有三个可解坐标 9、17、33，在 5528 有两个可解坐标 31、27。冻结估值在 5458 选中坐标 4，失去该局的可解机会。在 5528 选中坐标 31，并沿该队列续搜获胜。20 节点的 150 局结果比现行融合多解一局、少展开 1,663 个节点，比 50 节点多展开 1,918 个节点。

单列回看这两局，20 节点估值前两位分别是 5458 的坐标 4、9 与 5528 的坐标 31、1。用已有的 50 节点估值在各自的两条队列中比较，坐标 9 与 31 分别排首位。独立验证对应胜路在 974 与 1,041 个保留节点时可重现，也能在 1,080 节点复现。两级探测将在预留批次实际执行。

独立核对新批次全部 100 局分流、128 次探测和对应估值、128 次名单覆盖及 16 次原队列续搜。复算三批摘要和 150 局汇总，核对 1,700 个历史评估发牌与训练、验证隔离。报告与 89 份胜局轨迹逐字节复跑一致。

~~~powershell
python -B -m benchmarks.replicate_opening_probe_budgets --verification reports/opening_probe_budgets_holdout_5401_5450/verification.json --output-dir reports/opening_probe_budgets_replication_5451_5550_reproduction
~~~

见 `reports/opening_probe_budgets_replication_5451_5550/verification.json`。

### 两级短探测的独立 50 局对照

预留 seed 5551–5600。四种方案共用现行首轮、分流与 1,250 节点分支上限。两级方案先对八条队列各探测至 20 节点，再将按暂停牌面估值排前两名的原队列各续至 50 节点。按新的暂停牌面价值选定最后一条原队列，同分沿用原探测顺序，任一阶段找到解法便结束。八支和两支全部触发时，最后一条的累计上限为 1,080，另七条的上限总和为 170。

| 50 局对照 | 现行融合首步 | 固定探测 50 | 固定探测 20 | 两级探测 |
| --- | ---: | ---: | ---: | ---: |
| 胜局 | 36 | 36 | 36 | 36 |
| 六个首步分支的展开 | 6,202 | 4,241 | 4,790 | 4,842 |
| 整批展开 | 75,557 | 73,596 | 74,145 | 74,197 |

5578 是本批唯一在探测名单内有可解首步的牌局。1,080 节点内可解坐标为 10、6 和 1，首档暂停估值分别排第 3、4 和 6，实际进入第二档的是 29 和 28。两级方案继续坐标 28，未解。

| 单列回顾 | 第二档坐标 | 最后续搜坐标 | 两级结果 |
| ---: | --- | ---: | --- |
| 5309 | 19、1 | 1 | 未解，胜步 14 未进第二档 |
| 5340 | 26、28 | 28 | 未解，原胜步 26 需 1,081 节点 |
| 5458 | 4、9 | 9 | 解出 |
| 5528 | 31、1 | 31 | 解出 |

独立重算 50 局分流、176 个候选覆盖搜索、80 次初档探测和 30 次同队列续搜。报告与 51 份轨迹逐字节复跑一致。此前两档固定探测的 5401–5450 报告及 42 份轨迹也逐字节一致。运行前核对训练、验证隔离及 1,800 个历史评估发牌。

~~~powershell
python -B -m benchmarks.compare_opening_two_stage_probe_holdout --verification reports/opening_probe_budgets_replication_5451_5550/verification.json --output-dir reports/opening_two_stage_probe_holdout_5551_5600_reproduction
~~~

见 `reports/opening_two_stage_probe_holdout_5551_5600/verification.json`。

### 暂停牌面的 1080 节点监督标签

沿用 seed 4651–4800 的 38 局训练候选与 seed 4801–5050 的 71 局回顾发牌。每局按冻结规则生成八个对称不等价的首步。每个实际坐标保留原队列，先搜到 20，再续到 50，最后续到累计 1,080。两个暂停快照记录当时首个待展开的完整牌面、暂停来源、搜索计数、冻结价值和牌面摘要。最终胜负与完整结果单列，同一实际坐标的两个快照共用该标签。

| 分区 | 发牌 | 候选 | 快照 | 可解候选 | 同时有胜负候选的发牌 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练候选 | 38 | 304 | 608 | 9 | 4 |
| 回顾 | 71 | 568 | 1,136 | 33 | 16 |

在这 4 局训练区可解发牌中，按冻结价值取前两名，20 节点时覆盖 3 局，50 节点时覆盖 2 局。回顾区对应为 5/16 和 7/16。后续拟合和选参数以发牌为单位，两个快照保留在同一折。seed 5601–5650 留作独立验证。

独立复核全部 872 个候选的新搜索和两档续搜、1,744 个快照及其价值。清单、两份分区数据与 42 份胜局轨迹逐字节复跑一致。见 `reports/opening_pause_budget_labels_4651_5050/verification.json`。

~~~powershell
python -B -m benchmarks.build_opening_pause_budget_labels --labels-verification reports/opening_budget_labels_4651_5050/verification.json --staged-verification reports/opening_two_stage_probe_holdout_5551_5600/verification.json --output-dir reports/opening_pause_budget_labels_4651_5050_reproduction
~~~

### 暂停价值输出的四折验证与回顾

冻结原共享编码器、动作头和状态价值头，从原状态价值初始化两条线性输出，分别用于 20、50 节点快照。两种损失各固定 40 轮。二分类先按发牌等权，再平衡正负类。成对排序只比较同局胜负候选，先对局内全部胜负对取平均，再让有胜负对照的发牌等权。四个正例发牌各进入一个验证折，同局的全部坐标和两个快照只在同一侧。

| 38 局折外对照 | 首档前两名覆盖 | 两级选择解出 | 分支展开 |
| --- | ---: | ---: | ---: |
| 原冻结状态价值 | 3 | 2 | 26,418 |
| 逐候选二分类 | 4 | 1 | 26,279 |
| 同局成对排序 | 4 | 2 | 25,937 |

按折外解出、首档覆盖、固定顺序选中同局成对排序。在全部 38 局重拟合并写出两条线性权重后，才读取 71 局回顾数据。总分支上限仍为 1,250，二档只续首档前两名，最终队列累计上限为 1,080。

| 71 局回顾 | 首档前两名覆盖 | 两级续搜解出 | 分支展开 |
| --- | ---: | --- | ---: |
| 原冻结状态价值 | 5 | 4809、5010、5015 | 49,087 |
| 两档均用学习价值 | 8 | 4928、4952 | 47,247 |

另在回顾归档上交叉使用两档分数。学习 20 档配冻结 50 档解出 4809、4899、4928、4952、5035，冻结 20 档配学习 50 档解出 4809、4933、4952、5010、5015。两组为利用归档实际结果计算的回顾结果，下一批才实际执行这两种组合。

独立核查了 18 次拟合的发牌、76 次折外选择，并从导出的权重复算回顾得分。冻结与两档学习方案各实跑 71 次，复核选中的原队列、走法与展开。报告和权重逐字节复跑一致。seed 5601–5650 仍留作独立验证。见 `reports/opening_pause_value_folds_4651_5050/verification.json`。

~~~powershell
python -B -m benchmarks.train_opening_pause_budget_values --verification reports/opening_pause_budget_labels_4651_5050/verification.json --output-dir reports/opening_pause_value_folds_4651_5050_reproduction
~~~

### 两档暂停价值搭配的独立 50 局对照

在预留 seed 5601–5650 上实跑四种估值搭配与现行融合首步。四组两级探测共用分流、八候选、首档前两名晋级、原队列续搜及 1,250 节点总分支上限。20 和 50 节点时分别使用原冻结状态价值或已导出的学习权重。沿实际坐标独立搜索八候选至 1,080，逐局核对晋级胜步和最终所选。

| 方案 | 六个分支中前两名有胜步 | 整批胜局 | 整批展开 |
| --- | ---: | ---: | ---: |
| 现行融合首步 | — | 36 | 81,204 |
| 两档冻结 | 1 | 36 | 81,147 |
| 仅 20 档学习 | 2 | 37 | 80,723 |
| 仅 50 档学习 | 1 | 36 | 80,633 |
| 两档学习 | 2 | 37 | 80,720 |

六局触发分支，名单在 5616、5641 各有两个可解坐标。5616 用冻结首档晋级坐标 32、8，均未解；用学习首档晋级 15、1，随后两种 50 档评分都选中坐标 15，沿原队列解出。5641 的五个方案均解出。两个 37 局方案保留了现行融合的全部胜局。预留下一批时把仅 20 档学习作为主要候选，四种搭配仍逐局对照。

执行前核对 1,850 个历史发牌，以及训练、回顾和原冻结模型的数据分区。独立复核全部 50 局分流、24 次两级实跑、48 次名单覆盖搜索及 72 次原队列续搜。报告与 46 份轨迹逐字节复跑一致。抽出评分入口后，原两级探测的 5551–5600 报告及 51 份轨迹也逐字节一致。见 `reports/opening_pause_value_holdout_5601_5650/verification.json`。

~~~powershell
python -B -m benchmarks.compare_opening_pause_value_holdout --verification reports/opening_pause_value_folds_4651_5050/verification.json --output-dir reports/opening_pause_value_holdout_5601_5650_reproduction
~~~

### 两档暂停估值复测与百局汇总

在预留 seed 5651–5700 上原样复测五个方案，权重、分流、八候选及 1,250 节点总预算保持冻结。预先指定仅 20 档用学习价值作为主要候选，再与 5601–5650 合并作逐局配对。

| 方案 | 新 50 局胜局 | 合计 100 局胜局 | 100 局合计展开 |
| --- | ---: | ---: | ---: |
| 现行融合首步 | 39 | 75 | 148,745 |
| 两档冻结 | 40 | 76 | 147,627 |
| 仅 20 档学习 | 40 | 77 | 147,234 |
| 仅 50 档学习 | 39 | 75 | 147,718 |
| 两档学习 | 40 | 77 | 147,040 |

新批触发四局。5679 的胜步 5 同时被两档冻结、仅 20 档学习、两档学习选中。仅 50 档学习将另一候选排在胜步前面，未解。5675 的胜步 17 在名单内，但任一方案的前两名都未覆盖它。新批的学习首档与冻结首档覆盖相同；合计十个触发分支中，学习首档覆盖三局，冻结首档覆盖两局，差异仍来自前一批的 5616。主要候选保留现行融合的全部胜路，新增 5616、5679，合计少展开 1,511 个节点。两档同时学习与主要候选解出的是同一批发牌。

运行前核对 1,900 个历史发牌以及训练、回顾和原冻结模型的数据分区。独立复核新批 50 局分流、16 次两级实跑、32 次名单覆盖搜索、48 次原队列续搜。报告与 44 份轨迹逐字节复跑一致，百局摘要和两轮成对差异均独立复算。见 `reports/opening_pause_value_replication_5651_5700/verification.json`。

~~~powershell
python -B -m benchmarks.replicate_opening_pause_value_holdout --verification reports/opening_pause_value_holdout_5601_5650/verification.json --output-dir reports/opening_pause_value_replication_5651_5700_reproduction
~~~

### 暂停价值方案的百局端到端计时

沿用已归档的 seed 5601–5700、权重、分流和 1,250 节点首步预算。在 Windows 11、Python 3.13.14、PyTorch 2.12.1 CPU 版单线程下，每轮对 100 局执行三个方案。六轮中，每个发牌各用一次三种方案的六种排列。计时包括发牌、首轮、分流，以及实际触发的首步排序、探测、暂停估值和续搜。归档读取、逐局核验和报告写入在计时区间外。

下表为六轮累计时间的中位数，单位为秒。触发列仅累计实际进入首步分支的 10 局，仍包括这 10 局各自的完整首轮搜索。

| 方案 | 百局 CPU | 百局墙钟 | 触发局 CPU | 触发局墙钟 |
| --- | ---: | ---: | ---: | ---: |
| 现行融合首步 | 9.352 | 9.420 | 2.125 | 2.156 |
| 两档冻结 | 9.266 | 9.306 | 2.219 | 2.226 |
| 仅 20 节点档学习 | 9.438 | 9.394 | 2.281 | 2.290 |

先在每轮内相减，再取差值中位数。相对现行融合首步，两档冻结的百局 CPU 和墙钟分别增加 0.078、0.075 秒，十局分别增加 0.102、0.041 秒。学习首档的百局分别增加 0.172、0.144 秒，十局分别增加 0.172、0.134 秒。学习首档的百局墙钟差在六轮之间从 −0.389 秒到 +0.369 秒，实测方向随轮次波动。

单列阶段的墙钟耗时为 PyTorch 导入与配置 2.011 秒、加载权重 0.004 秒、准备评分器及读出 0.0001 秒、九次暖机合计 1.308 秒。暖机覆盖首轮即解、原队列续搜和首步分支三种路径。1,800 次正式搜索逐局匹配归档，包括分流、走法和节点计数。独立复算顺序、阶段计时和汇总，验证 80 份已归档胜局文件的摘要，并在拒绝文件打开的条件下重跑九次暖机。 [原始计时](../reports/opening_pause_value_timing_5601_5700/timings.json) · [独立核验](../reports/opening_pause_value_timing_5601_5700/verification.json)

百局中学习首档多解两局，配对耗时的中位增量约为基线的 2%。据此预先指定学习首档为第三批独立对照的主要候选，并保留现行融合首步和两档冻结，以分辨两级探测和学习估值各自贡献。

~~~powershell
python -B -m benchmarks.time_opening_pause_value --verification reports/opening_pause_value_replication_5651_5700/verification.json --output-dir reports/opening_pause_value_timing_5601_5700_reproduction
~~~

### 两级筛选的第三批独立对照

在预留 seed 5701–5750 上，以相同冻结权重、首轮分流、八候选、20→50 节点探测与 1,250 节点首步预算复核三个方案。运行前核对已有 1,950 个归档发牌、两套暂停价值的训练和回顾分区、冻结 checkpoint 的训练和验证分区。

| 方案 | 新 50 局胜局 | 新 50 局展开 | 累计 150 局胜局 | 累计 150 局展开 |
| --- | ---: | ---: | ---: | ---: |
| 现行融合首步 | 38 | 66,765 | 113 | 215,510 |
| 两档冻结 | 39 | 65,149 | 115 | 212,776 |
| 仅 20 节点档用学习估值 | 38 | 66,050 | 115 | 213,284 |

新批六局触发首步分支。5719 的可解候选 13 未进任一方案的前两名。5734 的八候选内有四个可解首步，两档冻结让 9、22 晋级，并选中 9，在 1,080 节点上限内解出。学习首档晋级 29、23，两步均未解。累计十六个触发分支中，两种两级方案各在三局将可解候选送进第二档，并各解出这三局。相对现行融合首步，两档冻结新增 5679、5734，学习首档新增 5616、5679，且两组保留了现行方案的所有胜局。

验证独立重跑了 50 局现行分流、96 次首档探测、24 次第二档搜索、120 个暂停牌面估值、48 次名单覆盖搜索及 12 次最终分支搜索。两轮完整报告与 44 份胜局轨迹逐字节一致，所有胜局通过回放。 [逐局报告](../reports/opening_pause_value_confirmation_5701_5750/comparison.json) · [独立核验](../reports/opening_pause_value_confirmation_5701_5750/verification.json)

两档冻结与学习首档累计胜局数相同，各有一局独有胜路。两档冻结总展开少 508，且只需现有冻结模型，选为下一步的可选求解配置。

~~~powershell
python -B -m benchmarks.confirm_opening_pause_value_holdout --verification reports/opening_pause_value_replication_5651_5700/verification.json --output-dir reports/opening_pause_value_confirmation_5701_5750_reproduction
~~~

### 两档冻结估值的命令行入口

`autoplay.py --fusion-two-stage` 使用融合分流的窗口核验记录。首轮及原队列续搜沿用 3,750 与 5,000 节点上限。首步分支才按归档规则加载两份冻结 checkpoint，筛出最多八个候选并完成 20→50 节点探测。进入第二档的候选和最终选中的候选都继续原探测队列，首步分支合计最多分配 1,250 节点。`--fusion-tail-routed` 继续使用融合第一类代表。

命令行实测逐局匹配 seed 5701–5750 的归档，两档冻结与融合首步分别复现 39、38 份胜局轨迹，均逐字节一致。5734 经两级探测解出，首步分支分配 1,250 节点，所选队列上限 1,080，全程展开 3,559 节点，保存的 102 步按首步后牌面重跑。5701 首轮解出，5704 沿原队列解出，均用 `python -S` 验证无需加载模型。5713 的原队列和 5717 的首步分支达到预算上限时，命令按现有约定返回 0 并保留已有输出。

实测旧入口 4965、4809 的胜局原样复现，4992 耗尽预算时未生成轨迹。新入口核对七个输入的同路径及硬链接保护。首步筛选代码由命令行和基准共用，5551–5600 与 5701–5750 的报告及 95 份胜局轨迹均逐字节复跑。 [验收与归档](../reports/fusion_two_stage_cli/verification.json)

~~~powershell
python autoplay.py --seed 5734 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --save-trace traces/seed_005734_two_stage.json
python replay.py traces/seed_005734_two_stage.json --reproduce-search --check-search-counts
~~~

### 两个融合命令的独立 50 局对照

在预留 seed 5751–5800 上，逐局分别运行 `autoplay.py --fusion-tail-routed` 和 `autoplay.py --fusion-two-stage`，共 100 次独立进程调用。运行前核对与 2,000 个既有归档发牌、冻结 checkpoint 的训练与验证、两组价值输出的训练与回顾分区的隔离。两入口使用同一份窗口核验和相同的 5,000 节点总上限。

| 方案 | 新 50 局胜局 | 新 50 局展开 | 累计 200 局胜局 | 累计 200 局展开 |
| --- | ---: | ---: | ---: | ---: |
| 现行融合首步 | 39 | 72,007 | 152 | 287,517 |
| 两档冻结 | 39 | 70,457 | 154 | 283,233 |

新批七局进入首步分支，两档冻结独有 5764，现行融合独有 5763。5764 的两档冻结晋级坐标 9、21，选择 9 后在 1,080 节点内解出。5763 的名单里坐标 3、14 都能在 1,080 节点内解出，首档晋级的是 25、31。现行融合选坐标 15，在 1,250 节点内解出。累计 200 局中，两档冻结新增 5679、5734、5764，少解 5763，合计少展开 4,284 个节点。

两个命令共 78 次胜局均按原走法和节点计数重放，内容相同的轨迹共用一份归档。完整复跑的报告和 40 份独立轨迹逐字节一致。独立重算新批与累计胜负，并从全新搜索复核七个触发局的候选晋级、所选首步和节点计数。下一步把两档冻结作为桌面可选策略，与现行融合首步并列提供。 [逐局报告](../reports/fusion_two_stage_cli_holdout_5751_5800/comparison.json) · [独立核验](../reports/fusion_two_stage_cli_holdout_5751_5800/verification.json)

~~~powershell
python -B -m benchmarks.compare_fusion_two_stage_cli_holdout --verification reports/opening_pause_value_confirmation_5701_5750/verification.json --window-verification reports/opening_tail_window_holdout_4951_5000/verification.json --output-dir reports/fusion_two_stage_cli_holdout_5751_5800_reproduction
~~~

### 两档冻结估值的桌面入口

用 `gui.py --fusion-tail-routed` 指定同一份窗口核验，初始牌面可选「融合分流求解」或「两级筛选」。两级筛选复用命令行的分流和两级搜索，首步分支才加载冻结权重。分支状态显示总分配预算，播放信息和保存的 trace 使用所选队列上限。

真实 Tk 窗口中，两级筛选在 5751 首轮解出、5771 沿原队列解出，并在 5764 用 1,250 节点分配、1,080 节点所选队列上限解出。现行融合首步在 5763 解出。四份桌面保存的胜局轨迹与命令行逐字节一致，均重放原走法和节点计数，并通过跳转和单步走到胜局。两个按钮在最小窗口宽度下完整显示，搜索中和已走牌后禁用。

两级筛选在 5763 分支耗尽时，从发牌重搜至 10,000 节点可解出。在 5772 原队列耗尽后，默认重试沿暂停队列继续，到 10,000 节点仍未解出。另一次窗口实测用低牌排序从发牌重搜解出，与同预算的独立搜索一致。分别在首步探测途中停止及换牌，两个后台任务都返回取消，迟到结果未改变当前窗口。 [验收记录](../reports/fusion_two_stage_gui/verification.json)

~~~powershell
python gui.py --seed 5764 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json
python -B -m benchmarks.verify_fusion_two_stage_gui --terminal-verification reports/fusion_two_stage_cli_holdout_5751_5800/verification.json --output-dir reports/fusion_two_stage_gui_reproduction
~~~

### 两级筛选的全首步回查

从 seed 5601–5800 的四批归档提取 23 个实际首步分支。按原发牌枚举 802 个合法首步，每一步分别从新队列以 1,080 和 1,250 节点上限搜索，保持深度 199 和默认排序。对称等价的首步也逐一实跑，因为坐标会影响同分时的搜索顺序。

| 单首步上限 | 找到可解首步的牌局 | 可解首步 | 可解对称类 |
| ---: | ---: | ---: | ---: |
| 1,080 | 11 | 81 | 27 |
| 1,250 | 11 | 115 | 38 |

两档预算覆盖的是同样 11 局。两级筛选解出 4 局。其余 7 局中，5660 的可解首步均在八候选之外，5616、5675、5719、5763、5785 的名单内胜步未进第二档，5794 的胜步 21 已晋级但最终选中了 16。另有 12 局的所有合法首步在 1,250 节点内均未解出。

5763 的现行融合首步 15 在 1,250 节点内解出，在 1,080 节点内耗尽。八候选里的 3、14 均可在 1,080 节点内解出，首档却晋级了 25、31。这局既有原融合胜步的预算差，也有较低预算下的晋级机会。

独立复核从每个首步的 1,080 节点暂停队列续到 1,250，匹配 1,604 个搜索结果。另用全新搜索复核 23 次首轮、184 次首档探测、46 次第二档搜索及最终选择。完整复跑的报告和 196 份胜局轨迹逐字节一致。首档晋级是本次最常见的损失点，下一步固定名单和搜索预算，对比冻结首档、现有学习首档及两者的等权名次融合。 [逐局报告](../reports/fusion_two_stage_successors_5601_5800/successors.json) · [独立核验](../reports/fusion_two_stage_successors_5601_5800/verification.json)

~~~powershell
python -B -m benchmarks.analyze_fusion_two_stage_successors --verification reports/fusion_two_stage_cli_holdout_5751_5800/verification.json --output-dir reports/fusion_two_stage_successors_5601_5800_reproduction
~~~

### 三种首档排序的归档对照

在全首步回查覆盖的 23 局上，使用已按发牌拆分拟合与回顾的 20 节点学习估值。固定八候选、两个晋级位、50 节点档冻结估值和 1,250 节点总分配，三种方案都实跑原队列续搜。等权融合将两种估值按同局降序各排一次，取名次之和最小的候选，同分沿用原探测顺序。

| 20 节点档排序 | 有可解首步晋级的牌局 | 晋级的可解首步 | 解出牌局 | 分支展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结估值 | 5 | 7 | 4 | 15,280 |
| 学习估值 | 5 | 6 | 5 | 15,195 |
| 等权名次融合 | 5 | 6 | 4 | 15,080 |

10 局的八候选内有可解首步。学习首档补回 5616 和 5785，少解 5734。等权融合补回 5785，也少解 5734。5734 在冻结方案中晋级的 9、22 均可解，冻结第二档选中 9。学习首档未晋级可解候选，等权融合让 9 晋级，但冻结第二档最终选择了 23。对 5763，三种首档排序都未晋级任何 1,080 节点内的可解首步。

按预先固定的顺序，优先比较解出局数，其次比较丢掉的冻结胜局、可解首步晋级的局数和分支展开。学习首档进入下一轮独立验证。这个选择依据归档回顾，预留 seed 5801–5850 未使用。独立复算 184 次首档、138 次第二档和 69 次最终分支，13 次胜局均重放并引用既有轨迹。两次报告逐字节一致。 [逐局报告](../reports/opening_first_probe_rankings_5601_5800/comparison.json) · [独立核验](../reports/opening_first_probe_rankings_5601_5800/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_first_probe_rankings --verification reports/fusion_two_stage_successors_5601_5800/verification.json --output-dir reports/opening_first_probe_rankings_5601_5800_reproduction
~~~

### 学习首档的独立 50 局验证

在预留 seed 5801–5850 上，用回顾时预先锁定的学习首档与现行融合首步、两档冻结配对。运行前核对与 2,050 个历史发牌、冻结权重的训练验证和校准分区、两套暂停估值的训练和回顾分区的隔离。八候选、两个晋级位、50 节点档冻结估值及 1,250 节点首步预算沿用此前配置。

| 方案 | 50 局解出 | 首步分支解出 | 晋级覆盖 | 总展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 现行融合首步 | 34 | 1 | — | 94,351 |
| 两档冻结 | 35 | 2 | 3 局 | 92,430 |
| 仅 20 节点档学习 | 34 | 1 | 1 局 | 92,575 |

12 局触发首步分支，其中 5812、5813、5844 的八候选内有可解首步。两档冻结让这三局的胜步都晋级，学习首档只在 5813 晋级。5812 的胜步 31 由两档冻结选中，整批独有。5844 的胜步 11 在冻结方案中晋级，两种方案最后都选中 9。学习首档与融合首步解出的发牌相同，少展开 1,776 个节点。两级筛选的现有入口继续采用两档冻结。

已独立核对 50 局分流、192 次首档探测、48 次第二档搜索、96 次候选搜索及 24 次最终分支。报告和 42 份胜局轨迹逐字节复现，所有胜局均通过回放。 [逐局报告](../reports/opening_first_probe_holdout_5801_5850/comparison.json) · [独立核验](../reports/opening_first_probe_holdout_5801_5850/verification.json)

~~~powershell
python -B -m benchmarks.validate_opening_first_probe_holdout --verification reports/opening_first_probe_rankings_5601_5800/verification.json --output-dir reports/opening_first_probe_holdout_5801_5850_reproduction
~~~

### 首档暂停队列的多牌面估值

回放 seed 5601–5850 的 35 个实际首步触发局。固定八候选、两个晋级位、50 节点档冻结估值和 1,250 节点首步上限。首档按原队列顺序取最多 1、3 或 5 个不同牌面，对冻结分数取平均。暂停在展开前时活动牌面排第一，展开途中从堆首取，堆空时使用尚未处理完的活动牌面。各候选按完整牌面去重，整档合并为一个评分批次。

| 首档估值 | 有胜步晋级的牌局 | 解出牌局 | 分支展开 | 首档估值牌面数 |
| --- | ---: | ---: | ---: | ---: |
| 单个暂停牌面 | 8 | **6** | **23,855** | 280 |
| 前 3 个牌面的均值 | 7 | 5 | 24,480 | 840 |
| 前 5 个牌面的均值 | **9** | 5 | 23,952 | 1,400 |

13 局的八候选内有可解首步。前 3 个均值丢掉 5764。前 5 个均值补回 5785，丢掉 5764 和 5812。两种均值都让 5719 的胜步 13 晋级，第二档均选中 33。前 5 个均值还让 5763 的胜步 3 晋级，最终选择了在 1,080 节点内未解出的 15。现有首档继续使用单个暂停牌面。三组第二档各对 70 个牌面估值。

独立复算 280 次首档探测、210 次第二档探测和 105 次最终分支，核对取样、评分、胜步晋级和实际展开。两次报告逐字节一致，现有命令行的两种策略各复现一条归档胜路。预留 seed 5851–5900 未使用。 [逐局报告](../reports/opening_queue_mean_5601_5850/comparison.json) · [独立核验](../reports/opening_queue_mean_5601_5850/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_queue_mean --verification reports/opening_first_probe_holdout_5801_5850/verification.json --output-dir reports/opening_queue_mean_5601_5850_reproduction
~~~

### 第二档暂停队列的多牌面估值

沿用 35 个归档触发局和原首档单牌面估值。逐局固定八候选及两条晋级队列，仅在 50 节点暂停处按原队列顺序对前 1、3 或 5 个不同牌面取冻结均值。三种方案共用 1,250 节点首步预算，最终所选队列的累计上限均为 1,080。

| 50 节点档估值 | 解出牌局 | 分支展开 | 第二档估值牌面数 |
| --- | ---: | ---: | ---: |
| 单个暂停牌面 | **6** | 23,855 | **70** |
| 前 3 个牌面的均值 | **6** | **23,656** | 210 |
| 前 5 个牌面的均值 | 4 | 24,665 | 350 |

三种方案固定了同样 8 局的胜步晋级覆盖。两种均值都在 5844 选择可解首步 11，单牌面选择 9。5812 的胜步 31 由单牌面选中，两种均值都改选 1。前 5 个均值另少解 5679 和 5764。5794 的胜步 21 在三种方案下均已晋级，最终都选了 16。现有入口继续使用单牌面。

独立复核了 280 次首档探测、210 次第二档探测、105 次最终分支及胜局重放。实验报告逐字节复跑一致，原 20 节点档报告也原样复现。预留 seed 5851–5900 未使用。下一步在同样的总预算下，对比把两条晋级队列分别续到 100 或 150 节点后再选，检查更长的探测能否改善最终选择，并量化因此少分给最终队列的预算。 [逐局报告](../reports/opening_second_queue_mean_5601_5850/comparison.json) · [独立核验](../reports/opening_second_queue_mean_5601_5850/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_queue_mean --stage 50 --verification reports/opening_first_probe_holdout_5801_5850/verification.json --output-dir reports/opening_second_queue_mean_5601_5850_reproduction
~~~

### 晋级队列的续探测预算

沿用 seed 5601–5850 的 35 个实际触发局，固定 20 节点首档、八候选、两个晋级位和单牌面冻结估值。两条晋级队列分别继续原搜索到累计 50、100 或 150 节点，随后把剩余预算分给估值较高的队列。首步总预算为 1,250 节点。每种方案都另从新队列搜索两条晋级首步，核对在该方案最终上限内各自能否解出。

| 每条晋级队列探测到 | 所选队列累计上限 | 至少一条晋级队列在上限内可解 | 实际解出 | 分支展开 |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 1,080 | 8 局 | **6** | **23,855** |
| 100 | 1,030 | 7 局 | 2 | 24,651 |
| 150 | 980 | 5 局 | 2 | 23,961 |

两种延长方案均补回 5844，各少解 5 个原有胜局。以 1,080 节点下至少有一条晋级队列可解的 8 局为范围，100 节点档有 5 局在 1,030 上限内仍有胜步却选了另一条，另有 1 局在缩减的上限内已无胜步。150 节点档对应为 3 局和 3 局。5794 的晋级首步 21 在 980 节点内仍可解，三种方案都选了 16。5813 在 1,080 上限内由首步 20 解出，两种较低上限内的晋级队列均未解出。现有命令行和桌面继续在 50 节点处选择。

独立复核 105 次两级搜索、210 次晋级队列的固定上限搜索和 10 次胜局重放。完整报告与 4 份新增胜局轨迹逐字节复跑一致。下一步用预留的 5851–5900 在两个实际命令行入口上验证现行配置。 [逐局报告](../reports/opening_finalist_budgets_5601_5850/comparison.json) · [独立核验](../reports/opening_finalist_budgets_5601_5850/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_finalist_budgets --verification reports/opening_second_queue_mean_5601_5850/verification.json --output-dir reports/opening_finalist_budgets_5601_5850_reproduction
~~~

### 两个融合命令的独立复测

在预留 seed 5851–5900 上，逐局分别调用 `autoplay.py --fusion-tail-routed` 和 `autoplay.py --fusion-two-stage`。流程固定 20→50 节点探测、单牌面估值、现有入口使用的两份权重和 5,000 节点总上限。运行前核对与 2,100 个历史发牌、训练、回顾和校准分区的隔离。

| 方案 | 新 50 局胜局 | 新 50 局展开 | 累计 300 局胜局 | 累计 300 局展开 |
| --- | ---: | ---: | ---: | ---: |
| 现行融合首步 | 39 | 66,460 | 225 | 448,328 |
| 两档冻结 | 39 | 65,738 | 228 | 441,401 |

新批 8 局进入首步分支，两个命令只有 5887 解出，且使用同一首步。两档冻结在新批少展开 722 个节点。累计数字按发牌合并先前直接搜索对照和两批实际命令行配对，同一发牌只计一次。累计 43 局进入首步分支，两档冻结独有 5679、5734、5764、5812，现行融合首步独有 5763。

100 次独立进程调用的 78 次胜局均按原走法和节点计数重放，报告和 40 份独立轨迹逐字节复现。从六批原始记录独立重算 300 局汇总，并复核新批八个触发局的晋级与选择。当前两个入口继续并列提供。 [逐局报告](../reports/fusion_two_stage_cli_holdout_5851_5900/comparison.json) · [独立核验](../reports/fusion_two_stage_cli_holdout_5851_5900/verification.json)

~~~powershell
python -B -m benchmarks.replicate_fusion_two_stage_cli_holdout --verification reports/opening_finalist_budgets_5601_5850/verification.json --output-dir reports/fusion_two_stage_cli_holdout_5851_5900_reproduction
~~~

### 扩充暂停估值的发牌标签

从 seed 5601–5900 的六批配对档案提取 43 个实际触发首步分支的发牌。固定八候选，记录各原队列在 20、50 节点时的暂停牌面、冻结估值、展开和生成计数，并用同一队列续到 1,080 节点的实际胜负作为两份牌面的共同标签。

| 用途 | 发牌范围 | 触发局 | 候选 | 可解候选 | 同时有正反候选的局 | 同局正反候选对 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 新增训练 | 5601–5800 | 23 | 184 | 18 | 10 | 104 |
| 历史回顾 | 5801–5900 | 20 | 160 | 9 | 4 | 45 |

扩充集共记录 344 条候选队列、688 份暂停牌面。正反候选对按同一发牌的可解候选与未解候选的组合计数。新增训练组与原 38 个训练发牌并用时，训练来源可覆盖 61 局，其中 14 局同时提供正反候选。历史回顾组独立保存，5901–5950 预留作下一模型的独立验证。

独立实跑两个暂停预算和 1,080 节点目标，逐条核对牌面、冻结估值、搜索计数和 27 份胜局轨迹。既有训练读取器已逐组重算冻结估值。新旧清单、两份分区数据和胜局轨迹均逐字节复现。 [分区清单](../reports/opening_pause_budget_extension_5601_5900/manifest.json) · [独立核验](../reports/opening_pause_budget_extension_5601_5900/verification.json)

~~~powershell
python -B -m benchmarks.build_opening_pause_budget_extension --verification reports/fusion_two_stage_cli_holdout_5851_5900/verification.json --output-dir reports/opening_pause_budget_extension_5601_5900_reproduction
~~~

### 扩充训练后的首档读出

合并原有 38 个训练发牌和新增 23 个训练发牌。冻结状态编码器及原有输出，只拟合 20 节点估值读出；50 节点档始终用冻结估值。四折按发牌分组，每折有 16、15、15、15 个验证发牌，其中同时含可解与未解候选的发牌分别有 4、4、3、3 个。按折外实跑胜局数、晋级覆盖依序选择训练目标。

| 61 局折外对照 | 解出牌局 | 有可解首步晋级的牌局 | 分支展开 |
| --- | ---: | ---: | ---: |
| 冻结首档 | 6 | 8 | 41,698 |
| 平衡二分类 | **8** | **10** | 42,470 |
| 同局成对排序 | 6 | 9 | 42,925 |

在全部 61 个训练发牌上重拟合平衡二分类，并写出冻结读出，再读取 20 个历史回顾发牌。历史回顾中，冻结首档解出 5812、5813、5887，旧学习首档仅解出 5813，扩充训练首档解出 5813、5887。扩充训练在 5887 改用首步 9 解出，冻结首档使用首步 25；5812 的可解首步 31 仍在首档被漏掉。现有命令行和桌面继续使用冻结首档。

独立核对九次拟合的发牌列表、243 次所选分支以及 26 次胜局重放。监测回顾数据读取时，确认读出已经写出。两次报告和读出均逐字节一致。seed 5901–5950 留作扩充读出的独立配对验证。 [训练与回顾报告](../reports/opening_pause_value_extension_4651_5900/comparison.json) · [独立核验](../reports/opening_pause_value_extension_4651_5900/verification.json)

~~~powershell
python -B -m benchmarks.train_opening_pause_budget_extension --original-label-verification reports/opening_pause_budget_labels_4651_5050/verification.json --extension-verification reports/opening_pause_budget_extension_5601_5900/verification.json --previous-fit-verification reports/opening_pause_value_folds_4651_5050/verification.json --output-dir reports/opening_pause_value_extension_4651_5900_reproduction
~~~

### 扩充首档的独立 50 局验证

在预留发牌 5901–5950 上逐局配对融合首步、两档冻结和扩充训练首档。首档使用上一轮锁定的 20 节点读出，第二档沿用 50 节点冻结估值。沿用 5,000 节点总预算及 1,250 节点首步分支预算，扣除探测开销后的分支覆盖扫描使用 1,080 节点。运行前校验读出及归档摘要，检查新发牌与原读出及扩充读出的训练和回顾、模型训练和验证、校准证据和 2,150 个历史评估发牌的隔离。

| 方法 | 解出牌局 | 触发后解出 | 胜步晋级前二 | 总展开 |
| --- | ---: | ---: | ---: | ---: |
| 融合首步 | 34 | 0 | — | 77,633 |
| 两档冻结 | 34 | 0 | 0 | 76,416 |
| 扩充训练首档 | 34 | 0 | 0 | 76,210 |

三种方法解出相同的 34 局。共有 7 局触发首步分支，候选池在 5918 含有可解首步 3，在 5926 含有可解首步 11 和 24，两种两档筛选均未将这些首步晋级。扩充读出比两档冻结少展开 206 个节点，现有命令行和桌面继续使用两档冻结。

全量复跑的报告及 37 份胜局轨迹逐字节一致。独立复查 50 局基线、56 次覆盖搜索、112 次首档、28 次第二档和 14 次所选分支，重放全部 37 份轨迹，并确认 9 种重叠或越界输入均在搜索和写盘前被拒绝。 [逐局报告](../reports/opening_pause_value_extension_holdout_5901_5950/comparison.json) · [独立核验](../reports/opening_pause_value_extension_holdout_5901_5950/verification.json)

~~~powershell
python -B -m benchmarks.validate_opening_pause_extension_holdout --verification reports/opening_pause_value_extension_4651_5900/verification.json --output-dir reports/opening_pause_value_extension_holdout_5901_5950_reproduction
~~~

### 扩充首档独立验证的全首步回查

取 5901–5950 独立对照中触发模型分支的 7 局。每局搜索所有合法首步坐标，保留对称类编号，分别使用扣除两档探测开销后剩余的 1,080 节点和未扣除开销的 1,250 节点。复现两种筛选的首档估值、晋级次序和最终选择，用全量扫描重新核对候选池覆盖。

| 分支节点上限 | 可解发牌 | 可解首步坐标 | 可解对称类 | 八候选内有胜步的发牌 |
| ---: | --- | ---: | ---: | --- |
| 1,080 | 5918、5926 | 20 | 5 | 5918、5926 |
| 1,250 | 5918、5926 | 24 | 6 | 5918、5926 |

5918 在 1,250 节点时多出 4 个可解坐标，其中首步 11 在候选池内。扣除探测成本后，首步 3 仍能解出，两种估值都将它排在第三。5926 的胜步 11、24 在两档预算内都可解。两档冻结分别排第五、第三，扩充首档分别排第三、第四。其余 5 局在 1,250 节点内无可解首步。这批漏解中，没有整局胜步都在候选池之外或只在扣除探测成本前可解的情况。

独立复算 240 个合法坐标的 480 次固定预算搜索、56 个归档候选和 112 个首档名次，并重放 44 份胜局轨迹。复跑报告与全部轨迹逐字节一致。下一轮在 5601–5950 的 50 个历史触发局上对照两个与三个晋级位，并逐局核对胜步晋级、最终选择以及每条队列可用预算。5951–6000 预留独立验证。 [逐局回查](../reports/opening_pause_value_extension_successors_5901_5950/successors.json) · [独立核验](../reports/opening_pause_value_extension_successors_5901_5950/verification.json)

~~~powershell
python -B -m benchmarks.analyze_opening_pause_extension_successors --verification reports/opening_pause_value_extension_holdout_5901_5950/verification.json --output-dir reports/opening_pause_value_extension_successors_5901_5950_reproduction
~~~

### 两个与三个晋级位的固定预算对照

从 5601–5950 的已核验归档取 50 个首步触发局。固定八候选、20 节点首档、50 节点第二档、两档冻结估值及 1,250 节点分支总预算。每增加一个晋级位需多花 30 节点把该队列由 20 探到 50，所选分支的累计上限由 1,080 降为 1,050。另从新队列搜索每个候选，逐局核对两档最终上限内的可解坐标。

| 晋级位 | 所选分支上限 | 候选池有胜步的局数 | 胜步晋级的局数 | 实际解出 | 分支展开 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1,080 | 16 | 9 | 7 | 34,313 |
| 3 | 1,050 | 15 | 13 | 5 | 33,745 |

三晋级没有新增胜局。5734 两方案均选择首步 9，该首步在 1,050 节点内未解出，晋级的首步 22 仍可解。5764 改选首步 29，晋级的原胜步 9 在 1,050 节点内仍可解。5918、5926 晋级的胜步分别为 3、24，两局在最终评分后分别选了 13、14。5763 的八候选在 1,050 上限内失去唯一胜步。命令行和桌面继续使用两个晋级位。

独立复算 800 次固定上限搜索、400 次首档、250 次第二档和 100 个最终选择。报告及 12 份胜局轨迹逐字节复现，全部轨迹均重放。集中维护复跑前两项归档及本次对照，核对和清理三份报告及 93 份轨迹副本。预留的 5951–6000 未使用。 [逐局对照](../reports/opening_finalist_counts_5601_5950/comparison.json) · [独立核验](../reports/opening_finalist_counts_5601_5950/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_finalist_counts --verification reports/opening_pause_value_extension_successors_5901_5950/verification.json --output-dir reports/opening_finalist_counts_5601_5950_reproduction
~~~

### 固定晋级名单的最终评分对照

沿用 5601–5950 中的 50 个历史触发局。固定 20 节点评分产生的晋级名单，各晋级队列仍探测到 50 节点，再用 50 节点分数、20 节点分数或两者算术均值选择要继续的队列。同分按原八候选顺序排序。两晋级时最终分支上限为 1,080，三晋级时为 1,050。

| 晋级位 | 最终评分 | 解出 | 相对本组 50 节点评分新增 | 相对本组 50 节点评分损失 | 分支展开 |
| ---: | --- | ---: | --- | --- | ---: |
| 2 | 50 节点 | 7 | — | — | 34,313 |
| 2 | 20 节点 | 6 | 5844 | 5679、5812 | 33,605 |
| 2 | 两者均值 | 6 | — | 5812 | 33,930 |
| 3 | 50 节点 | 5 | — | — | 33,745 |
| 3 | 20 节点 | 5 | 5764、5844 | 5679、5812 | 32,796 |
| 3 | 两者均值 | 4 | — | 5812 | 33,277 |

三晋级的 5918、5926 在三种规则下都选到了未解队列。20 节点评分在三晋级时让 5764 选回胜步 9，两晋级下三种规则都选中该胜步。两晋级共有 9 局的晋级范围内有胜步，其中 7 局同时含胜负候选。三晋级共有 13 局同时含胜负候选。命令行和桌面继续使用两晋级和 50 节点评分。

独立复算 400 次首档、250 次第二档和 300 次最终分支，核对全部分数、排序和展开量。两档晋级位的 100 个 50 节点基线结果均吻合归档。报告和 33 份胜局轨迹逐字节复现，全部轨迹均通过重放。5951–6000 继续预留独立验证。 [逐局结果](../reports/opening_finalist_scores_5601_5950/comparison.json) · [独立核验](../reports/opening_finalist_scores_5601_5950/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_finalist_scores --verification reports/opening_finalist_counts_5601_5950/verification.json --output-dir reports/opening_finalist_scores_5601_5950_reproduction
~~~

### 最终选择的四折成对训练

在同一批 50 个历史触发局中，固定冻结首档产生的晋级名单。重跑各晋级队列到 50 节点，提取所用暂停牌面。两晋级以 1,080 节点下的结果为标签，三晋级用 1,050 节点下的结果。冻结共享编码器，从原状态价值头初始化线性读出，每个配置分别训练 40 轮。只对同一发牌的胜负候选计排序损失，并对含有胜负对的发牌等权。

两个配置共用按发牌分组的四折，验证发牌数为 13、13、12、12。两晋级在四个验证折中分别有 2、2、2、1 个发牌提供同局胜负对，三晋级分别为 4、3、3、3 个。每次折外评分都用该折训练发牌拟合的权重，并实际续搜所选队列。

| 晋级位 | 胜负混合发牌 | 同局胜负对 | 冻结评分解出 | 成对读出折外解出 | 成对读出新增 | 成对读出损失 |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2 | 7 | 7 | 7 | 4 | — | 5679、5812、5813 |
| 3 | 13 | 26 | 5 | 2 | 5616、5844 | 5641、5679、5812、5813、5887 |

两晋级的冻结和成对读出分别展开 34,313 和 33,974 个节点，三晋级对应 33,745 和 34,674。成对读出在三晋级仍未选中 5918、5926 的胜步。两组全量重拟合的权重已作为实验产物归档，命令行与桌面继续使用两晋级和冻结评分。

独立复算 400 次首档、250 个晋级暂停牌面及其固定预算标签、10 次拟合和 200 个最终选择，重放 12 份已有基线轨迹及 6 份新轨迹。两次报告、权重和新增轨迹逐字节一致。5951–6000 未参与拟合或折外选择，留作现行两个终端入口的独立复测。 [四折报告](../reports/opening_finalist_readouts_5601_5950/comparison.json) · [独立核验](../reports/opening_finalist_readouts_5601_5950/verification.json)

~~~powershell
python -B -m benchmarks.train_opening_finalist_readouts --verification reports/opening_finalist_scores_5601_5950/verification.json --output-dir reports/opening_finalist_readouts_5601_5950_reproduction
~~~

### 两个融合命令的独立复测与 400 局汇总

用 `autoplay.py` 的 `--fusion-tail-routed` 和 `--fusion-two-stage` 逐局运行预留的 5951–6000。搜索前核对 2,200 个历史发牌，以及旧读出、扩充读出和最终选择读出的拟合、回顾及冻结模型校准证据。结合已核验的 5601–5950 归档，按发牌合并为 400 局配对汇总。

| 范围 | 融合首步解出 | 两档冻结解出 | 融合首步总展开 | 两档冻结总展开 |
| --- | ---: | ---: | ---: | ---: |
| 独立 50 局 | 38 | 37 | 78,808 | 78,484 |
| 累计 400 局 | 297 | 299 | 604,769 | 596,301 |

独立批次共有 34 局在首轮结束，9 局续搜原队列，7 局触发模型分支。唯一的胜负差异是 5976。两种命令选择同一首步，融合首步在 1,250 节点上限内解出并生成 1,156 个节点，两级筛选在扣除探测开销后的 1,080 上限用尽。累计 400 局中，融合首步独有 5763、5976，两档冻结独有 5679、5734、5764、5812。两档冻结累计少展开 8,468 个节点。

独立复跑 50 次首轮、7 个模型分支及两个命令的 100 个输出。75 条胜局引用全部通过精确重放，对应 38 份不同轨迹。报告和全部轨迹逐字节复现，10 个重叠或越界发牌均在搜索和写盘前被拒绝。集中维护核对并清理三份临时报告、一份读出和 77 份轨迹副本。 [逐局与累计报告](../reports/fusion_two_stage_cli_holdout_5951_6000/comparison.json) · [独立核验](../reports/fusion_two_stage_cli_holdout_5951_6000/verification.json)

~~~powershell
python -B -m benchmarks.confirm_fusion_two_stage_cli_holdout --verification reports/opening_finalist_readouts_5601_5950/verification.json --output-dir reports/fusion_two_stage_cli_holdout_5951_6000_reproduction
~~~

### 缩短两档探测的固定预算对照

取 5601–6000 的 57 个模型分支触发局。三组共用八候选、两晋级、冻结估值和 1,250 节点分支预算。表中的两个探测上限均为累计值。每组对两个晋级首步另做新队列搜索，核对各自在最终上限内能否解出。

| 两档探测上限 | 最终分支上限 | 有可解晋级首步的局数 | 实际解出 | 分支展开 |
| --- | ---: | ---: | ---: | ---: |
| 20/50 | 1,080 | 9 | 7 | 39,608 |
| 15/35 | 1,125 | 12 | 6 | 41,905 |
| 10/30 | 1,160 | 12 | 8 | 41,760 |

三组在 5976 选择同一首步 15。逐节点续搜在 1,156 节点及以下未解出，1,157 节点首次获胜。从新队列在 1,156、1,157、1,158 及 1,250 节点分别核对，胜路与原融合首步轨迹一致。只有 10/30 的最终预算达到该阈值。

10/30 相对 20/50 新增 5616、5785、5844、5976，丢掉 5764、5812、5887，并多展开 2,152 个节点。融合首步独有的两局中补回 5976，现行两档独有的四局中保留 5679、5734。15/35 相对 20/50 新增 5616、5844、5900，丢掉 5679、5812、5813、5887。现有入口继续使用 20/50。

已独立复算 1,368 次首档、342 次第二档、342 次固定上限搜索及 171 个最终选择。报告和 22 份胜局轨迹逐字节复现并精确重放。6001–6050 全程留作独立验证。 [逐局对照](../reports/opening_shorter_probes_5601_6000/comparison.json) · [独立核验](../reports/opening_shorter_probes_5601_6000/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_shorter_probes --verification reports/fusion_two_stage_cli_holdout_5951_6000/verification.json --output-dir reports/opening_shorter_probes_5601_6000_reproduction
~~~

### 短探测的独立 50 局复测

在预留的 6001–6050 逐局配对融合首步、现行 20/50 和候选 10/30。三组共用冻结权重、3,750 节点首轮及相同的分流信号，两个探测方案共用八候选和两个晋级位。总预算上限为 5,000，触发后的分支预算为 1,250。搜索前核对 2,250 个历史评估发牌，以及模型、读出拟合与校准的发牌隔离。

| 方案 | 解出局数 | 触发后解出 | 总展开 |
| --- | ---: | ---: | ---: |
| 融合首步 | 40 | 0 | 56,623 |
| 20/50 | 40 | 0 | 56,065 |
| 10/30 | 40 | 0 | 56,094 |

三种方案解出完全相同的 40 局。6022、6025、6032 触发模型分支。6025 的八候选在两个最终上限内都有可解首步 1 和 20，两种探测均未让它们晋级。其余两个触发局在对应的八候选范围内没有找到可解首步。10/30 比 20/50 多展开 29 个节点，仍作为实验配置，现有入口继续使用 20/50。

独立复算 50 个基线、48 次覆盖搜索、48 次首档、12 次第二档及 6 次最终分支，并精确重放 44 份轨迹。本批报告与全部轨迹逐字节复现。原 5901–5950 归档通过默认探测复跑检查，报告与 37 份轨迹均逐字节一致。 [逐局对照](../reports/opening_shorter_probes_holdout_6001_6050/comparison.json) · [独立核验](../reports/opening_shorter_probes_holdout_6001_6050/verification.json)

~~~powershell
python -B -m benchmarks.validate_opening_shorter_probes_holdout --verification reports/opening_shorter_probes_5601_6000/verification.json --output-dir reports/opening_shorter_probes_holdout_6001_6050_reproduction
~~~

### 短探测两批触发局的全首步回查

取 5951–6050 两批已核验归档的 10 个模型分支触发局。在 1,080、1,160 和 1,250 节点下各搜索全部 340 个合法坐标，记录可解坐标、对称类和八候选覆盖。两种两档探测都重跑并核对原有晋级与选择。

| 首步上限 | 有可解首步的发牌 | 可解坐标 | 可解对称类 | 八候选保留了可解坐标的发牌 |
| ---: | --- | ---: | ---: | --- |
| 1,080 | 5951、6025 | 13 | 4 | 5951、6025 |
| 1,160 | 5951、5976、6025 | 14 | 5 | 5951、5976、6025 |
| 1,250 | 5951、5976、5987、6025 | 17 | 6 | 5951、5976、6025 |

5951 与 6025 在两种实际预算下都已有候选胜步。5951 最靠前的胜步在 20/50 中排第五，在 10/30 中排第四。6025 的胜步 1 和 20 分占第三、第四，两种探测的顺序互换。两局都在晋级时漏解。5976 的首步 15 需要 1,157 节点，10/30 提供了足够预算。5987 的胜步 29、30、31 只在 1,250 节点内可解，八候选保留了同一对称类中的未解坐标 28。其余 6 局在 1,250 节点内无可解首步。

独立复算全部 1,020 次固定预算搜索及 20 个晋级方案，精确重放 44 份胜局轨迹。报告和全部轨迹逐字节复现。集中维护核对并清理三份临时报告和 110 份轨迹副本。6051–6100 继续留作独立验证。 [全首步报告](../reports/opening_shorter_probe_successors_5951_6050/successors.json) · [独立核验](../reports/opening_shorter_probe_successors_5951_6050/verification.json)

~~~powershell
python -B -m benchmarks.analyze_opening_shorter_probe_successors --verification reports/opening_shorter_probes_holdout_6001_6050/verification.json --output-dir reports/opening_shorter_probe_successors_5951_6050_reproduction
~~~

### 首档冻结评分与队首优先级

取 5601–6050 的 60 个模型分支触发局。固定八候选、20/50 探测、两晋级、第二档冻结评分及 1,250 节点总分支预算。比较按首档冻结分数取前二、按求解器暂停节点的优先级元组取前二，以及冻结分数第一加剩余候选中优先级最高的一条。同分沿用候选池原顺序。三组最终分支上限均为 1,080。

| 首档规则 | 有胜步晋级的局数 | 解出局数 | 分支展开 |
| --- | ---: | ---: | ---: |
| 冻结评分前二 | 9 | 7 | 42,127 |
| 队首优先级前二 | 5 | 2 | 46,994 |
| 冻结评分第一加队首优先级 | 7 | 4 | 43,466 |

18 局的候选池内有预算足够的胜步。队首优先级在 5951 晋级了胜步 3，第二档最终选了 17。该规则补回 5926，丢掉冻结方案解出的 6 局。混合规则让 5675 的胜步晋级，最终没有新增胜局，丢掉 5679、5764、5812。6025 的胜步在三组中均未晋级。现有入口继续使用冻结评分晋级。

独立复算 480 次首档、360 次第二档、480 次固定预算搜索与 180 个最终选择，核对 60 个冻结基线结果。报告与全部 13 份胜局轨迹逐字节复现并精确重放。6051–6100 留作后续独立验证。 [逐局对照](../reports/opening_promotion_priorities_5601_6050/comparison.json) · [独立核验](../reports/opening_promotion_priorities_5601_6050/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_promotion_priorities --verification reports/opening_shorter_probe_successors_5951_6050/verification.json --output-dir reports/opening_promotion_priorities_5601_6050_reproduction
~~~

### 桌面会话复用冻结模型

同一份 `FusionRouting` 在首次进入模型分支时加载两份冻结权重，两份都核对并加载成功后才保存模型。之后每次模型分支仍重新计算权重摘要，动作评分器及其特征缓存按求解新建。首轮和原队列续搜无需初始化 PyTorch。测试覆盖同一会话并发首用、不同会话隔离、首次失败后重试、热缓存后权重内容变化，以及取消时不启动新加载。

在真实 Tk 窗口运行两个融合按钮，覆盖首轮、原队列续搜、单首步分支及两阶段分支。保存的 4 份胜路与终端归档逐字节一致，并独立重放核对计数。另验证失败后重试以及停止、换牌取消时的窗口状态。两次桌面核验报告逐字节一致，639 项测试全部通过。 [桌面核验](../reports/fusion_session_model_cache/desktop/verification.json)

六轮计时使用 5763、5764 的实际模型分支和两个桌面入口，每轮每种模式新建一个会话，依次做四次求解。两组交替先行，并轮换四次求解的顺序。用旧版每次加载作为对照，计时范围为后台求解入口，排除启动 Tk、播放和保存轨迹。两组共核对 48 次结果。

| 本机实测 | 每次重新加载 | 同会话复用 |
| --- | ---: | ---: |
| 24 次求解的 checkpoint 反序列化 | 48 | 12 |
| 18 次重复求解的 checkpoint 反序列化 | 36 | 0 |
| 重复求解的模型准备中位墙钟 | 2.66 毫秒 | 1.53 毫秒 |

对每轮的重复求解先配对作差，再取中位数。模型准备少约 1.14 毫秒，后台求解整体少约 3.25 毫秒。 [计时明细](../reports/fusion_session_model_cache/timing.json) · [独立核对](../reports/fusion_session_model_cache/verification.json)

~~~powershell
python -B -m benchmarks.time_fusion_session_model_cache --terminal-verification reports/fusion_two_stage_cli_holdout_5751_5800/verification.json --output reports/fusion_session_model_cache_reproduction/timing.json
python -B -m benchmarks.verify_fusion_two_stage_gui --terminal-verification reports/fusion_two_stage_cli_holdout_5751_5800/verification.json --output-dir reports/fusion_session_model_cache_reproduction/desktop
~~~

### 固定首步的搜索排序对照

沿用 5601–6050 的 60 个模型分支触发局。分别锁定融合首步及现行两级筛选选出的实际坐标，重跑同一坐标下的默认排序和低牌压埋优先。在各组内保持深度、对称去重和节点上限一致。两级筛选组沿用原晋级与最终选择，表中分支展开只统计所选队列，逐局报告同时保留首轮与原探测开销。

| 固定首步来源 | 上限 | 默认排序解出 | 低牌压埋优先解出 | 默认分支展开 | 低牌压埋优先分支展开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 融合首步 | 1,250 | 5 | 4 | 51,153 | 46,892 |
| 两级筛选 | 1,080 | 7 | 0 | 40,922 | 42,938 |

融合首步用低牌压埋优先新增 5660、5764、5918，丢掉 5641、5763、5887、5976，两种排序都解出 5813。两级筛选原有 7 个胜局在切换所选队列的排序后全部丢失。两个首选入口继续使用默认排序。已知历史上两级筛选失败后，按同一个融合首步重试，默认排序和低牌压埋优先各能补回 2 局，发牌互不重叠。该发现将用预留新发牌核验。

独立复算 60 次首轮和 240 次固定首步搜索，核对 120 个归档默认结果，并精确重放 16 份胜局轨迹。报告与轨迹逐字节复现。集中维护重跑首档晋级对照及桌面核验，复算既有桌面计时，清理三份临时报告及 29 份轨迹副本。 [逐局搜索对照](../reports/selected_opening_priorities_5601_6050/comparison.json) · [独立核验](../reports/selected_opening_priorities_5601_6050/verification.json)

~~~powershell
python -B -m benchmarks.compare_selected_opening_search_priorities --verification reports/opening_promotion_priorities_5601_6050/verification.json --output-dir reports/selected_opening_priorities_5601_6050_reproduction
~~~

### 两级筛选失败后的首步重试

在预留 6051–6100 原样执行 `autoplay.py --fusion-two-stage`，首轮和现有分支流程共用 5,000 节点总上限。仅在模型分支未解时，在同一个冻结融合首步下从新队列运行默认与低牌压埋优先重试。每条重试单独使用额外 1,250 节点，深度 199 并启用对称去重。发牌在运行前与 2,300 个历史评估发牌、模型训练及验证、读出拟合及回顾、校准证据核对隔离。

| 方案 | 解出局数 | 新增胜局 | 额外展开 | 总展开 |
| --- | ---: | ---: | ---: | ---: |
| 现行两级筛选 | 42 | — | 0 | 58,938 |
| 默认排序重试 | 42 | 0 | 4,869 | 63,807 |
| 低牌压埋优先重试 | 42 | 0 | 3,840 | 62,778 |

本批有 39 局在首轮结束，6 局续搜原队列，5 局转入模型分支。6058、6062、6072、6074、6098 符合重试条件，两种排序均未解出。历史 60 个触发局中有 53 局符合相同条件，默认重试补回 5763、5976，低牌压埋优先补回 5660、5918。历史结果和独立批次分别统计。现有公开重试选项继续沿用原配置。

50 个终端基线和 10 次重试全部独立复算，42 份胜局轨迹均精确重放。完整报告与轨迹逐字节复现，10 个重叠或越界发牌均在搜索和写盘前被拒绝。 [逐局报告](../reports/selected_opening_retry_holdout_6051_6100/comparison.json) · [独立核验](../reports/selected_opening_retry_holdout_6051_6100/verification.json)

~~~powershell
python -B -m benchmarks.validate_selected_opening_retry_priorities --verification reports/selected_opening_priorities_5601_6050/verification.json --output-dir reports/selected_opening_retry_holdout_6051_6100_reproduction
~~~

### 首步重试失败局的全首步回查

取预留批次 6051–6100 中两级筛选失败且重试也未解出的 5 局。每局枚举合法首步并划分对称类，对全部 173 个实际坐标分别执行默认和低牌压埋优先搜索。每次搜索上限均为 1,250 节点，深度 199，启用搜索内对称去重。用存档核对原两级筛选的选择和两次融合首步重试。

| 排序 | 有胜步的发牌 | 可解坐标 | 可解对称类 | 原八候选有胜步的发牌 |
| --- | --- | ---: | ---: | --- |
| 默认 | 6058、6072、6074、6098 | 28 | 8 | 6058、6072、6074 |
| 低牌压埋优先 | 6058 | 4 | 1 | 6058 |

两种排序找到的胜步均不属于固定融合首步所在的对称类。6062 在两种排序的全部合法首步中都未解出。6098 的默认胜步在八候选之外。6074 的原两级筛选已经选中首步 31，该首步在 1,250 节点内可解。逐节点回查后，用全新队列在 1,144 和 1,145 节点确认了胜负边界，原 1,080 节点上限差 65 个节点。

独立复算 346 次固定预算搜索、5 个原选步和 10 个归档重试，精确重放 32 份胜局轨迹。报告与全部轨迹逐字节复现。扫描器增加排序选项后，旧默认扫描报告和 44 份轨迹也逐字节复现。6101–6150 留作独立验证。 [全首步报告](../reports/selected_opening_retry_successors_6051_6100/successors.json) · [独立核验](../reports/selected_opening_retry_successors_6051_6100/verification.json)

~~~powershell
python -B -m benchmarks.analyze_selected_opening_retry_successors --verification reports/selected_opening_retry_holdout_6051_6100/verification.json --output-dir reports/selected_opening_retry_successors_6051_6100_reproduction
~~~

### 继续已选队列的等预算独立验证

在预留 6101–6150 原样执行 `autoplay.py --fusion-two-stage`。只在模型分支未解后做两种补搜，两种均用默认排序与额外 1,250 节点。续搜组在重新运行两级筛选时显式保留已选搜索队列，确认原首步、暂停结果、节点计数和预算均与终端基线一致后再追加预算。重搜组从固定融合首步建立新队列。核对与截至 6100 的 2,350 个历史发牌、模型及读出拟合、回顾和校准证据的隔离。

| 方案 | 解出局数 | 新增胜局 | 额外展开 | 总展开 |
| --- | ---: | --- | ---: | ---: |
| 原两级筛选 | 39 | — | 0 | 69,271 |
| 继续已选队列 | 40 | 6131 | 5,999 | 75,270 |
| 从融合首步重搜 | 39 | — | 5,318 | 74,589 |

这批有 7 局触发模型分支，其中 6 局因节点上限暂停且均可继续。6 条已选分支由累计上限 1,080 续至 2,330。6131 在续搜时额外展开 26 个节点后获胜，等额重搜耗尽预算。历史 6074 单独复核了从原暂停续至 1,145 的已知胜路，额外展开 8 个节点。历史核对独立于本批胜局统计。

独立复算 50 个终端基线、6 条从相同暂停重建的队列及 6 次融合首步重搜。报告与 40 份胜局轨迹逐字节复现，全部轨迹精确重放，10 种不合格发牌在搜索和写盘前被拒绝。集中维护重跑两个前置归档，清理逐字节一致的三份临时报告及 114 份轨迹副本。 [逐局对照](../reports/selected_opening_continuation_holdout_6101_6150/comparison.json) · [独立核验](../reports/selected_opening_continuation_holdout_6101_6150/verification.json)

~~~powershell
python -B -m benchmarks.validate_selected_opening_continuation --verification reports/selected_opening_retry_successors_6051_6100/verification.json --output-dir reports/selected_opening_continuation_holdout_6101_6150_reproduction
~~~

### 从桌面续搜已选首步

桌面「两级筛选」的模型分支到达节点上限且保有队列时，显示「续搜已选首步」。玩家可以追加一次 1,250 节点，搜索中显示累计上限。追加预算耗尽时仍可用原有的两种发牌重试。走牌、停止、重玩或换牌会丢弃已选队列。首轮 3,750 节点和后段 1,250 节点的分配保持原样。

在实际 Tk 窗口的最小宽度下验证按钮完整显示。`6131` 的累计上限从 1,080 增至 2,330，实际追加展开 26 个节点，全程展开 3,886 个节点。桌面保存的 111 步胜局与独立对照逐字节一致，精确重跑、跳到第 1 步和回放到胜局均通过。`6101` 追加后仍未解，原有重试可用。另验证三种无需显示该入口的首轮、原队列和首步分支结果。手动走牌后即使撤销也不会恢复旧队列。停止或换牌取消正在运行的队列，换牌前已算出但晚到的胜局也未改动新牌面。新旧桌面验收均逐字节复跑一致。 [桌面验收记录](../reports/selected_opening_retry_gui/verification.json)

~~~powershell
python -B -m benchmarks.verify_selected_opening_retry_gui --comparison-verification reports/selected_opening_continuation_holdout_6101_6150/verification.json --output-dir reports/selected_opening_retry_gui_reproduction
~~~

### 已选首步续搜的第二批独立复测

预留 6151–6200 仍逐局运行 `autoplay.py --fusion-two-stage`，只对失败的模型分支补搜。两组沿用原冻结权重、默认排序和 1,250 节点追加额度。搜索前核对了截至 6150 的 2,400 个历史发牌，以及模型训练、验证、读出拟合和校准使用的发牌。

| 方案 | 6151–6200 解出 | 6151–6200 额外展开 | 两批解出 | 两批额外展开 | 两批总展开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两级筛选 | 38/50 | 0 | 77/100 | 0 | 134,118 |
| 继续已选队列 | 40/50 | 3,033 | 80/100 | 9,032 | 143,150 |
| 从融合首步重搜 | 40/50 | 2,662 | 79/100 | 7,980 | 142,098 |

第二批有 5 个失败的模型分支且都保有队列。两种补搜从不同的首步解出 6151、6182。合并两批的 11 个触发局，续搜独有 6131，重搜无独有胜局，8 局两组均用完追加预算。续搜相比重搜多展开 1,052 个节点。两组各自的总展开量包含首轮、探测和补搜成本。

通过独立搜索逐局对齐两批 100 个终端基线和 22 次补搜，精确重跑 82 份胜局轨迹并核对路径和计数。第二批报告、核验记录和 42 份轨迹逐字节复跑一致。原验证命令也复现第一批报告和 40 份轨迹。8 种与已有发牌重叠、重复或违反预留清单的输入在搜索和写盘前被拒绝。 [逐局及两批汇总](../reports/selected_opening_continuation_holdout_6151_6200/comparison.json) · [独立核验](../reports/selected_opening_continuation_holdout_6151_6200/verification.json)

~~~powershell
python -B -m benchmarks.replicate_selected_opening_continuation --verification reports/selected_opening_continuation_holdout_6101_6150/verification.json --output-dir reports/selected_opening_continuation_holdout_6151_6200_reproduction
~~~

### 两种补搜都耗尽预算的全首步回查

从 6101–6200 的配对报告选出两种补搜均耗尽预算的 8 局。默认排序逐一搜索 281 个合法首步，每个首步分别使用累计 1,250 和 2,330 节点、深度 199。候选名单、晋级名单、最终选择和融合首步均使用原冻结模型复算，逐局复核 1,080 节点的原暂停及两种补搜的节点数和结局。6201–6250 保留作后续独立验证。

| 累计节点上限 | 有胜步的发牌 | 胜步数 | 有胜步的对称类数 |
| ---: | --- | ---: | ---: |
| 1,250 | 6101、6105、6129 | 20 | 5 |
| 2,330 | 6101、6105、6129、6171 | 28 | 7 |

在 1,250 节点内，6101 的候选胜步为 24，6105 为 20、15、5，6129 为 31。提高上限后，6101 又多一个候选胜步 4，6171 的候选 28 成为胜步。四局的两名晋级者均不含胜步，已选首步和融合首步所在的对称类也均未解出。6103、6143、6154、6183 在两档预算下均无胜步。

48 份胜局 trace 全部精确重跑，报告与所有轨迹逐字节复现。集中维护同时核对桌面入口和两批实验的复跑结果，清理 5 份临时 JSON 及 130 份重复胜局轨迹。 [逐局回查](../reports/selected_opening_continuation_failures_6101_6200/successors.json) · [独立核验](../reports/selected_opening_continuation_failures_6101_6200/verification.json)

~~~powershell
python -B -m benchmarks.analyze_selected_opening_continuation_failures --verification reports/selected_opening_continuation_holdout_6151_6200/verification.json --output-dir reports/selected_opening_continuation_failures_6101_6200_reproduction
~~~

### 未晋级首步队列的历史校准

在 6101–6200 已有的 11 个失败模型分支重跑原两级筛选。保留首轮探测到 20 节点后可续的队列，排除两名晋级者和融合首步。分别按暂停估值最高及原候选顺序最靠前选一条队列，各追加 1,250 节点，累计上限 1,270。暂停估值相同时按原候选顺序取先。两种规则选同一队列时共享一次实际搜索，逐方案按各自的实际展开量对照。

| 等额补搜方案 | 新增胜局 | 历史 100 局解出 | 额外展开 |
| --- | --- | ---: | ---: |
| 原已选队列续搜 | 6131、6151、6182 | 80 | 9,032 |
| 融合首步重搜 | 6151、6182 | 79 | 7,980 |
| 未晋级队列按暂停估值 | 6129 | 78 | 9,092 |
| 未晋级队列按候选顺序 | 6129 | 78 | 9,161 |

两种规则在 7 局选同一首步，在 4 局选了不同首步。6129 的共同胜步是第 31 个合法坐标，实际额外展开 235 个节点。按暂停估值比按候选顺序少展开 69 节点。两个未晋级方案均未补回原已选队列续搜补回的 3 局。独立复测把暂停估值定为主方案。

独立核对 22 次已归档补搜和 15 条不同的未晋级队列。5 份历史补搜胜局及 1 份新轨迹均精确重跑，整份校准报告和新胜局轨迹逐字节复现。6201–6250 保留作独立对照。 [逐局校准](../reports/unpromoted_opening_retry_calibration_6101_6200/comparison.json) · [独立核验](../reports/unpromoted_opening_retry_calibration_6101_6200/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_unpromoted_opening_retry --verification reports/selected_opening_continuation_failures_6101_6200/verification.json --output-dir reports/unpromoted_opening_retry_calibration_6101_6200_reproduction
~~~

### 未晋级队列的独立对照

在预留 6201–6250 逐局运行实际 `autoplay.py --fusion-two-stage`。原两级筛选解出 41 局，实际展开 71,467 个节点。只有 6204、6232、6233、6235、6239 的失败模型分支触发补搜。按历史校准固定暂停估值为主方案，候选顺序为第二方案，每种补搜各分配额外 1,250 节点。搜索前核对了截至 6200 的 2,450 个评估发牌，以及模型训练、验证、读出拟合和校准所用的发牌。

| 等额补搜方案 | 新增胜局 | 额外展开 | 含基线总展开 |
| --- | ---: | ---: | ---: |
| 继续原已选队列 | 0 | 4,724 | 76,191 |
| 从融合首步重搜 | 0 | 4,504 | 75,971 |
| 按暂停估值选未晋级队列 | 0 | 4,172 | 75,639 |
| 按候选顺序选未晋级队列 | 0 | 4,179 | 75,646 |

暂停估值和候选顺序在 3 局选中同一队列，在 6204 和 6233 选不同队列。四种补搜在 5 个触发局均耗尽预算，各自的独有胜局为空。此次样本没有复现历史 6129 那样的未晋级独有胜局。

逐局复核 50 个终端基线、20 次补搜与 41 份胜局轨迹，报告和轨迹逐字节复现。7 种涉及历史重叠、模型发牌、重复或违反预留清单的输入在搜索和写盘前被拒绝。 [逐局对照](../reports/unpromoted_opening_retry_holdout_6201_6250/comparison.json) · [独立核验](../reports/unpromoted_opening_retry_holdout_6201_6250/verification.json)

~~~powershell
python -B -m benchmarks.validate_unpromoted_opening_retry --verification reports/unpromoted_opening_retry_calibration_6101_6200/verification.json --output-dir reports/unpromoted_opening_retry_holdout_6201_6250_reproduction
~~~

### 未晋级队列的覆盖回查

在 6101–6250 的 16 个失败模型分支，逐条续搜到 20 节点暂停、未晋级且不属于融合首步的 88 条队列，各追加 1,250 节点。原四种补搜的 64 次实际选择均复核了坐标、结局和展开量。每条未晋级队列用独立的累计 1,270 节点搜索核对结局及计数。按同一预算额外检查独立批次 5 局的全部 173 个合法首步。

16 局中有 5 局共 7 条未晋级队列可解，发牌为 6101、6105、6129、6151 和 6233。原两种未晋级选择共同补回 6129，漏过另外 4 局。已选队列续搜和融合首步重搜都没有补回其中的 6101、6105、6129 和 6233。

| 独立批次发牌 | 累计 1,270 节点的回查 |
| --- | --- |
| 6233 | 8 个合法首步可解，候选中的 21 可从未晋级队列续搜，额外展开 351 个节点获胜。两条规则分别选中 11 和 29。 |
| 6235 | 4 个合法首步可解，坐标 24–27 均在候选名单外。 |
| 6204、6232、6239 | 搜索了全部合法首步，均在该预算内未解。 |

19 份胜局轨迹全部精确重跑，报告和轨迹逐字节复现。集中维护复跑了前两项交付，清理 3 份复跑 JSON 和 61 份重复轨迹。6251–6300 留作后续独立验证。 [逐局覆盖回查](../reports/unpromoted_opening_coverage_6101_6250/coverage.json) · [独立核验](../reports/unpromoted_opening_coverage_6101_6250/verification.json)

~~~powershell
python -B -m benchmarks.analyze_unpromoted_opening_coverage --verification reports/unpromoted_opening_retry_holdout_6201_6250/verification.json --output-dir reports/unpromoted_opening_coverage_6101_6250_reproduction
~~~

### 未晋级队列的二次探测校准

对 6101–6250 的 16 个历史触发局分别试累计 35、50 节点。把每条符合条件的未晋级队列从 20 节点续到探测上限，再用原冻结状态价值排序，并将剩余额度给最高分队列。探测每条队列分别占追加预算的 15 或 30 节点，全程每局限额 1,250 节点。最终队列的累计上限分别为 1,195–1,210 和 1,120–1,150 节点。

| 等额补搜方案 | 新增胜局 | 16 局额外展开 |
| --- | --- | ---: |
| 继续原已选队列 | 6131、6151、6182 | 13,756 |
| 从融合首步重搜 | 6151、6182 | 12,484 |
| 按 20 节点暂停估值选未晋级队列 | 6129 | 13,264 |
| 按原候选顺序选未晋级队列 | 6129 | 13,340 |
| 探到 35 节点再排序 | 0 | 12,589 |
| 探到 50 节点再排序 | 6129 | 12,474 |

在两档最终上限下逐条搜索全部符合条件的队列，两档均覆盖 5 个可解局。35 节点方案漏过全部 5 局，50 节点方案漏过 6101、6105、6151、6233。50 节点方案与原暂停估值规则解出同一局，额外少展开 790 个节点，其中二次探测共展开 450 个。按胜局数优先、展开量其次选 50 节点作为独立对照的固定方案。6251–6300 保留作独立对照。

176 次二次探测的暂停快照和计数均与独立搜索一致，32 次方案运行逐局核对追加预算，1 份胜局轨迹精确重跑。报告与轨迹逐字节复现。 [逐局校准](../reports/unpromoted_opening_reprobe_calibration_6101_6250/comparison.json) · [独立核验](../reports/unpromoted_opening_reprobe_calibration_6101_6250/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_unpromoted_reprobe --verification reports/unpromoted_opening_coverage_6101_6250/verification.json --output-dir reports/unpromoted_opening_reprobe_calibration_6101_6250_reproduction
~~~

### 固定 50 节点二次探测的独立对照

在预留 6251–6300 逐局运行 `autoplay.py --fusion-two-stage`，解出 39 局，实际展开 61,303 个节点。9 个失败模型分支触发补搜。固定方案把可续的未晋级队列探到 50 节点后重新估值，探测与最终续搜合计占用每局 1,250 节点的追加上限。扣除各队列探测成本，最终队列累计上限为 1,120 或 1,150 节点。搜索前核对截至 6250 的 2,500 个评估发牌，以及模型训练、验证、读出拟合和校准用牌。

| 等额补搜方案 | 补回的发牌 | 共解出 | 额外展开 |
| --- | --- | ---: | ---: |
| 继续原已选队列 | 6288 | 40/50 | 8,999 |
| 从融合首步重搜 | 6283 | 40/50 | 6,686 |
| 按 20 节点暂停估值选未晋级队列 | 0 局 | 39/50 | 7,659 |
| 按原候选顺序选未晋级队列 | 0 局 | 39/50 | 7,071 |
| 探到 50 节点再排序 | 0 局 | 39/50 | 6,426 |

50 节点方案没有独有胜局，漏过对照方案各自补回的 6283 和 6288。其额外展开包含 48 次二次探测的 161 个展开节点。逐局复核 50 个终端基线、45 项补搜结果及其追加预算，并精确重跑 41 份胜局轨迹。报告和轨迹逐字节复现，8 种不合格发牌清单或校准输入在搜索与写盘前被拒绝。 [逐局对照](../reports/unpromoted_opening_reprobe_holdout_6251_6300/comparison.json) · [独立核验](../reports/unpromoted_opening_reprobe_holdout_6251_6300/verification.json)

~~~powershell
python -B -m benchmarks.validate_unpromoted_reprobe --verification reports/unpromoted_opening_reprobe_calibration_6101_6250/verification.json --output-dir reports/unpromoted_opening_reprobe_holdout_6251_6300_reproduction
~~~

### 两个首步的补搜预算拆分

复现 6101–6300 四批共 25 个触发局的两种全额补搜。沿原队列逐节点扫描到首次获胜，另在临界值减一、临界值及加一分别从对应首步重跑，核对 7 条胜路的最小预算。下表以追加节点计，已选队列所需节点在原 1,080 节点之上计算。[逐局校准](../reports/opening_retry_split_calibration_6101_6300/comparison.json)

| 发牌 | 已选队列至少追加 | 融合首步重搜至少分配 |
| --- | ---: | ---: |
| 6131 | 431 | — |
| 6151 | 636 | 801 |
| 6182 | 166 | 1,117 |
| 6283 | — | 853 |
| 6288 | 681 | — |

两种拆分都先续搜已选队列，失败后再从融合首步搜索。6101、6239、6265 的两个首步相同，直接沿原队列分配全部 1,250 节点。按已测胜路，固定拆分同时保住 6283 和 6288 至少需要两路合计 1,534 节点。

| 补搜方案 | 补回的发牌 | 25 局额外展开 |
| --- | --- | ---: |
| 继续原已选队列 1,250 | 6131、6151、6182、6288 | 22,755 |
| 从融合首步重搜 1,250 | 6151、6182、6283 | 19,170 |
| 已选续搜 625，融合重搜 625 | 6131、6182 | 19,780 |
| 已选续搜 700，融合重搜 550 | 6131、6151、6182、6288 | 19,623 |

本轮独立核对 50 个全额结果、50 个拆分结果与 7 个预算边界，精确重跑 13 份新胜局轨迹。报告和轨迹逐字节复现，前两项交付也复跑核对。集中维护清理了 3 份临时报告和 55 份重复轨迹。6301–6350 留作固定 700/550 拆分的独立对照。[独立核验](../reports/opening_retry_split_calibration_6101_6300/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_opening_retry_split --verification reports/unpromoted_opening_reprobe_holdout_6251_6300/verification.json --output-dir reports/opening_retry_split_calibration_6101_6300_reproduction
~~~

### 固定 700/550 拆分的独立对照

逐局运行预留 6301–6350 的 `autoplay.py --fusion-two-stage`。两级筛选原样解出 43 局，共展开 53,992 个节点。搜索前核对了截至 6300 的 2,550 个评估发牌，以及模型训练、验证、读出拟合和校准用牌。

| 补搜方案 | 补回的发牌 | 解出 | 额外展开 |
| --- | --- | ---: | ---: |
| 继续原已选队列 1,250 | 6347 | 44/50 | 28 |
| 从融合首步重搜 1,250 | 无 | 43/50 | 767 |
| 已选续搜 700，融合重搜 550 | 6347 | 44/50 | 28 |

6347 是唯一触发局。拆分分配 700 节点后在已选队列获胜，未走到融合重搜阶段。拆分与已选全额续搜的胜局、路径和实际展开量一致，保存轨迹记录各自的累计上限。该批复核了先续搜并在获胜后停止的路径。融合重搜阶段的实际覆盖留待后续样本验证。

50 个终端基线、2 个全额补搜结果、1 个拆分结果和 45 份胜局轨迹通过独立核对。报告和轨迹逐字节复现，8 种不合格发牌清单或校准回执在搜索或写盘前被拒绝。6351–6400 留作同配置的下一批独立对照。[逐局对照](../reports/opening_retry_split_holdout_6301_6350/comparison.json) · [独立核验](../reports/opening_retry_split_holdout_6301_6350/verification.json)

~~~powershell
python -B -m benchmarks.validate_opening_retry_split --verification reports/opening_retry_split_calibration_6101_6300/verification.json --output-dir reports/opening_retry_split_holdout_6301_6350_reproduction
~~~

### 固定拆分的第二批独立对照

预留 6351–6400 逐局运行 `autoplay.py --fusion-two-stage`，两级筛选解出 36/50。三个失败模型分支触发补搜，三个方案均未新增胜局。搜索前核对了截至 6350 的 2,600 个评估发牌，以及模型训练、验证、读出拟合和校准用牌。

6365 和 6382 的已选首步与融合首步相同，固定拆分把全部 1,250 节点追加到原队列。6399 实际进入第二阶段。已选队列追加 700 节点并展开 534，随后从融合首步分配 550 节点并展开 256。两段都耗尽预算，共额外展开 790，比已选队列全额续搜少 187，比融合首步全额重搜多 88。

| 6301–6400 合并结果 | 补回的发牌 | 解出 | 额外展开 | 含基线总展开 |
| --- | --- | ---: | ---: | ---: |
| 不追加补搜 | 无 | 79/100 | 0 | 128,371 |
| 继续原已选队列 1,250 | 6347 | 80/100 | 3,524 | 131,895 |
| 从融合首步重搜 1,250 | 无 | 79/100 | 3,464 | 131,835 |
| 已选续搜 700，融合重搜 550 | 6347 | 80/100 | 3,337 | 131,708 |

两批逐局复核 100 个终端基线、12 项补搜结果和 81 份胜局轨迹。第二批报告和 36 份胜局轨迹逐字节复现，首批 46 个生成文件也逐字节复现。8 种不合格输入在搜索或写盘前被拒绝。两批只有四个触发局，其中仅 6399 进入融合重搜阶段。[两批逐局汇总](../reports/opening_retry_split_holdout_6351_6400/comparison.json) · [独立核验](../reports/opening_retry_split_holdout_6351_6400/verification.json)

~~~powershell
python -B -m benchmarks.replicate_opening_retry_split --verification reports/opening_retry_split_holdout_6301_6350/verification.json --output-dir reports/opening_retry_split_holdout_6351_6400_reproduction
~~~

### 固定拆分补搜的终端入口

`autoplay.py --fusion-two-stage` 支持显式选用 `--split-opening-retry`。只有失败的模型分支触发补搜。已选队列累计增加 700 节点，未解时从融合首步分配 550 节点。两个首步相同就继续原队列并追加全部 1,250 节点。若模型分支未保有可续队列，融合首步可用时在该首步分配全部 1,250 节点。终端分别报告追加分配、累计上限、增量展开量及最终阶段。

用实际终端程序复核 6347 的续搜胜局、6399 的两段耗尽以及 6365 和 6382 的原队列复用，并核对三个无需补搜的发牌。6347 的保存文件和归档逐字节一致，搜索起点第 1 步，累计上限 1,780 节点。6399 依次使用累计 1,780 和 550 节点，额外展开 790 个节点，保留既有 trace 文件。一次构造牌面的回归测试覆盖融合重搜获胜时采用融合首步和 550 节点上限保存轨迹。

原命令逐局复核两批 100 局及 79 份已有胜局轨迹。六种非法参数、路由输入同路径及硬链接被拒绝，原文件和目标文件都保持原样。集中维护复跑两批独立对照并清理 2 份临时报告和 81 份重复轨迹。[终端验收](../reports/autoplay_split_opening_retry/verification.json)

~~~powershell
python -B -m benchmarks.verify_opening_retry_split_cli --verification reports/opening_retry_split_holdout_6351_6400/verification.json --output reports/autoplay_split_opening_retry_reproduction/verification.json
~~~

### 固定拆分补搜的桌面入口

桌面仅在「两级筛选」耗尽已选模型分支的节点预算并保有队列时显示「拆分补搜 700/550」，与「续搜已选首步」并列。搜索时显示当段追加量和累计上限，结束时列出用过的各段预算和搜索总展开量。两段均未解时仍可从初始牌面重试。

实际 Tk 窗口在计算出的最小窗口宽度下验收两个入口。6347 追加 700 节点，在累计上限 1,780 内新展开 28 个节点后获胜。保存的轨迹与终端逐字节一致，完成精确重跑并验证跳到第 1 步续搜起点。6399 两段均耗尽，分别新展开 534 和 256 个节点。6365、6382 的两个首步相同，原队列一次追加 1,250 节点，累计上限为 2,330。首轮已解的 6301 和无可续模型队列的 6316 均不显示入口。

实际窗口在第一段点击「停止」，另一次在第二段切换发牌。两次都确认工作线程取消且迟到结果不会改写当前牌面或状态。融合阶段获胜时采用融合首步、550 节点及深度 199 的路径由构造的回归用例覆盖。 [桌面验收记录](../reports/desktop_split_opening_retry/verification.json)

~~~powershell
python -B -m benchmarks.verify_split_opening_retry_gui --verification reports/autoplay_split_opening_retry/verification.json --output-dir reports/desktop_split_opening_retry_reproduction
~~~

### 固定拆分的终端独立 50 局对照

用同一归档核验记录，对预留发牌 6401–6450 分别运行 `autoplay.py --fusion-two-stage` 和加 `--split-opening-retry` 的命令。核对新发牌与训练、回顾及此前 2,650 局对照的隔离，逐局检查分流、探测预算、首步和实际展开。35 个已有胜局的两份终端输出逐字节一致，每份都用其保存的参数精确重跑。启用拆分补搜的命令在失败时均保留了已有的目标文件。复跑整批得到相同的核验记录和全部 35 份轨迹。

| 发牌范围 | 两级筛选解出 | 拆分补搜解出 | 补搜触发 | 追加展开 |
| --- | ---: | ---: | ---: | ---: |
| 6401–6450 | 35/50 | 35/50 | 6 | 6,100 |
| 6301–6400 | 79/100 | 80/100 | 4 | 3,337 |
| 6301–6450 | 114/150 | 115/150 | 10 | 9,437 |

新批次的 6418、6442 同首步，给原队列追加 1,250 节点。6415、6420、6422、6423 先续搜后融合重搜，四个 550 节点阶段共展开 1,326 个节点，均未获胜。三批合计五个 550 节点阶段共展开 1,582 个节点，唯一新增胜局 6347 来自原队列续搜。新批次还有 9 局在原初始队列累计 5,000 节点后未解，拆分补搜的触发条件未覆盖这些局。 [逐局核验](../reports/opening_retry_split_cli_holdout_6401_6450/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_retry_split_cli --verification reports/opening_retry_split_holdout_6351_6400/verification.json --output-dir reports/opening_retry_split_cli_holdout_6401_6450_reproduction
~~~

### 原始队列的追加预算校准

从 6301–6450 的三批归档筛出 26 局。这些发牌在首轮后分流到原初始队列，累计 5,000 节点仍未解出。按原两级筛选的分流门槛复现每局，再用保留的队列逐档增加节点。每局的基线和四档结果都与对应上限的一次性搜索严格匹配，共核对 130 次。新增展开量以每局原有的 5,000 节点搜索为基准。

| 追加上限 | 累计上限 | 新增胜局 | 26 局追加展开 |
| ---: | ---: | --- | ---: |
| 500 | 5,500 | 6384 | 9,782 |
| 750 | 5,750 | 6384 | 14,607 |
| 1,000 | 6,000 | 6384 | 19,673 |
| 1,250 | 6,250 | 6384、6427 | 24,473 |

逐节点扫描确认 6384 在累计 5,080 首次解出，较基线多展开 9 个节点。6427 在累计 6,235 首次解出，较基线多展开 349 个节点。两局均核对最低上限的相邻搜索并精确重跑保存的轨迹。按胜局数优先、实际展开量其次的规则，选出追加 1,250 节点供预留的 6451–6500 独立验证。 [逐局归档](../reports/initial_queue_extension_calibration_6301_6450/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_initial_queue_extension --verification reports/opening_retry_split_cli_holdout_6401_6450/verification.json --output-dir reports/initial_queue_extension_calibration_6301_6450_reproduction
~~~

### 按失败路线补搜的独立 50 局对照

沿用历史校准选出的追加预算，在 6451–6500 验证三个方案。原两级筛选和 `700/550` 通过实际终端命令逐局运行。组合实验复用终端的拆分结果，并在原初始队列耗尽时从保留的队列续到 6,250 节点。核对与训练、回顾及此前 2,700 局对照的发牌隔离。两类补搜在本批的触发发牌无交集。

| 方案 | 解出 | 较两级筛选新增胜局 | 较两级筛选追加展开 |
| --- | ---: | --- | ---: |
| 两级筛选 | 37/50 | 0 | 0 |
| 700/550 拆分补搜 | 38/50 | 6471 | 2,907 |
| 按失败路线组合补搜 | 38/50 | 6471 | 12,805 |

拆分触发 4 次，6471 续搜时新增展开 153 个节点后获胜。保存的轨迹以第 1 步、累计 1,780 节点及深度 199 精确重跑。原初始队列追加阶段触发 9 次，新增展开 9,898 个节点，9 次均未解出且都与一次性 6,250 节点搜索完全一致。另用历史胜局 6384 核对扩展阶段获胜时保存与精确重跑的路径。独立复跑的核验记录和 38 份胜局轨迹逐字节一致。 [逐局核验](../reports/routed_opening_retry_holdout_6451_6500/verification.json)

~~~powershell
python -B -m benchmarks.validate_routed_opening_retry --verification reports/initial_queue_extension_calibration_6301_6450/verification.json --output-dir reports/routed_opening_retry_holdout_6451_6500_reproduction
~~~

### 按失败路线补搜的第二批复测

冻结两条补搜路线的节点额度，在预留发牌 6501–6550 重跑同一设计。核对新发牌与训练、回顾和此前 2,750 局对照的隔离。原两级筛选和 `700/550` 均通过实际终端命令运行，原始队列扩展保留原队列并与一次性 6,250 节点搜索逐局比较。

| 发牌范围 | 原两级筛选 | 700/550 拆分 | 按失败路线组合 | 拆分追加展开 | 原始队列额外展开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6501–6550 | 36/50 | 36/50 | 38/50 | 5,242 | 6,957 |
| 6451–6550 | 73/100 | 74/100 | 76/100 | 8,149 | 16,855 |

第二批 `700/550` 触发 5 次，均未补回胜局。原始队列达到 5,000 节点后追加 1,250 节点触发 9 次，补回 6530 和 6541，分别多展开 15 和 222 个节点。保存的两条胜局均从第 0 步按 6,250 节点精确重跑。两批合计，拆分 9 次补回 6471，延长原始队列 18 次补回 6530 和 6541，共新增展开 25,004 个节点。第二批完整复跑的报告和 38 份轨迹逐字节一致。 [逐局核验与百局汇总](../reports/routed_opening_retry_holdout_6501_6550/verification.json)

~~~powershell
python -B -m benchmarks.validate_routed_opening_retry --verification reports/initial_queue_extension_calibration_6301_6450/verification.json --first-holdout reports/routed_opening_retry_holdout_6451_6500/verification.json --output-dir reports/routed_opening_retry_holdout_6501_6550_reproduction
~~~

### 原始队列续搜的终端入口

在 `autoplay.py --fusion-two-stage` 加 `--extend-original-queue`。原初始队列用完 5,000 节点并保有队列时，再续搜到 6,250 节点。输出 `original_queue_extension_attempted`，触发时同时报告累计节点上限、追加的预算和实际展开量。与 `--split-opening-retry` 同用时，按原分流路线选择补搜。

实际终端命令启用两个选项后，逐局复现 6451–6550 的 100 个结果，76 份胜局轨迹逐字节一致并精确重跑，24 个失败局保留已有输出。总展开量为 162,382。6530、6541 从第 0 步按 6,250 节点重跑；6471 从第 1 步按所选队列的 1,780 节点重跑。另复核 5 个代表发牌分别单独使用新选项和使用原命令。6 种不兼容参数、核验副本同路径及硬链接均在写入前被拒绝。 [实际终端验收](../reports/autoplay_original_queue_extension/verification.json)

~~~powershell
python -B -m benchmarks.verify_original_queue_extension_cli --verification reports/routed_opening_retry_holdout_6501_6550/verification.json --output reports/autoplay_original_queue_extension_reproduction/verification.json
~~~

### 原始队列续搜的桌面入口

「两级筛选」沿原初始队列续搜到 5,000 节点仍未解且保有暂停队列时，窗口显示「原队列续搜 6,250 节点」，与 10,000 节点的重试并列。运行时显示追加额度和累计上限，结束时显示新增及累计展开。6,250 节点耗尽后还能沿该队列继续至 10,000 节点。先试另一排序且未解时，保留两条队列各自的续搜预算。

实际 Tk 窗口在最小宽度下核对 6530、6541 和 6503。两个胜局分别多展开 15 和 222 个节点，保存的轨迹与终端逐字节一致，从第 0 步精确重跑并完成整局回放。6503 在 6,250 处仍未解，续到 10,000 使用同一队列，结果与一次性搜索完全一致。6451 首轮胜局、6471 已选首步分支失败及 6503 在融合分流入口下均没有显示这一选项。

实际点击停止时，工作线程返回已取消。换牌时，旧搜索已经在后台找到解，迟到的胜局被丢弃，新牌面留在空闲状态。 [桌面验收记录](../reports/desktop_original_queue_extension/verification.json)

~~~powershell
python -B -m benchmarks.verify_original_queue_extension_gui --verification reports/autoplay_original_queue_extension/verification.json --output-dir reports/desktop_original_queue_extension_reproduction
~~~

### 原始队列续搜条件的历史回查

从 6301–6550 的五批归档找出 44 个原始队列耗尽局。在累计 5,000 节点处记录迄今归堆峰值、距离首次达到该峰值的展开次数，以及待展开前 20 个位置是否接近峰值或有可归堆牌。44 次补搜均与一次性 6,250 节点搜索完全一致。6384、6427、6530、6541 的存档按各自节点上限从第 0 步精确重跑。

比较 14 条条件和全部续搜、跳过续搜这两个基线，按胜局数优先、追加展开量其次选择。选中的条件是最近 2,000 次展开内首次达到当前的正归堆峰值，或待展开前 20 个位置中至少有一个归堆数达到峰值减一且仍有牌可归堆。

| 条件 | 触发局数 | 补回胜局 | 追加展开 |
| --- | ---: | --- | ---: |
| 每局都续搜 | 44 | 6384、6427、6530、6541 | 41,328 |
| 最近 2,000 次达到峰值 | 13 | 6384、6427、6530 | 10,091 |
| 待展开位置接近峰值且可归堆 | 9 | 6384、6530、6541 | 6,589 |
| 两个条件满足其一 | 18 | 6384、6427、6530、6541 | 14,294 |

6427 靠最近达到峰值的条件保留，6541 靠待展开位置的归堆机会保留。组合条件在这批历史牌中少展开 27,034 个节点。整份核验记录复跑逐字节一致。6551–6600 保留用于固定规则的独立验证。 [逐局暂停记录与规则比较](../reports/original_queue_gate_calibration_6301_6550/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_original_queue_gate --verification reports/routed_opening_retry_holdout_6501_6550/verification.json --output reports/original_queue_gate_calibration_6301_6550_reproduction/verification.json
~~~

### 原始队列续搜条件的独立 50 局对照

在预留的 6551–6600 冻结历史回查选出的规则。逐局运行原两级筛选的命令和启用 `--extend-original-queue` 的命令。对于能继续的原始队列，提取 5,000 节点暂停状态，再用保留的队列和一次性搜索分别跑到 6,250 节点。条件方案按暂停信号取对应结果。所有被跳过的牌局也完整续搜，以核对是否漏掉胜路。新发牌与训练、回顾及此前 2,800 局对照隔离。

| 方案 | 解出 | 触发续搜 | 较两级筛选追加展开 |
| --- | ---: | ---: | ---: |
| 原两级筛选 | 39/50 | 0 | 0 |
| 每次继续原始队列 | 40/50 | 7 | 8,188 |
| 按固定条件续搜 | 40/50 | 3 | 2,958 |

两个续搜方案都补回 6564。暂停时的归堆峰值是 26 张，在此前 48 次展开首次达到，符合最近刷新峰值的条件。续搜实际多展开 699 个节点。规则跳过 6557、6589、6594、6596，四局在完整续搜下均未解出，合计少展开 5,230 个节点。50 组实际终端配对、7 次完整续搜和 40 份胜局轨迹均已核对，胜局精确重跑。复跑的报告和 40 份轨迹逐字节一致。 [逐局核验](../reports/original_queue_gate_holdout_6551_6600/verification.json)

~~~powershell
python -B -m benchmarks.validate_original_queue_gate --verification reports/original_queue_gate_calibration_6301_6550/verification.json --output-dir reports/original_queue_gate_holdout_6551_6600_reproduction
~~~

### 原始队列续搜条件的第二批复测

在预留的 6601–6650 复跑相同的规则和 6,250 节点上限。用首批归档核对冻结规则和发牌隔离，逐局运行原两级筛选与启用原始队列续搜的实际终端命令。对所有 5,000 节点暂停局独立提取信号，并对照从头搜索到 6,250 节点。第二批 50 组命令配对、6 次完整续搜和 38 份胜局轨迹已核对，复跑的报告与轨迹逐字节一致。

| 发牌范围 | 原两级筛选 | 每次续搜 | 按固定条件续搜 | 每次续搜追加展开 | 按条件追加展开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6601–6650 | 36/50 | 38/50 | 38/50 | 5,545 | 1,856 |
| 6551–6650 | 75/100 | 78/100 | 78/100 | 13,733 | 4,814 |

6637 在 5,000 节点暂停时的峰值距今已有 2,833 次展开，靠待展开位置的归堆机会触发。6640 在此前 261 次展开内达到峰值，同时满足两条条件。两局分别多展开 429 和 202 个节点，存档从第 0 步精确重跑。合并两批，固定规则在 13 个暂停局中触发 6 次，补回 6564、6637 和 6640。7 个跳过局的完整续搜均未获胜，共少展开 8,919 个节点。 [逐局核验及百局汇总](../reports/original_queue_gate_holdout_6601_6650/verification.json)

~~~powershell
python -B -m benchmarks.validate_original_queue_gate --verification reports/original_queue_gate_calibration_6301_6550/verification.json --first-holdout reports/original_queue_gate_holdout_6551_6600/verification.json --output-dir reports/original_queue_gate_holdout_6601_6650_reproduction
~~~

### 原始队列条件续搜的终端入口

`autoplay.py --fusion-two-stage` 支持显式使用 `--extend-original-queue-on-progress`。原始队列用完 5,000 节点时采集暂停信号。进展条件满足时续到 6,250 节点，输出是否触发、累计上限及新增展开量。条件不满足的日志保留 5,000 节点处的搜索计数。`--split-opening-retry` 可处理失败的模型分支，原队列的两种续搜选项需二选一。

用实际命令对照 6551–6650 的 100 个归档结果。13 个原始队列暂停局的归堆峰值、距峰值的展开次数和待展开位置的归堆机会逐项匹配，6 个续搜，7 个停在 5,000 节点。78 份保存的胜局轨迹逐字节一致并精确重跑，22 个失败局保留已有输出。6564、6637、6640 从第 0 步按 6,250 节点重跑。组合选项覆盖 6557 跳过、6564 原队列获胜和 6471 首步分支获胜。核对 4 局完整续搜和 9 项参数或路径保护。验收报告复跑逐字节一致。 [实际终端验收](../reports/autoplay_original_queue_progress/verification.json)

~~~powershell
python -B -m benchmarks.verify_original_queue_progress_cli --verification reports/original_queue_gate_holdout_6601_6650/verification.json --output reports/autoplay_original_queue_progress_reproduction/verification.json
~~~

### 原始队列条件续搜的桌面入口

「两级筛选」旁的「按进展自动续搜」可选开启，初始关闭。开启后在原始队列用完 5,000 节点时读取与终端共用的信号，符合条件就从同一队列自动续到 6,250 节点。窗口显示触发原因、追加预算和新增展开。条件不满足时停在 5,000 节点，可手动续到 6,250 或 10,000。

实际 Tk 窗口在最小宽度下复核 6564 仅由近期归堆峰值触发、6637 仅由待展开位置的归堆机会触发、6640 同时满足两条。三局在同一队列依次跑到 5,000 和 6,250 节点，保存的轨迹与终端逐字节一致，从第 0 步精确重跑并完整回放。6554 自动续搜耗尽后仍可续到 10,000。6557 自动跳过后手动从同一队列续到 6,250，结果与一次性搜索一致。6471 的模型分支仍提供手动拆分补搜。

实际点停止会取消续搜。换牌后，后台已经求出的旧胜局被丢弃。另用回归用例核对在首轮结果到达前停止，也会阻止迟到结果启动下一段。验收记录复跑逐字节一致。 [实际窗口验收](../reports/desktop_original_queue_progress/verification.json)

~~~powershell
python -B -m benchmarks.verify_original_queue_progress_gui --verification reports/autoplay_original_queue_progress/verification.json --output-dir reports/desktop_original_queue_progress_reproduction
~~~

### 原始队列条件续搜的 CPU 配对计时

在 Windows 11、Python 3.13.14、单线程 PyTorch 2.12.1 CPU 环境，依次执行 6551–6650 的三轮配对计时。每个发牌的三种方式各占每个运行位置一次，共 900 次。计时从发牌开始，到最后一次搜索结束，模型初始化、热身、归档检查、轨迹写入和界面交互单独排除。各次均核对分流、暂停信号、搜索计数及胜局逐步路径。

| 方案 | 百局 CPU 中位数（秒） | 百局实际用时中位数（秒） | 13 个暂停局 CPU（秒） | 13 个暂停局实际用时（秒） |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 12.688 | 12.784 | 3.781 | 3.818 |
| 每次续到 6,250 | 13.266 | 13.540 | 4.891 | 4.969 |
| 按条件续到 6,250 | 13.016 | 13.413 | 4.625 | 4.717 |

按同轮配对做差，在 13 个暂停局上，条件续搜三轮的 CPU 用时分别少 0.281、0.266 和 0.313 秒，差值中位数为少 0.281 秒，实际用时的配对差值中位数为少 0.214 秒。百局 CPU 差值从少 0.250 秒到多 0.094 秒，实际用时也随轮次双向波动。三种策略的每轮胜局数分别为 75、78 和 78，与档案一致。

在相同 5,000 节点暂停处，直接计时整理待展开位置和计算信号的处理过程。39 个配对暂停样本中，带信号采集的处理比完整续搜多用 0.944 毫秒，范围为 0.455–7.305 毫秒，均按实际用时计。规则判定本身的单次中位数为 0.060 毫秒。 [原始样本与汇总](../reports/original_queue_progress_timing_6551_6650/timings.json)

~~~powershell
python -B -m benchmarks.time_original_queue_progress --verification reports/autoplay_original_queue_progress/verification.json --output reports/original_queue_progress_timing_6551_6650_reproduction/timings.json
~~~

### 原始队列暂停快照的限量采样

条件续搜的桌面和终端入口在 5,000 节点处请求最多 20 个有效队列项，活动位置单独保留。按原堆比较顺序选取队列头部，过滤已经被替换的条目，搜索计数仍包含全部有效条目。观察器可继续请求完整快照。

对照 44 个历史暂停局和 13 个独立暂停局，共 57 局。完整队列含 114–1,811 个有效条目。14 个暂停在开始展开前，43 个在展开中。限量快照逐项等于完整快照的前 20 个队列项，参与规则判定的位置和顺序一致。两种采样的完整续搜均与一次性 6,250 节点搜索一致，7 条已知胜局的走牌路径与归档一致。实际终端的 100 局验收与实际 Tk 验收记录复跑逐字节一致。

在 13 个独立暂停局上轮换先后顺序，执行 4 轮共 52 对。计时包含有效条目计数、快照生成和规则判定。完整快照处理的单次中位数为 0.961 毫秒，限量快照为 0.359 毫秒，配对节省的中位数为 0.586 毫秒。52 对中限量采样均更快。 [暂停顺序与计时记录](../reports/original_queue_pause_prefix_6301_6650/verification.json)

~~~powershell
python -B -m benchmarks.verify_original_queue_pause_prefix --verification reports/original_queue_gate_holdout_6601_6650/verification.json --output reports/original_queue_pause_prefix_6301_6650_reproduction/verification.json
~~~

### 两级筛选的首步探测快照优化

常规评分在 20 和 50 节点暂停时仅采集排序后的第一个有效堆条目，活动位置仍单独保留。指定完整暂停评分回调的档位提供完整快照。最终选中的队列续搜时移除探测观察器。两个档位分别配置自定义评分的回归测试核对了输入与独立完整快照一致。

对 6451–6650 的 21 个归档模型分支做四轮交替配对。每轮核对 168 个首档和 42 个第二档评分项的待评分位置及得分，晋级顺序、最终分支与展开量也均一致。两条历史分支胜局 5764、5887 另行验收，通过实际终端逐字节保存轨迹，并从第 1 步、累计上限 1,080 节点精确重跑。条件续搜百局终端记录、桌面自动续搜及拆分补搜记录复跑逐字节一致。

| 84 对计时 | 原采集方式中位数 | 限量采集中位数 | 配对节省中位数 |
| --- | ---: | ---: | ---: |
| 暂停处理 | 0.611 毫秒 | 0.175 毫秒 | 0.435 毫秒 |
| 探测与评分全段 | 61.340 毫秒 | 59.610 毫秒 | 1.490 毫秒 |

84 对暂停处理全部更快，探测与评分全段有 56 对更快。每个分支生成的堆条目快照中位数从 501 减到 10。84 次最终预算耗尽均省去一次未被评分读取的快照。计时从候选名单生成后开始，归档检查在计时外执行。 [配对计时与胜局核验](../reports/opening_probe_pause_prefix_6451_6650/verification.json)

~~~powershell
python -B -m benchmarks.verify_opening_probe_pause_prefix --verification reports/original_queue_gate_holdout_6601_6650/verification.json --winning-verification reports/fusion_two_stage_cli_holdout_5851_5900/verification.json --output reports/opening_probe_pause_prefix_6451_6650_reproduction/verification.json
~~~

### 两条补搜路线组合的独立终端对照

在预留发牌 6651–6700 逐局实跑三种终端方案。核对新发牌与模型训练、回顾和此前 2,900 局对照隔离。原队列完整跑到 6,250 节点并与一次性搜索核对，拆分补搜的每段也在对应合法首步和累计预算下独立重搜。每局启用补搜的两条命令都核对触发、加搜计数、胜负和保存的轨迹。

| 终端方案 | 解出 | 较基线新增胜局 | 较基线额外展开 |
| --- | ---: | ---: | ---: |
| 原两级筛选 | 40/50 | 0 | 0 |
| 完整原队列续搜加 700/550 | 41/50 | 6696 | 8,684 |
| 条件原队列续搜加 700/550 | 41/50 | 6696 | 5,922 |

完整方案加搜 6 个原始队列，条件方案加搜 3 个。6696 在 6,250 节点上限内多展开 36 个节点后获胜，轨迹从第 0 步精确重跑。跳过的 6667、6668、6683 完整续搜也均未解出，合计少展开 2,762 个节点。拆分补搜触发 4 次，均未获胜。6656 的首步相同，原选队列获得全部 1,250 节点，其余三局均执行 700、550 两段。150 次实际终端验收通过，各段补搜均与对应的一次性搜索一致，41 份胜局轨迹和报告复跑逐字节一致。 [逐局验收](../reports/combined_retries_cli_holdout_6651_6700/verification.json)

~~~powershell
python -B -m benchmarks.validate_combined_retries_cli --verification reports/autoplay_original_queue_progress/verification.json --output-dir reports/combined_retries_cli_holdout_6651_6700_reproduction
~~~

### 两条补搜路线组合的第二批复测

在预留的 6701–6750 沿用同一个路由归档、原队列续搜条件和 `700/550` 预算，评估前核对与此前 2,950 局及模型训练、回顾发牌隔离。复测命令核对首批报告及其胜局轨迹的指纹，然后在新发牌上逐局运行三种终端方案，最后从两批逐局记录分别汇总两条补搜路线。 [首批记录](../reports/combined_retries_cli_holdout_6651_6700/verification.json) [复测和百局汇总](../reports/combined_retries_cli_holdout_6701_6750/verification.json)

| 终端方案 | 6701–6750 解出 | 该批额外展开 | 6651–6750 解出 | 两批额外展开 |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 39/50 | 0 | 79/100 | 0 |
| 完整原队列续搜加 700/550 | 41/50 | 10,003 | 82/100 | 18,687 |
| 条件原队列续搜加 700/550 | 41/50 | 8,730 | 82/100 | 14,652 |

第二批拆分补搜触发 6 次，共额外展开 4,403 个节点。6723 和 6730 在首段的所选队列上各追加展开 11 个节点后解出，轨迹均从第 1 步精确重跑。6734、6735 的融合首步与已选首步相同，沿所选队列使用全部补搜预算。6739、6746 用尽两段预算。原队列完整续搜 5 次、额外展开 5,600 个节点，均未解出。条件方案跳过 6733，少展开 1,273 个节点。

| 百局补搜路线 | 方案 | 触发局数 | 新增胜局 | 额外展开 |
| --- | --- | ---: | --- | ---: |
| 原队列续搜 | 完整 | 11 | 6696 | 10,485 |
| 原队列续搜 | 条件 | 7 | 6696 | 6,450 |
| 700/550 拆分补搜 | 两种组合相同 | 10 | 6723、6730 | 8,202 |

条件续搜跳过 6667、6668、6683、6733。四局在完整续搜上限内均未解出，合计少展开 4,035 个节点。两批记录合计核对 300 次终端运行和 82 份唯一胜局轨迹。第二批报告及 41 份轨迹复跑逐字节一致。

~~~powershell
python -B -m benchmarks.validate_combined_retries_cli --verification reports/autoplay_original_queue_progress/verification.json --first-holdout reports/combined_retries_cli_holdout_6651_6700/verification.json --output-dir reports/combined_retries_cli_holdout_6701_6750_reproduction
~~~

### 两条补搜路线组合的桌面入口

「两级筛选」新增默认关闭的「自动拆分补搜」，与「按进展自动续搜」独立开启。模型分支耗尽且可继续所选队列时，走现有的 `700/550` 流程。窗口最小宽度能完整显示两个开关，求解期间锁定开关。关闭自动拆分时，仍可手动补搜所选分支。

真实 Tk 窗口中，6696 在同一原队列从 5,000 续到 6,250 节点，新增展开 36 个节点，胜局从第 0 步重跑。6723 和 6730 在已选队列各追加展开 11 个节点，胜局从第 1 步重跑。6723 的自动与手动拆分结果相同，三局保存的胜局轨迹均与终端逐字节一致，且完成了整局回放。

6739 两段预算均耗尽，窗口显示实际执行的预算并保留从发牌起点重试的入口。6733 跳过条件续搜后仍可手动续搜。6701 首轮胜局直接播放。停止时在途补搜收到取消信号，换牌时已算出的迟到胜局被丢弃。 [真实窗口验收](../reports/desktop_combined_retry/verification.json)

~~~powershell
python gui.py --seed 6723 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json
python -B -m benchmarks.verify_combined_retry_gui --verification reports/combined_retries_cli_holdout_6701_6750/verification.json --output-dir reports/desktop_combined_retry_reproduction
~~~

### 拆分补搜与所选队列预算的历史对照

从 6301–6750 的九批归档筛出两级筛选进入模型分支后未解出的 41 局。逐局复现原模型选择和暂停点，对照现有 `700/550`、只续所选队列 700、只续所选队列 1,250。所选和融合首步相同时，三组沿所选队列续 1,250。每段用对应合法首步和累计节点上限从头搜索核对，胜局从第 1 步精确重跑。6551–6650 的原队列条件续搜档案提供原两级筛选结果，本次补齐其中的模型分支补搜数据。

| 模型分支补搜 | 450 局中解出 | 新增胜局 | 额外展开 | 分配的追加节点预算 |
| --- | ---: | --- | ---: | ---: |
| 无补搜 | 341 | 0 | 0 | 0 |
| 700/550 拆分 | 345 | 6347、6471、6723、6730 | 36,495 | 49,050 |
| 只续所选队列 700 | 345 | 6347、6471、6723、6730 | 28,052 | 34,750 |
| 只续所选队列 1,250 | 346 | 6347、6471、6604、6723、6730 | 39,657 | 51,250 |

拆分方案的 41 次所选队列续搜共展开 28,052 个节点，赢 4 局。11 局首步相同并复用全预算，26 局进入第二段融合重搜，共展开 8,443 个节点，均未获胜。6604 的所选队列续到累计 1,780 节点时还未解出，拆分的第二段也耗尽。沿所选队列续到累计上限 2,330 节点后获胜，相对其原暂停点追加展开 83 个节点。与归档匹配的拆分补搜共 29 局，另外 12 局首次补测。报告和 9 份预算对应的胜局轨迹复跑逐字节一致。 [逐局对照](../reports/selected_retry_budget_calibration_6301_6750/verification.json)

按新增胜局数优先，再比较额外展开和分配预算，选中「只续所选队列 1,250」。独立验证固定在 6751–6800，已核对与此前 3,000 局和训练、回顾发牌隔离。沿用路由归档、原队列续搜条件和同首步复用规则，同时记录现有拆分、700 节点低开销对照与无补搜基线。

~~~powershell
python -B -m benchmarks.calibrate_selected_retry_budget --verification reports/combined_retries_cli_holdout_6701_6750/verification.json --output-dir reports/selected_retry_budget_calibration_6301_6750_reproduction
~~~

### 所选队列补搜预算的独立 50 局对照

按冻结报告在 6751–6800 逐局运行原两级筛选、按进展续搜加 `700/550` 的实际终端命令。两个只续所选队列的方案使用同一个原队列续搜条件，并从与拆分相同的模型选择和暂停点执行。每段与该合法首步下的累计上限直接搜索核对。原队列的所有暂停局也续到 6,250 节点，用于独立核对条件跳过的代价和胜负。

| 方案 | 解出 | 原队列额外展开 | 模型分支额外展开 | 合计额外展开 |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 36/50 | 0 | 0 | 0 |
| 条件续搜 + 700/550 拆分 | 36/50 | 4,393 | 4,230 | 8,623 |
| 条件续搜 + 只续所选队列 700 | 36/50 | 4,393 | 2,679 | 7,072 |
| 条件续搜 + 只续所选队列 1,250 | 36/50 | 4,393 | 4,751 | 9,144 |

6751、6756、6760、6792 触发模型分支补搜，三种预算均未解出。拆分的四次所选队列续搜共展开 2,679 个节点，四次融合重搜共展开 1,551 个节点。只续 700 保留了相同的胜局集合，比拆分少展开 1,551 个节点。1,250 候选比拆分多展开 521 个节点。这批未复现历史回查中出现的 1,250 节点新增胜局。

原队列耗尽 10 次，条件续搜 4 次，追加展开 4,393 个节点。跳过的 6 局在完整续搜下均未解出，少展开 5,669 个节点。100 次终端运行全部核对，报告和 36 份胜局轨迹复跑逐字节一致。 [逐局对照](../reports/selected_retry_budget_holdout_6751_6800/verification.json)

~~~powershell
python -B -m benchmarks.validate_selected_retry_budget --verification reports/selected_retry_budget_calibration_6301_6750/verification.json --output-dir reports/selected_retry_budget_holdout_6751_6800_reproduction
~~~

### 所选队列补搜预算的第二批复测

在预留的 6801–6850 沿用首批的路由、原队列条件和三种模型分支预算。复测入口核对首批报告和胜局轨迹指纹，并验证新发牌与此前 3,050 局、训练和回顾发牌隔离。两批逐局记录合并后，重新核算各路线的新增胜局、展开量和分配预算。

| 方案 | 6801–6850 解出 | 该批额外展开 | 6751–6850 解出 | 百局额外展开 |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 35/50 | 0 | 71/100 | 0 |
| 条件续搜 + 700/550 拆分 | 36/50 | 9,576 | 72/100 | 18,199 |
| 条件续搜 + 只续所选队列 700 | 36/50 | 7,813 | 72/100 | 14,885 |
| 条件续搜 + 只续所选队列 1,250 | 36/50 | 10,705 | 72/100 | 19,849 |

第二批触发 6 次模型分支补搜。6828 在所选队列上追加展开 139 个节点后解出，三种预算得到同一胜局路径，在累计上限 1,780 和 2,330 下均从第 1 步精确重跑。百局共 10 次模型分支补搜。700 节点方案额外展开 5,927 个节点，拆分额外展开 9,241 个节点，其中 3,314 来自融合重搜。1,250 节点方案额外展开 10,891 个节点，与另两种预算的胜局集合相同。

百局的原队列条件续搜触发 9 次，展开 8,958 个节点，均未解出。条件跳过 10 局，少展开 8,514 个节点，同时略过了完整续搜能解出的 6827。该局在 5,000 节点上限处距首次归堆峰值已有 2,783 次展开，待展开前 20 个有效位置都没有归堆机会。完整续搜在 6,250 节点上限内多展开 134 个节点后解出，从第 0 步精确重跑。两批共核对 200 次实际终端运行及 74 份唯一胜局轨迹，第二批报告和 38 份轨迹复跑逐字节一致。 [百局报告](../reports/selected_retry_budget_holdout_6801_6850/verification.json)

后续模型分支的终端入口优先验收 700 节点方案，因它在百局中保留相同胜局并节省 3,314 次展开。下一轮先复核原队列漏判的 6827，核算放宽条件能补回的胜局和开销。

~~~powershell
python -B -m benchmarks.validate_selected_retry_budget --verification reports/selected_retry_budget_calibration_6301_6750/verification.json --first-holdout reports/selected_retry_budget_holdout_6751_6800/verification.json --output-dir reports/selected_retry_budget_holdout_6801_6850_reproduction
~~~

### 原队列漏判与续搜条件放宽

从 6301–6850 的 550 局归档回查 87 个原队列暂停。逐局核对 5,000 节点上限处的快照、完整队列中第一个接近峰值且可归堆的位置，以及续到 6,250 节点上限的结果。放宽方案固定比较峰值时窗 2,000、2,500、3,000、3,500 与待展开位置前 20、40、80、160 的 16 种组合。按保留胜局数优先、额外展开量其次，再依次选择观察范围较小、峰值时窗较短的组合。

| 原队列续搜条件 | 触发局数 | 补回胜局 | 额外展开 |
| --- | ---: | ---: | ---: |
| 完整续搜 | 87 | 9 | 83,018 |
| 现有条件 2,000 / 前 20 | 40 | 8 | 34,516 |
| 2,000 / 前 160 | 44 | 8 | 39,143 |
| 2,500 / 前 20 | 52 | 8 | 46,850 |
| 3,000 / 前 20 | 68 | 9 | 61,787 |
| 3,500 / 前 20 | 81 | 9 | 75,969 |

6827 在暂停时有 23 张归堆牌，距首次达到峰值已展开 2,783 个节点。1,617 个待展开位置中，第 1,184 个位置才是第一个可归堆且距峰值不超过一张的位置。沿原队列逐个预算扫描，5,001–5,548 均未解出，5,549 获胜。相邻上限的一次性搜索核对通过，胜局在 5,549、5,550 和 6,250 的路径及搜索计数相同。从原暂停点实际多展开 134 个节点。

3,000 / 前 20 是保留全部 9 个胜局的组合中展开量最少的，较现有条件多触发 28 次、展开 27,271 个节点。相较完整续搜，它少触发 19 次、少展开 21,231 个节点。87 次续搜均与对应的一次性搜索一致，9 份既有胜局轨迹和新保存的最小上限轨迹精确重跑。报告和最小上限轨迹复跑逐字节一致。该方案在 6851–6900 与现有条件和完整续搜对照，新发牌已核对与此前 3,100 局及训练、回顾发牌隔离。 [逐局回查](../reports/original_queue_gate_widening_6301_6850/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_original_queue_gate_widening --verification reports/selected_retry_budget_holdout_6801_6850/verification.json --output-dir reports/original_queue_gate_widening_6301_6850_reproduction
~~~

### 放宽原队列续搜条件的独立对照

在预留的 6851–6900 逐局实跑原两级筛选、完整原队列续搜、现有 2,000 / 前 20 三种终端命令。3,000 / 前 20 候选用相同的两级筛选路由，在 5,000 节点暂停时以限量快照重新判定，需要时从保留队列续到 6,250。原队列续搜结果与一次性搜索核对，胜局路径和搜索计数精确重跑。

| 方案 | 解出 | 原队列续搜次数 | 额外展开 |
| --- | ---: | ---: | ---: |
| 原两级筛选 | 34/50 | 0 | 0 |
| 现有条件 2,000 / 前 20 | 34/50 | 3 | 2,852 |
| 放宽条件 3,000 / 前 20 | 34/50 | 4 | 3,805 |
| 完整原队列续搜 | 34/50 | 5 | 4,938 |

五个原队列暂停局均核对了前 20 个待展开位置。现有条件续搜 6856、6873、6878。放宽条件再续搜 6882，多展开 953 个节点。两条条件均跳过 6900，完整续搜该局额外展开 1,133 个节点。所有续搜都未带来新增胜局。150 次实际终端运行通过核对，报告和 34 份胜局轨迹复跑逐字节一致。现有原队列条件继续作为运行方案，模型分支的 700 节点终端选项进入下一交付。 [逐局对照](../reports/original_queue_gate_widening_holdout_6851_6900/verification.json)

~~~powershell
python -B -m benchmarks.validate_original_queue_gate_widening --verification reports/original_queue_gate_widening_6301_6850/verification.json --output-dir reports/original_queue_gate_widening_holdout_6851_6900_reproduction
~~~

### 所选队列 700 节点续搜的终端入口

`autoplay.py --fusion-two-stage` 提供独立可选的 `--resume-selected-opening-700`。保有已选队列且首步不同的模型分支追加 700 节点，首步相同则沿所选队列追加全部 1,250 节点。没有保留队列时，若可取得融合首步，沿用 1,250 节点的融合重搜。两个模型补搜选项互斥，可与任一原队列续搜选项组合。

在 6751–6850 上组合现有条件续搜，100 次实际终端结果逐局吻合归档。72 份胜局轨迹逐字节一致并精确重跑，28 个未解出局的已有输出均保留，总展开量为 167,069。6828 的所选队列实际多展开 139 个节点，从第 1 步按累计上限 1,780 重跑。6365 首步相同，从累计 1,080 续到 2,330。搭配完整原队列续搜时，6827 从第 0 步按累计上限 6,250 重跑。原命令和拆分选项的代表局、两种参数顺序的互斥，以及输入路径和硬链接保护均通过。报告复跑逐字节一致。 [终端验收](../reports/autoplay_selected_opening_700/verification.json)

~~~powershell
python -B -m benchmarks.verify_selected_opening_700_cli --verification reports/selected_retry_budget_holdout_6801_6850/verification.json --output reports/autoplay_selected_opening_700_reproduction/verification.json
~~~

### 所选队列 700 节点续搜的桌面入口

「两级筛选」的「模型补搜」可选手动、自动 700 或自动 700/550，默认手动。选项与「按进展自动续搜」独立，求解期间锁定。手动模式保留原有的「续搜已选首步」和「拆分补搜 700/550」。

真实 Tk 窗口在最小宽度核对三个模式可见。6828 自动沿所选队列续到累计上限 1,780 后获胜，实际多展开 139 个节点。保存的轨迹与终端逐字节一致，可从第 1 步精确重跑并完整回放。切换到自动 700/550 也复现该局的拆分结果。6365 两个首步相同，沿同一队列使用全部 1,250 节点。6365 和 6751 补搜耗尽后，窗口保留从发牌起点的两种手动重试。

勾选「按进展自动续搜」并选择自动 700 时，6696 仍沿原队列从 5,000 续到 6,250，胜局从第 0 步保存和回放，轨迹与终端逐字节一致。停止取消在途的 700 节点续搜，换牌会丢弃旧牌局已算出的胜局。新模式、原有手动拆分和自动拆分组合均复跑，各自的窗口报告逐字节一致。 [真实窗口验收](../reports/desktop_selected_opening_700/verification.json)

~~~powershell
python gui.py --seed 6828 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json
python -B -m benchmarks.verify_selected_opening_700_gui --verification reports/autoplay_selected_opening_700/verification.json --output-dir reports/desktop_selected_opening_700_reproduction
~~~

### 所选队列 700 节点终端选项的独立对照

预留的 6901–6950 逐局运行三个已发布的终端方案。两组补搜共用现有的原队列条件，模型分支分别使用 `700/550` 拆分与所选队列 700。每条命令开始前都预置输出文件，核对未解出时文件逐字节保留。原队列条件跳过的牌局也检查完整续搜结果，模型补搜各段以对应合法首步和累计上限从头搜索核对。

| 终端方案 | 解出 | 原队列额外展开 | 模型分支额外展开 | 合计额外展开 |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 38/50 | 0 | 0 | 0 |
| 条件续搜 + 700/550 拆分 | 40/50 | 2,594 | 3,012 | 5,606 |
| 条件续搜 + 只续所选队列 700 | 40/50 | 2,594 | 2,075 | 4,669 |

两组原队列条件均续搜 3 局。6928 多展开 485 个节点后获胜，从第 0 步按累计上限 6,250 精确重跑。两组模型补搜均触发 4 局。6934 的两个首步相同，复用全部 1,250 的追加预算，多展开 50 个节点后获胜，从第 1 步按累计上限 2,330 精确重跑。拆分方案另外在 6932、6935、6939 执行融合重搜，多展开 937 个节点，均未解出。

原队列条件跳过 5 局，完整续搜均未解出，省下 5,034 次展开。150 次实际终端运行覆盖 32 次失败输出保护，报告和 40 份胜局轨迹复跑逐字节一致。此次新发牌与此前 3,150 局及训练、回顾发牌隔离。 [逐局验收](../reports/selected_opening_700_cli_holdout_6901_6950/verification.json)

~~~powershell
python -B -m benchmarks.validate_selected_opening_700_cli_holdout --verification reports/original_queue_gate_widening_holdout_6851_6900/verification.json --terminal reports/autoplay_selected_opening_700/verification.json --output-dir reports/selected_opening_700_cli_holdout_6901_6950_reproduction
~~~

### 两种模型补搜的 150 局配对计时

使用已归档的 6751–6850 和 6901–6950 共 150 局。在同一进程加载冻结模型，使用单线程 CPU，每次从新发牌计时到最后一段搜索结束。模型加载和暖机单列，归档核对和轨迹写入在计时之外。原两级筛选、条件续搜加 700/550、条件续搜加 700 在同一局配对，六轮轮换全部执行顺序。每次均核对胜负、补搜阶段、节点上限、展开量与胜局路径。

| 方案 | 解出 | 150 局总展开 | 整轮 CPU 中位数 | 整轮实际用时中位数 |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 109/150 | 220,068 | 14.445 秒 | 14.483 秒 |
| 条件续搜 + 700/550 拆分 | 112/150 | 243,873 | 16.094 秒 | 16.226 秒 |
| 条件续搜 + 只续所选队列 700 | 112/150 | 239,622 | 15.961 秒 | 16.008 秒 |

相对拆分，700 方案少展开 4,251 个节点。按轮配对，整批 CPU 和实际用时中位节省分别为 0.109 和 0.190 秒，实际用时六轮都更短，节省范围为 0.066–0.928 秒。14 个模型补搜触发局的整局 CPU 和实际用时中位节省为 0.273 和 0.303 秒，单计补搜阶段分别为 0.281 和 0.277 秒。两种方案执行相同的 12 次原队列补搜，该批子集的配对时间差随轮次双向波动。

本机为 Windows 11，Python 3.13.14，PyTorch 2.12.1 CPU 版。导入和配置约用 1.215 秒，加载权重和准备评分器约用 0.856 秒。三个暖机发牌和各轮原始样本均已记录，独立复算通过全部 2,700 次计时组成的 900 组配对。 [计时原始样本和汇总](../reports/selected_opening_700_timing_150_deals/timings.json)

~~~powershell
python -B -m benchmarks.time_selected_opening_700 --verification reports/selected_opening_700_cli_holdout_6901_6950/verification.json --output reports/selected_opening_700_timing_150_deals_reproduction/timings.json
~~~

### 原队列补充触发的短续搜预算

回查 6301–6950 的 100 个原队列暂停。命中现有条件的牌局继续到 6,250。现有条件跳过、峰值年龄在 2,000 至 2,999 的牌局分别尝试 5,500、5,600 和 5,750 的累计上限，并与放宽条件下直接续到 6,250 对照。每档从同一保留队列续搜，并用对应上限的一次性搜索独立核对。

| 原队列方案 | 触发局数 | 补回胜局 | 额外展开节点 |
| --- | ---: | ---: | ---: |
| 完整续搜 | 100 | 10 | 95,584 |
| 现有条件续到 6,250 | 46 | 9 | 39,962 |
| 放宽条件统一续到 6,250 | 76 | 10 | 69,077 |
| 现有条件 + 补充触发续到 5,500 | 76 | 9 | 51,616 |
| 现有条件 + 补充触发续到 5,600 | 76 | 10 | 53,730 |
| 现有条件 + 补充触发续到 5,750 | 76 | 10 | 57,105 |

30 个补充触发局分别核对了三档短续搜，共 90 次。6827 在 5,500 上限时多展开 127 个节点仍未解出，在 5,600 和 5,750 均多展开 134 个节点后获胜，路径与完整续搜一致。5,600 比现有条件多展开 13,768 个节点并多解出 6827，比统一续到 6,250 少展开 15,347 个节点。按保留胜局数、额外展开和较小上限的顺序，冻结 5,600。

完整续搜的 100 局和 10 份既有胜局轨迹均精确核对，报告和两份短续搜轨迹复跑逐字节一致。下一批 6951–7000 已核对与此前 3,200 局及模型训练、回顾发牌隔离。 [逐局回查和冻结方案](../reports/original_queue_short_retry_6301_6950/verification.json)

~~~powershell
python -B -m benchmarks.calibrate_original_queue_short_retry --verification reports/selected_opening_700_cli_holdout_6901_6950/verification.json --output-dir reports/original_queue_short_retry_6301_6950_reproduction
~~~

### 原队列 5,600 短续搜的独立对照

在预留的 6951–7000 逐局实跑原两级筛选、现有条件和完整原队列续搜。现有条件命中仍续到 6,250。对新触发的队列核对 5,600 与一次性搜索一致，再沿同一队列核对 6,250 的完整结果。并列记录放宽条件统一续到 6,250 的结果，以及各条件跳过和各预算耗尽造成的漏解。

| 方案 | 解出 | 原队列续搜次数 | 额外展开节点 |
| --- | ---: | ---: | ---: |
| 原两级筛选 | 35/50 | 0 | 0 |
| 现有条件续到 6,250 | 36/50 | 4 | 2,533 |
| 放宽条件统一续到 6,250 | 36/50 | 7 | 6,196 |
| 现有条件 + 补充触发续到 5,600 | 36/50 | 7 | 4,107 |
| 完整续搜 | 36/50 | 8 | 7,330 |

现有条件在 6975 多展开 18 个节点后获胜，三种其他续搜也保留该胜局。现有条件之外的 6959、6962 和 6990，在 5,600 内共展开 1,574 个节点，在 6,250 内共展开 3,663 个节点，均未解出。短续搜因此比统一续到 6,250 少展开 2,089 个节点，比只用现有条件多展开 1,574 个节点。三条条件均跳过 7000，完整续搜该局也未解出。

150 次实际终端运行、三条短续搜队列及 36 份唯一胜局轨迹均通过核对。报告及轨迹复跑逐字节一致。首批仅有三个补充触发局，下一批在已经核对隔离的 7001–7050 沿用同一候选复测。 [逐局验收](../reports/original_queue_short_retry_holdout_6951_7000/verification.json)

~~~powershell
python -B -m benchmarks.validate_original_queue_short_retry --verification reports/original_queue_short_retry_6301_6950/verification.json --output-dir reports/original_queue_short_retry_holdout_6951_7000_reproduction
~~~

### 原队列 5,600 短续搜的第二批复测

7001–7050 沿用首批冻结的两级筛选路由和短续搜条件。复跑入口先核对 6951–7000 的记录和胜局轨迹，再检查新发牌与此前 3,250 局及模型训练、回顾发牌隔离。两批逐局记录合并后，复算条件跳过、预算漏解和展开量。

| 方案 | 7001–7050 解出 | 该批额外展开 | 6951–7050 解出 | 百局额外展开 |
| --- | ---: | ---: | ---: | ---: |
| 原两级筛选 | 39/50 | 0 | 74/100 | 0 |
| 现有条件续到 6,250 | 40/50 | 1,732 | 76/100 | 4,265 |
| 现有条件 + 补充触发续到 5,600 | 40/50 | 2,612 | 76/100 | 6,719 |
| 放宽条件后统一续到 6,250 | 40/50 | 3,166 | 76/100 | 9,362 |
| 完整续搜 | 40/50 | 4,091 | 76/100 | 11,421 |

第二批 7010 由现有条件触发，多展开 30 个节点后获胜，从第 0 步精确重跑。唯一的补充触发局 7032 在 5,600 内多展开 880 个节点，在 6,250 内多展开 1,434 个节点，两次均未解出。两批所有续搜都只补回 6975 和 7010。现有条件续搜 7 局，四个补充触发局在短预算内共展开 2,454 个节点，完整预算则共展开 5,097 个节点，均未增加胜局。两条候选条件所跳过的牌局在完整续搜内均未解出。

两批合计核对 300 次实际终端运行、四次短续搜和 76 份胜局轨迹，第二批报告及 40 份轨迹复跑逐字节一致。运行方案沿用现有原队列条件，5,600 保留为实验方案。 [百局逐局结果](../reports/original_queue_short_retry_holdout_7001_7050/verification.json)

~~~powershell
python -B -m benchmarks.validate_original_queue_short_retry --verification reports/original_queue_short_retry_6301_6950/verification.json --first-holdout reports/original_queue_short_retry_holdout_6951_7000/verification.json --output-dir reports/original_queue_short_retry_holdout_7001_7050_reproduction
~~~

### 6901–7050 模型分支的两档全首步回查

从三份 50 局终端归档选出 17 个走模型分支且基线未解的发牌。这批发牌用于回查，7051–7100 保留给后续独立验证。每个合法走牌坐标分别从后继牌面搜索至 1,250 和 2,330 个保留节点，沿用默认排序、对称去重和深度 199。对称类只用于统计，类内的每个实际坐标均单独运行。

复算冻结融合模型的八候选名单、20 节点首档、50 节点第二档及两个晋级位。每局核对最终首步和原终端节点数。基线分给最终队列的实际累计上限为 1,080。两档全首步的胜负描述该档预算下的可解性，挑中某个可解首步后是否能在原上限获胜仍需实测。

| 累计上限 | 有可解首步的发牌 | 可解坐标／对称类 | 八候选含可解坐标 | 晋级名单含可解坐标 | 最终已选首步可解 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,250 | 5/17 | 20／5 | 4 | 1 | 0 |
| 2,330 | 7/17 | 55／15 | 7 | 2 | 1 |

在 1,250 档，6955 的可解坐标在八候选之外，6991、7007、7041 的可解坐标未晋级，6932 的可解坐标已晋级但最终选了另一个。到 2,330 档，6934、6935 新增可解首步，全部 7 个可解局的八候选都含可解坐标。6935、6955、6991、7007、7041 止于晋级前，6932 仍止于最终选择。6934 沿原选队列从累计上限 1,080 继续至 2,330，实际追加展开 50 个节点，胜局轨迹与已归档终端解法逐字节一致。

两次扫描各搜索 590 个合法坐标、1,180 次固定预算，并逐条复放 75 条胜局轨迹。独立验收重新核算三份终端归档的入选条件、两档搜索覆盖和筛选分布，确认报告和 75 份胜局轨迹逐字节复现。 [逐局扫描](../reports/model_branch_successors_6901_7050/successors.json) · [独立核验](../reports/model_branch_successors_6901_7050/verification.json)

~~~powershell
python -B -m benchmarks.analyze_model_branch_successors --terminal reports/selected_opening_700_cli_holdout_6901_6950/verification.json --replication reports/original_queue_short_retry_holdout_7001_7050/verification.json --output-dir reports/model_branch_successors_6901_7050_reproduction
~~~

### 固定预算下的首档排序复查

固定 6901–7050 归档中的 17 个模型分支失败局、每局八候选、两个晋级位、20／50 节点探测和 1,250 节点分支总分配。第二档始终使用同一冻结评分。首档比较冻结评分、已归档的暂停价值读出，以及两者等权名次和，平分沿用候选顺序。核对读出的 38 个训练 seed、71 个回顾 seed、150 个来源 seed 和 50 个预留 seed 两两隔离，同时验证冻结模型的训练和校准发牌。

在最终队列实际可用的 1,080 节点上限内，136 个候选中只有三个坐标解出。它们分别是 6932 的坐标 7、7007 的坐标 18 和 7041 的坐标 24。

| 首档评分 | 可解首步晋级 | 最终选中可解首步 | 实际获胜 | 分支展开 | 相对冻结增量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 | 1 | 0 | 0 | 12,824 | 0 |
| 学习价值 | 1 | 0 | 0 | 13,509 | 685 |
| 等权名次融合 | 1 | 0 | 0 | 13,450 | 626 |

三种评分都让 6932 的坐标 7 晋级。冻结和融合最终选坐标 34，学习首档最终选坐标 31。独立重搜冻结方案的两个晋级坐标，坐标 7 获胜，坐标 34 达到节点上限。7007 和 7041 的可解首步在三种评分下均未晋级。保留现行冻结首档。此次回查只覆盖既有失败局，胜局保留和整体胜率留待独立发牌对照。

两次完整运行各复算 136 个固定预算标签和 51 次两级实跑。独立核对各档排序、最终选点和展开量，报告和三份胜局轨迹逐字节一致。 [逐局比较](../reports/model_branch_rankings_6901_7050/comparison.json) · [独立验收](../reports/model_branch_rankings_6901_7050/verification.json)

~~~powershell
python -B -m benchmarks.compare_model_branch_rankings --verification reports/model_branch_successors_6901_7050/verification.json --fit-verification reports/opening_pause_value_folds_4651_5050/verification.json --output-dir reports/model_branch_rankings_6901_7050_reproduction
~~~

### 最终价值评分的独立 50 局对照

使用预留 seed 7051–7100。核对与此前 3,300 个评估 seed、读出的 38 个训练和 71 个回顾 seed，以及冻结模型的训练与校准发牌隔离。每局实跑现有终端基线，使用相同的初始路由、八候选、冻结首档、两个晋级位及 1,250 节点分支总预算。三种方案共用未触发模型分支的结果，均关闭追加补搜。只有两个晋级队列之间的最终评分不同。融合按同局各自降序名次等权相加，单项平分沿用晋级探测顺序，最终平分沿用原八候选顺序。

| 最终评分 | 解出 | 独有胜局 | 基线独有胜局 | 改选局数 | 总展开 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 50 节点评分 | 38/50 | 0 | 0 | 0 | 74,497 |
| 学习 50 节点评分 | 38/50 | 0 | 0 | 1 | 74,090 |
| 等权名次融合 | 38/50 | 0 | 0 | 1 | 74,090 |

50 局中 36 局走首轮路线，10 局续原队列，4 局走模型分支。7054 是学习和融合唯一改选局，从坐标 20 改为 26，最终队列实际展开量从 846 降为 439，两次都达到节点上限。三种方案的胜局集合相同。样本只提供一次改选的开销差异，现行最终评分继续保留。

历史对照 6932 的两个晋级候选在 1,080 节点内分别胜负分明，坐标 7 获胜，坐标 34 耗尽上限。本轮三种最终评分均选坐标 34。历史对照单独记录。两次运行各核对 50 局真实终端基线和 150 份配对结果，独立复算预算、分流、评分名次与配对汇总，完整报告和 38 份轨迹逐字节复现。 [逐局报告](../reports/finalist_value_holdout_7051_7100/comparison.json) · [独立验收](../reports/finalist_value_holdout_7051_7100/verification.json)

~~~powershell
python -B -m benchmarks.compare_finalist_value_holdout --verification reports/model_branch_rankings_6901_7050/verification.json --output-dir reports/finalist_value_holdout_7051_7100_reproduction
~~~

### 两条晋级队列的等额追加对照

回查 6901–7100 的 21 个模型分支基线失败局。用原冻结排序重现八候选和两条晋级队列，核对另一条队列在 20 和 50 节点处的搜索计数与待展开牌面。以原暂停保留队列继续搜索，并逐局用同一累计上限的新搜索核对完整结果。保留现行只续 700 模式的分配，16 局追加 700，5 局因融合首步与已选首步相同追加 1,250。

| 追加路线 | 起始累计上限 | 追加后的累计上限 | 胜局 | 合计实际追加展开 |
| --- | ---: | ---: | --- | ---: |
| 已选队列 | 1,080 | 1,780／2,330 | 6934 | 13,521 |
| 另一晋级队列 | 50 | 750／1,300 | 无 | 12,262 |

继续已选队列在 6934 追加展开 50 个节点，重现原终端胜局轨迹。等额改续另一条队列共少展开 1,259 个节点，遗漏这局且无新增。6932 的坐标 7 在追加 700 时累计上限为 750，仍未解。沿同一队列续到 1,080 精确重现已归档的胜局；累计上限 998 未解，999 解出。这个首步从 50 节点的暂停点至少需要追加 949 个保留节点，比通常分配多 249 个。

两次实跑各核对 21 个暂停、42 次补搜及四个既有终端重试结果。独立用新搜索复算两档胜负和展开量，报告与两份胜局轨迹逐字节一致。正式补搜保留现行路线。 [逐局结果](../reports/other_finalist_retry_6901_7100/comparison.json) · [独立验收](../reports/other_finalist_retry_6901_7100/verification.json)

~~~powershell
python -B -m benchmarks.compare_other_finalist_retry --verification reports/finalist_value_holdout_7051_7100/verification.json --output-dir reports/other_finalist_retry_6901_7100_reproduction
~~~

### 另一晋级队列的 300／950 拆分回查

固定 6901–7100 中同样的 21 个失败模型分支及 1,250 节点的追加上限。5 个融合首步与已选首步相同的牌局均将整笔预算给已选队列。其他局将现行的已选 700、融合首步重搜 550 与候选的已选 300、另一晋级队列 950 配对比较，另保留现行只续 700 作为参照。第一段获胜后即停止。950 取自 6932 已测的 949 节点临界值再加一。

| 方案 | 补回发牌 | 实际追加展开 | 分配节点 | 用于保留新节点 | 未分配 | 已分配但未用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 只续 700 | 6934 | 13,521 | 17,450 | 16,838 | 8,800 | 612 |
| 现行 700／550 | 6934 | 18,560 | 26,250 | 25,638 | 0 | 612 |
| 另一晋级队列 300／950 | 6932、6934 | 18,533 | 26,250 | 25,637 | 0 | 613 |

6932 的第一段继续已选队列至累计上限 1,380，实际展开 389 个节点后暂停。第二段从另一晋级队列的 50 节点暂停点续至累计上限 1,000，实际追加展开 146 个节点并获胜，走法与此前 1,080 档的胜局相同。两种对照均未补回 6932。6934 在三种方案中都沿同一已选队列续到 2,330，实际追加展开 50 个节点，胜局轨迹与终端归档逐字节一致。

两次运行各复现 63 份策略结果和四个历史终端拆分结果。独立复算 69 次不同的阶段搜索、逐局预算和两两胜局差异，报告与两份胜局轨迹逐字节一致。冻结 300／950，下一批独立发牌用相同配置验证。 [逐局对照](../reports/other_finalist_split_6901_7100/comparison.json) · [独立验收](../reports/other_finalist_split_6901_7100/verification.json)

~~~powershell
python -B -m benchmarks.compare_other_finalist_split --verification reports/other_finalist_retry_6901_7100/verification.json --output-dir reports/other_finalist_split_6901_7100_reproduction
~~~

### 另一晋级队列拆分的独立 50 局对照

使用预留 seed 7101–7150，核对与既有 3,350 个评估发牌及模型训练、校准和回顾发牌隔离。不补搜的基线、只续 700 和现行 700／550 逐局实跑真实终端，300／950 使用同一求解器的实验入口。三个补搜方案共用现行原队列触发规则。模型分支遇到相同首步时仍将整笔预算给已选队列；另一晋级队列无法继续时沿用现行拆分。本批胜率仅统计预留的 50 局。

| 方案 | 解出 | 相对基线补回 | 实际追加展开 | 模型补搜未分配 | 模型补搜已分配但未用 |
| --- | ---: | --- | ---: | ---: | ---: |
| 两级筛选基线 | 37/50 | 无 | 0 | — | — |
| 只续 700 | 39/50 | 7114、7141 | 8,746 | 1,100 | 1,006 |
| 现行 700／550 | 39/50 | 7114、7141 | 9,358 | 0 | 1,006 |
| 另一晋级队列 300／950 | 39/50 | 7114、7141 | 9,316 | 0 | 1,006 |

原队列 8 局暂停、6 局触发，共追加展开 5,817 个节点。7114 由这条路线多展开 21 个节点获胜。模型补搜触发 5 局，其中 7141 走相同首步的整笔续搜，多展开 24 个节点获胜。候选在 7102、7139 分别使用另一晋级队列，两局均未解出。三个补搜方案保留全部基线胜局，胜局集合一致。候选比现行拆分少展开 42 个节点，比只续 700 多展开 570 个。

历史控制 6932、6934 原样复现并单列。两次运行各核对 150 次真实终端调用和 200 个配对结果，另用新搜索核对 26 个模型阶段上限。报告、39 份独立胜局轨迹及两份历史轨迹均逐字节一致。现行入口保留，候选继续在下一批独立发牌复测。 [逐局报告](../reports/other_finalist_split_holdout_7101_7150/comparison.json) · [独立验收](../reports/other_finalist_split_holdout_7101_7150/verification.json)

~~~powershell
python -B -m benchmarks.validate_other_finalist_split --verification reports/other_finalist_split_6901_7100/verification.json --output-dir reports/other_finalist_split_holdout_7101_7150_reproduction
~~~

### 另一晋级队列拆分的百局复测

7151–7200 沿用首批冻结配置和原队列触发条件。入口核对 7101–7150 的正式报告、逐局分流和胜局轨迹，再检查新发牌与此前 3,400 个评估 seed 以及训练、校准和回顾发牌隔离。历史控制 6932、6934 继续单列，两批独立发牌按相同四种策略汇总。

| 方案 | 7151–7200 解出 | 该批额外展开 | 7101–7200 解出 | 百局原队列追加展开 | 百局模型追加展开 | 百局合计追加展开 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 两级筛选基线 | 36/50 | 0 | 73/100 | 0 | 0 | 0 |
| 只续 700 | 37/50 | 6,293 | 76/100 | 9,199 | 5,840 | 15,039 |
| 现行 700／550 | 37/50 | 7,823 | 76/100 | 9,199 | 7,982 | 17,181 |
| 另一晋级队列 300／950 | 37/50 | 7,704 | 76/100 | 9,199 | 7,821 | 17,020 |

第二批原队列暂停 8 局，实际续搜 3 局，追加展开 3,382 个节点，均未解出。模型补搜触发 6 局。7162 的已选队列各方案均再展开 8 个节点获胜，候选在追加 300 的第一段即结束，剩余 950 未分配。其余 5 局实际继续另一条晋级队列，均未解出。百局三个补搜方案只补回 7114、7141、7162。候选合计有 7 次续到另一条晋级队列，均未增加胜局，较现行拆分少展开 161 个节点，较只续 700 多展开 1,981 个。

百局模型补搜方面，只续 700、现行拆分、候选分别有 4,400、550、950 个节点未分配，另有 1,645、1,645、1,245 个已分配节点未用。按发牌复算两批共 400 个策略结果、300 次真实终端调用和 77 份独立胜局轨迹。两次第二批运行的报告、38 份该批胜局轨迹及两份历史控制轨迹均逐字节一致。现行补搜保留，300／950 留作历史实验。 [百局逐局汇总](../reports/other_finalist_split_holdout_7151_7200/comparison.json) · [独立验收](../reports/other_finalist_split_holdout_7151_7200/verification.json)

~~~powershell
python -B -m benchmarks.validate_other_finalist_split --verification reports/other_finalist_split_6901_7100/verification.json --first-holdout reports/other_finalist_split_holdout_7101_7150/verification.json --output-dir reports/other_finalist_split_holdout_7151_7200_reproduction
~~~

### 实际最终预算的全首步标签

取 7101–7200 的全部 13 个模型分支，保留已解的 7134、7152 作为基线控制。对 453 个合法首步分别用默认排序、对称去重和深度 199 搜索至 1,080 个保留节点。每个实际坐标单独搜索。结果有 48 个可解坐标、19 个含胜步的对称类，覆盖 9 局。基线在 7134、7152 选中的胜局轨迹与终端归档逐字节一致。

| 固定预算下的结果 | 发牌 |
| --- | --- |
| 基线已选中胜步 | 7134、7152 |
| 有可解首步，八候选未覆盖 | 7102 |
| 八候选已有可解首步，均未晋级 | 7148、7162、7178、7184、7185、7191 |
| 全部合法首步在该预算内均未解 | 7113、7139、7141、7169 |

每局八候选均保存 20／50 节点的暂停牌面、搜索计数和冻结价值，共 104 个标签、208 份牌面。20 节点的全名单及 50 节点的实际晋级位同时保存生产评分，共 130 个记录。另在所有八候选上运行 50 节点评估，供后续研究使用。15 个候选可解，覆盖 8 局，形成 77 个同局胜负配对。若让八候选全量探测到 50 节点再按冻结值取前二，7191 会额外覆盖可解首步。此项仅是离线评分覆盖，未计入胜局，也未计入实际分支预算对照。

两次实跑的报告、标签文件和 48 份获胜轨迹逐字节一致。独立从起点复核 208 个探测上限、完整牌面和 130 个生产评分记录，回放全部胜局，并用既有训练读取器重新计算冻结值。7201–7250 继续预留。 [全首步报告](../reports/matched_opening_labels_7101_7200/successors.json) · [暂停标签](../reports/matched_opening_labels_7101_7200/candidate_pauses.jsonl) · [独立验收](../reports/matched_opening_labels_7101_7200/verification.json)

~~~powershell
python -B -m benchmarks.analyze_matched_opening_labels --verification reports/other_finalist_split_holdout_7151_7200/verification.json --output-dir reports/matched_opening_labels_7101_7200_reproduction
~~~

### 扩充到 74 局的首档价值四折对照

将原 38 局、第一批扩充的 23 局和 7101–7200 归档的 13 局合并。74 个发牌与 91 个历史回顾发牌及预留 7201–7250 互斥。按发牌和八候选中是否有胜步分层分成四折，含胜步的 22 个发牌按 6、6、5、5 分布。冻结共享编码器、八候选、20／50 节点探测、两个晋级位和最终评分。只训练首档价值线性读出。每折在其他三折分别拟合平衡二分类和同局成对排序，并在留出的发牌上对照冻结首档实搜。

| 首档评分 | 折外胜局 | 可解首步晋级的局数 | 相对冻结新增 | 相对冻结丢失 | 分支展开节点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 | 8 | 10 | 0 | 0 | 50,121 |
| 平衡二分类 | 6 | 9 | 2 | 4 | 51,597 |
| 同局成对排序 | 8 | 12 | 3 | 3 | 50,012 |

成对排序补回 4687、5719、5785，漏掉冻结解出的 4701、5734、7134。在最新 13 局中，两种学习评分均保留 7152，均漏掉 7134。用于独立对照的学习方法按折外胜局、基线丢失、晋级覆盖、展开量和固定顺序选择。其中成对排序以折外胜局数领先另一种学习方法。用全部 74 个训练发牌重新拟合所选首档读出。现行两级筛选仍使用冻结评分。

两次运行各实搜 222 个折外策略结果，报告与导出读出逐字节一致。独立复算 9 份拟合权重、全部晋级和最终选择，另重搜 164 个不同的已选队列并回放 15 份独立胜局轨迹。 [四折报告](../reports/matched_opening_pause_value_folds_4651_7200/comparison.json) · [冻结读出](../reports/matched_opening_pause_value_folds_4651_7200/readouts.json) · [独立验收](../reports/matched_opening_pause_value_folds_4651_7200/verification.json)

~~~powershell
python -B -m benchmarks.train_matched_opening_pause_values --previous-fit-verification reports/opening_pause_value_extension_4651_5900/verification.json --labels-verification reports/matched_opening_labels_7101_7200/verification.json --output-dir reports/matched_opening_pause_value_folds_4651_7200_reproduction
~~~

### 扩充首档价值读出的独立 50 局对照

7201–7250 与此前 3,450 个评估发牌、两份读出的训练／回顾发牌及冻结模型训练与校准发牌隔离。三组沿用真实终端的初始路由、八候选、20／50 节点探测、两个晋级位以及冻结的最终评分，均关闭追加补搜。只有 20 节点的晋级评分不同。每局由真实终端生成基线，学习读出在同一求解器的实验入口实跑。

| 首档评分 | 解出 | 相对冻结新增／丢失 | 分支展开 | 总展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 | 38/50 | 0／0 | 242 | 68,766 |
| 61 局平衡二分类读出 | 38/50 | 0／0 | 230 | 68,754 |
| 74 局同局成对读出 | 38/50 | 0／0 | 230 | 68,754 |

35 局走首轮通道，14 局走原队列，只有 7236 触发模型分支。该局八候选在 1,080 节点内有 4 个可解首步。冻结晋级坐标 13、6 并选中 6，61 局读出晋级 13、33，74 局读出晋级 33、15。两份学习读出最终均选中 33 并获胜，胜局路径完全相同。最新读出的晋级位只覆盖 1 个可解首步，其他两种评分各覆盖 2 个。现行入口继续使用冻结评分，下一组将原样复测。

两次完整运行分别核对 50 次真实终端基线及 150 个配对结果，报告及 39 份胜局轨迹逐字节一致。独立复搜八候选的固定预算结果、12 个不同的暂停上限，并从暂停牌面重算两级评分。 [独立逐局对照](../reports/matched_opening_value_holdout_7201_7250/comparison.json) · [独立验收](../reports/matched_opening_value_holdout_7201_7250/verification.json)

~~~powershell
python -B -m benchmarks.compare_matched_opening_value_holdout --verification reports/matched_opening_pause_value_folds_4651_7200/verification.json --output-dir reports/matched_opening_value_holdout_7201_7250_reproduction
~~~

### 扩充首档价值读出的百局复测

7251–7300 使用首批冻结的两个读出和相同的两级搜索配置。入口核对 7201–7250 的正式报告、模型引用、逐局胜负和胜局轨迹，再校验新发牌与此前 3,500 个评估发牌及各训练、校准和回顾分区隔离。

| 首档评分 | 7251–7300 解出 | 该批总展开 | 7201–7300 解出 | 百局总展开 | 百局相对冻结展开差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 | 37/50 | 74,740 | 75/100 | 143,506 | 0 |
| 61 局平衡二分类 | 37/50 | 74,868 | 75/100 | 143,622 | +116 |
| 74 局同局成对 | 38/50 | 74,213 | 76/100 | 142,967 | −539 |

第二批 5 局触发模型分支，两份学习读出均改变了这 5 局的晋级顺序或名单。7297 的冻结首档晋级 11、27，最终选中未解的 11；61 局读出晋级 8、2，最终选中未解的 2；74 局读出晋级两个都可解的坐标 32、27，最终选中 27，沿该队列获得 95 步胜局。这局的分支展开从 661 降至 147。

百局触发 6 个模型分支，7236、7297 的八候选含可解首步，三种方案均在这两局晋级至少一个可解首步。61 局和 74 局读出分别改变 5 局和 6 局的最终首步。74 局读出的胜局集合包含全部 75 局基线胜局并新增 7297，较 61 局读出少展开 655 个节点。下一批独立发牌将继续原样确认三种首档评分。

两次第二批实跑各核对 50 次真实终端基线和 150 个配对结果，报告和 38 份胜局轨迹逐字节一致。独立复搜 40 个固定预算首步和 61 个不同的暂停上限，合并复算 300 个策略结果并回放两批 77 份轨迹。 [百局配对结果](../reports/matched_opening_value_holdout_7251_7300/comparison.json) · [独立验收](../reports/matched_opening_value_holdout_7251_7300/verification.json)

~~~powershell
python -B -m benchmarks.compare_matched_opening_value_holdout --verification reports/matched_opening_pause_value_folds_4651_7200/verification.json --first-holdout reports/matched_opening_value_holdout_7201_7250/verification.json --output-dir reports/matched_opening_value_holdout_7251_7300_reproduction
~~~

### 扩充首档价值读出的 150 局独立确认

7301–7350 使用前两批冻结的同一读出、初始路由和两级探测配置。入口核对 7201–7250 和 7251–7300 的正式报告、模型引用、逐局结果及胜局轨迹，复算此前百局汇总，并核对第三批与此前 3,550 个评估发牌及模型的训练、校准和回顾分区隔离。

| 首档评分 | 7301–7350 解出 | 该批总展开 | 7201–7350 解出 | 三批总展开 | 三批相对冻结展开差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 | 37/50 | 74,983 | 112/150 | 218,489 | 0 |
| 61 局平衡二分类 | 37/50 | 74,879 | 112/150 | 218,501 | +12 |
| 74 局同局成对 | 37/50 | 74,853 | 113/150 | 217,820 | −669 |

第三批有 5 个模型分支，只有 7301 的八候选含一个在 1,080 节点内可解的首步，三个方案均未将它送入晋级名单，最终均选择坐标 8。三批共触发 11 个模型分支，三种评分都在 7236 和 7297 晋级至少一个可解首步。61 局和 74 局读出分别改变了 7 局和 9 局的最终首步。74 局读出保留全部 112 个冻结胜局，并独有 7297，较 61 局读出少展开 681 个节点。下一步用显式试用入口复现这组已验证结果。

第三批报告和 37 份胜局轨迹逐字节复跑一致。两次第三批实跑各核对 50 次真实终端基线和 150 个策略结果；另用新搜索核对 40 个固定预算首步与 59 个不同的暂停上限。合并三批独立复算 450 个策略结果并回放 114 份轨迹。 [150 局配对结果](../reports/matched_opening_value_holdout_7301_7350/comparison.json) · [独立验收](../reports/matched_opening_value_holdout_7301_7350/verification.json)

~~~powershell
python -B -m benchmarks.compare_matched_opening_value_holdout --verification reports/matched_opening_pause_value_folds_4651_7200/verification.json --first-holdout reports/matched_opening_value_holdout_7201_7250/verification.json --second-holdout reports/matched_opening_value_holdout_7251_7300/verification.json --output-dir reports/matched_opening_value_holdout_7301_7350_reproduction
~~~

### 首档成对读出的终端试用入口

`--opening-first-probe-readout FIT_VERIFICATION` 与 `--fusion-two-stage` 同用。入口从已验收的 74 局拟合记录取出权重，核对报告引用、接受的权重 SHA-256 及共享编码器。它只在 20 节点探测后改变晋级评分。冻结 50 节点评分、首步分流、搜索限额和补搜按原规则运行。终端显示试用评分及权重指纹。

7201–7350 的 150 次真实终端运行逐局匹配成对读出归档，113 个胜局的轨迹逐字节一致，37 个未解局的已有输出均保留。累计展开量为 217,820。7297 由首步坐标 27 进入搜索，从第 1 步按 1,080 节点精确重现 95 步解法。无参数的 13 个终端对照覆盖全部 11 个模型分支及其余两条初始路线。

7297 组合两种模型补搜均在原预算内获胜。7257 实际触发两种补搜，只续 700 和固定拆分分别追加展开 339、701 个节点。7114 搭配原队列条件续搜，在 6,250 上限内再展开 21 个节点获胜。16 种无效输入都保留已有输出，涵盖不兼容参数、篡改或重新计算摘要后的权重、审核记录、报告和权重自身及各自的硬链接。两次完整验收报告逐字节一致。 [终端验收记录](../reports/opening_first_probe_readout_cli/verification.json)

~~~powershell
python -B -m benchmarks.verify_opening_first_probe_readout_cli --verification reports/matched_opening_value_holdout_7301_7350/verification.json --output-dir reports/opening_first_probe_readout_cli_reproduction
~~~

### 首档成对读出的终端独立对照

7351–7400 逐局运行默认冻结首档和显式成对读出命令。两组共用初始路由、两级预算和最终冻结评分，均关闭追加补搜。新发牌与此前 3,600 个评估发牌及训练、校准、回顾发牌隔离。终端验收同时核对 7201–7350 的逐局归档和已发布试用参数的复现结果，按发牌合并两种评分的胜局和展开量。

| 发牌范围 | 冻结首档解出 | 成对读出解出 | 冻结首档展开量 | 成对读出展开量 |
| --- | ---: | ---: | ---: | ---: |
| 7351–7400 | 43/50 | 43/50 | 50,923 | 51,168 |
| 7201–7400 | 155/200 | 156/200 | 269,412 | 268,988 |

新批次有 3 局触发模型分支并改选首步，两种设置解出同样的 43 局，成对读出多展开 245 个节点。合计 200 局中有 14 局触发模型分支，其中 12 局改选首步。成对读出保留全部冻结首档胜局，单独解出 7297，累计少展开 424 个节点。

独立复跑的 100 次终端调用得到逐字节相同的报告和 43 份胜局轨迹。每次运行中，两组各有 7 次未解并均保留已有输出。汇总独立复算 400 个求解结果并精确重跑 157 份胜局轨迹。 [逐局对照](../reports/opening_first_probe_readout_cli_holdout_7351_7400/comparison.json) · [独立核验](../reports/opening_first_probe_readout_cli_holdout_7351_7400/verification.json)

~~~powershell
python -B -m benchmarks.compare_opening_first_probe_readout_cli --verification reports/opening_first_probe_readout_cli/verification.json --output-dir reports/opening_first_probe_readout_cli_holdout_7351_7400_reproduction
~~~

### 首档成对读出的桌面试用入口

`gui.py --opening-first-probe-readout FIT_VERIFICATION` 与 `--fusion-tail-routed` 同用，复用终端的拟合记录和权重核验。试用启动时，两级筛选按钮和求解状态显示「两级筛选（成对读出）」。窗口中的「融合分流求解」仍沿用原评分，省略试用参数时两级筛选也使用冻结评分。

真实 Tk 窗口中，`7297` 的冻结对照在所选队列上限 1,080 时未解。成对读出生成与终端逐字节一致的 95 步轨迹，累计展开 3,149 个节点，从第 1 步精确重跑。`7201` 的首轮和 `7114` 的原始队列自动续搜也生成与终端一致的轨迹。`7257` 验证手动补搜入口、失败时禁用保存，以及自动 700 和 700/550 的最终预算和展开量。

拟合核验记录、报告及权重的同路径和硬链接共通过 12 次 trace 与存档写入拒绝检查。还验证了缺少路由参数、缺失或格式错误的拟合记录、直接传入权重、修改权重这 5 种启动错误。 [桌面验收记录](../reports/opening_first_probe_readout_gui/verification.json)

~~~powershell
python -B -m benchmarks.verify_opening_first_probe_readout_gui --terminal-verification reports/opening_first_probe_readout_cli/verification.json --output-dir reports/opening_first_probe_readout_gui_reproduction
~~~

### 首档成对读出的 250 局终端复测

在预留 7401–7450 用两种终端命令逐局配对，沿用同一权重、首轮路由、两级预算和最终冻结评分。两组关闭自动补搜，并在每次调用前写入待保护内容。新发牌与此前 3,650 个评估发牌、读出训练和回顾发牌、模型训练及校准清单隔离。

逐局回查模型分支的合法首步坐标、首档分数、进入第二档的队列顺序和最终首步。回查重跑与真实终端逐局核对预算和计数，并用两种评分的共同暂停牌面核对搜索路径。共享的第二档队列使用相同冻结评分。验收从五批逐局结果独立复算 250 局对照，重跑归档胜局并核对复跑文件。

| 发牌范围 | 冻结首档解出 | 成对读出解出 | 冻结首档展开量 | 成对读出展开量 |
| --- | ---: | ---: | ---: | ---: |
| 7401–7450 | 34/50 | 34/50 | 87,852 | 88,055 |
| 7201–7450 | 189/250 | 190/250 | 357,264 | 357,043 |

新批次触发 10 个模型分支，成对读出让 9 局的第二档队列成员发生变化，并让 6 局改选最终首步。这 6 局均未解出。两种设置都从坐标 36 解出 7401。新批次成对读出多展开 203 个节点。合并后 24 局触发模型分支，18 局改选最终首步。成对读出保留全部冻结胜局，唯一新增胜局仍是 7297，累计少展开 221 个节点。 [逐局对照](../reports/opening_first_probe_readout_cli_holdout_7401_7450/comparison.json) · [独立核验](../reports/opening_first_probe_readout_cli_holdout_7401_7450/verification.json)

两次实跑的报告和 34 份新胜局轨迹逐字节一致，两组各 16 个未解调用均保留已有输出。独立核验复算了 500 个求解结果，精确重跑合计 191 份胜局轨迹。

~~~powershell
$terminal = 'reports/opening_first_probe_readout_cli/verification.json'
$previous = 'reports/opening_first_probe_readout_cli_holdout_7351_7400/verification.json'
$primary = 'reports/opening_first_probe_readout_cli_holdout_7401_7450'
$copy = 'reports/opening_first_probe_readout_cli_holdout_7401_7450_reproduction'
python -B -m benchmarks.compare_opening_first_probe_readout_cli --verification $terminal --previous-holdout $previous --output-dir $copy
python -B -m benchmarks.verify_opening_first_probe_cli_replication --comparison "$copy/comparison.json" --reproduction "$primary/comparison.json" --output "$copy/verification.json"
~~~

### 终端两批复测的全首步回查

从 7351–7450 的两份终端归档取全部 13 个模型分支，逐一搜索 448 个合法首步。固定默认搜索排序、对称去重和深度 199，按当时分给最终队列的 1,080 节点搜索每个坐标。同一对称类的坐标仍分别实搜。共有 5 局、28 个坐标可解，覆盖 10 个对称类。两种设置的 26 个最终选择均与终端的首步、计数及胜路一致。

| 1,080 节点下的结果 | 冻结首档 | 成对读出 |
| --- | --- | --- |
| 已解 | 7401 | 7401 |
| 有可解首步，八候选未覆盖 | 7430 | 7430 |
| 八候选已有可解首步，均未晋级 | 7438、7441 | 7423、7438、7441 |
| 可解首步已晋级，最终选了另一条队列 | 7423 | — |
| 在此上限内无可解首步 | 8 局 | 8 局 |

7423 的可解首步 7 在冻结首档列第二并晋级，在成对读出列第三。7438 的可解首步 32 在冻结首档列第八，在成对读出列第三。7441 的可解首步 5 分别列第六、第七。7430 的唯一可解坐标 26 与入围的一个未解坐标同属一类，说明覆盖统计需要核对实际坐标。

两次全量实跑的报告与 28 份胜局轨迹逐字节一致，全部胜路和节点计数均精确重跑。下一步比较两种首档评分各自使用两个和三个晋级位的实际结果。增加一个晋级位后，需按降低后的 1,050 节点重新核对胜步。预留 7451–7500 未参与本轮。 [逐局回查](../reports/opening_first_probe_readout_cli_successors_7351_7450/successors.json) · [独立核验](../reports/opening_first_probe_readout_cli_successors_7351_7450/verification.json)

~~~powershell
$primary = 'reports/opening_first_probe_readout_cli_successors_7351_7450'
$copy = 'reports/opening_first_probe_readout_cli_successors_7351_7450_reproduction'
python -B -m benchmarks.analyze_opening_first_probe_cli_successors --verification reports/opening_first_probe_readout_cli_holdout_7401_7450/verification.json --output-dir $copy
python -B -m benchmarks.analyze_opening_first_probe_cli_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 两种首档与两个或三个晋级位的交叉对照

取 7201–7450 中全部 24 个历史模型分支。在每局固定八候选、20／50 节点探测、最终冻结评分与 1,250 节点总分支预算，交叉比较两种首档评分和两个或三个晋级位。第三个晋级位多分配 30 个探测节点，最终队列累计上限从 1,080 降到 1,050。八候选逐个按两个上限实搜，并将四种配置实际选择的队列与新队列搜索比较。

| 首档 | 晋级位 | 有可解队列晋级 | 实际解出 | 分支展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 | 2 | 4 | 2 | 17,016 |
| 冻结 | 3 | 4 | 2 | 16,714 |
| 74 局成对读出 | 2 | 3 | 3 | 16,795 |
| 74 局成对读出 | 3 | 5 | 4 | 15,962 |

成对读出使用三个晋级位后，从首步 7 解出 7423 的 108 步解法，保留 7236、7297、7401，分支累计少展开 833 个节点。7438 的首步 32 晋级且在 1,050 节点内可解，最终冻结评分仍选择首步 20。冻结首档使用三个晋级位后解出原有两局，分支累计少展开 302 个节点。7451–7500 保留作独立对照。

独立验收核对 384 次固定上限搜索、96 个最终选择和 48 个与终端归档匹配的两晋级结果。报告及 10 份胜局轨迹逐字节一致，全部轨迹精确重跑。 [逐局对照](../reports/matched_opening_finalist_counts_7201_7450/comparison.json) · [独立核验](../reports/matched_opening_finalist_counts_7201_7450/verification.json)

~~~powershell
$primary = 'reports/matched_opening_finalist_counts_7201_7450'
$copy = 'reports/matched_opening_finalist_counts_7201_7450_reproduction'
python -B -m benchmarks.compare_matched_opening_finalist_counts --verification reports/opening_first_probe_readout_cli_successors_7351_7450/verification.json --output-dir $copy
python -B -m benchmarks.compare_matched_opening_finalist_counts --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 成对三晋级的独立 50 局对照

开始前固定预留发牌 7451–7500，核对与此前 3,700 个评估发牌、拟合与回顾发牌、模型训练及校准清单的隔离。冻结两晋级和成对两晋级通过现有终端入口实跑。成对三晋级复用同一个分流和首步探测求解器，在实验脚本中把晋级位设为三个。三组沿用 5,000 节点总预算与 1,250 节点分支预算，关闭补搜。正常续搜时，两个及三个晋级位分别给最终队列留下 1,080、1,050 节点。

| 配置 | 解出 | 展开节点 |
| --- | ---: | ---: |
| 冻结两晋级 | 39/50 | 67,465 |
| 成对两晋级 | 39/50 | 67,920 |
| 成对三晋级 | 39/50 | 67,751 |

三种设置解出的是同一批发牌。5 局进入模型分支，成对三晋级相较成对两晋级在 7473、7480、7489 改选了最终首步。只有 7480 的八候选包含可解首步，在两个上限内都有同样的 4 个可解坐标。三组分别从首步 23、19、33 解出 7480。成对三晋级相较成对两晋级少展开 169 个节点，相较冻结两晋级多展开 286 个节点。下一批会按相同配置复测，7501–7550 留作独立发牌。

每次完整运行分别核对 100 次真实终端调用与 50 次三晋级搜索。两次报告和 41 份胜局轨迹逐字节一致，轨迹均精确重跑。另核对 80 次候选的固定上限搜索和三组各 11 次未解时保留已有输出。 [逐局对照](../reports/matched_opening_finalist_holdout_7451_7500/comparison.json) · [独立核验](../reports/matched_opening_finalist_holdout_7451_7500/verification.json)

~~~powershell
$primary = 'reports/matched_opening_finalist_holdout_7451_7500'
$copy = 'reports/matched_opening_finalist_holdout_7451_7500_reproduction'
python -B -m benchmarks.compare_matched_opening_finalist_holdout --verification reports/matched_opening_finalist_counts_7201_7450/verification.json --output-dir $copy
python -B -m benchmarks.compare_matched_opening_finalist_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 成对三晋级的独立百局复测

固定同一权重、路由与分支预算，用 7501–7550 复跑三种配置。开始前核对新发牌与此前 3,750 个评估发牌、模型训练和校准、读出拟合和回顾发牌的隔离。两种现有设置通过真实终端执行，三晋级在同一搜索器内运行。合并两批时独立复算 300 个求解结果，对模型分支核对两个最终预算下的可解坐标，并重跑合并范围内的全部归档胜局。

| 配置 | 7501–7550 解出 | 7501–7550 展开 | 7451–7550 解出 | 7451–7550 展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结两晋级 | 37/50 | 72,906 | 76/100 | 140,371 |
| 成对两晋级 | 36/50 | 73,193 | 75/100 | 141,113 |
| 成对三晋级 | 36/50 | 73,135 | 75/100 | 140,886 |

新增批次有 6 局进入模型分支，百局合计 11 局。两种成对设置解出相同的 75 局。成对三晋级在百局中比成对两晋级少展开 227 个节点，比冻结两晋级多展开 515 个节点。1,050 节点上限保留了 11 局八候选在 1,080 节点下的全部可解坐标。

7547 的可解坐标为 21、30、25。冻结两晋级选中 21 并获胜，成对两晋级和三晋级都让 30 晋级，最终分别选择 13 和 1，均未解出。成对三晋级继续保留为实验配置。下一步固定晋级名单，回查哪些最终评分能用现有预算选回可解首步。

两次复测的报告和 37 份新胜局轨迹逐字节一致，三组分别有 13、14、14 次未解并保留已有输出。百局验收独立复算 300 个求解结果和 176 次固定上限搜索，精确重跑 78 份胜局轨迹。 [逐局与百局对照](../reports/matched_opening_finalist_holdout_7501_7550/comparison.json) · [独立核验](../reports/matched_opening_finalist_holdout_7501_7550/verification.json)

~~~powershell
$primary = 'reports/matched_opening_finalist_holdout_7501_7550'
$copy = 'reports/matched_opening_finalist_holdout_7501_7550_reproduction'
$previous = 'reports/matched_opening_finalist_holdout_7451_7500/verification.json'
python -B -m benchmarks.compare_matched_opening_finalist_holdout --verification reports/matched_opening_finalist_counts_7201_7450/verification.json --previous-holdout $previous --output-dir $copy
python -B -m benchmarks.compare_matched_opening_finalist_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 固定成对晋级名单的最终评分

取 7201–7550 已归档的全部 35 个模型分支。对成对两晋级和成对三晋级分别固定原晋级名单，重跑 20／50 节点探测。只改变最终队列排序，比较 50 节点冻结分数、20 节点成对名次和两者等权名次和。各阶段同分时沿用八候选的原顺序。两组继续按 1,080 或 1,050 节点搜最终队列。

| 晋级位 | 最终规则 | 解出局数 | 相对本组冻结新增 | 相对本组冻结损失 | 分支展开 |
| ---: | --- | ---: | --- | --- | ---: |
| 2 | 50 节点冻结 | 4 | — | — | 24,084 |
| 2 | 20 节点成对名次 | 5 | 7547 | — | 22,360 |
| 2 | 等权名次和 | 4 | — | — | 23,604 |
| 3 | 50 节点冻结 | 5 | — | — | 23,024 |
| 3 | 20 节点成对名次 | 5 | 7547 | 7423 | 21,917 |
| 3 | 等权名次和 | 4 | — | 7423 | 23,358 |

20 节点名次在两个宽度下都从首步 30 解出 7547 的 100 步解法。7297 改从首步 32 获胜，7401 仍从 36 获胜。三晋级时，冻结评分从 7 解出 7423，另两种排序均选了 11。7438 的可解首步 32 在三晋级名单中，三种最终排序都选了 20。选定成对两晋级沿用首档名次作为下一批的验证候选，第二档仍运行原预算以隔离评分影响。7551–7600 保持预留。

验收逐局核对 70 个原归档对照、210 个最终选择和 112 个去重后的固定上限新搜索。两次报告及 15 份胜局轨迹逐字节一致，全部轨迹精确重跑。 [逐局对照](../reports/matched_opening_final_scores_7201_7550/comparison.json) · [独立核验](../reports/matched_opening_final_scores_7201_7550/verification.json)

~~~powershell
$primary = 'reports/matched_opening_final_scores_7201_7550'
$copy = 'reports/matched_opening_final_scores_7201_7550_reproduction'
python -B -m benchmarks.compare_matched_opening_final_scores --verification reports/matched_opening_finalist_holdout_7501_7550/verification.json --output-dir $copy
python -B -m benchmarks.compare_matched_opening_final_scores --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 成对两晋级沿用首档名次的独立 50 局

固定预留 7551–7600，并核验与此前 3,800 个评估发牌、读出拟合与回顾、模型训练及校准清单的隔离。冻结两晋级和现有成对两晋级从真实终端运行。候选在同一求解器内执行两档探测，也计算 50 节点冻结分数，按 20 节点成对名次选择最终队列。三组共用初始路由、5,000 节点总上限、1,250 节点分支上限和正常续搜时的 1,080 节点所选上限，关闭补搜。

| 配置 | 解出 | 展开节点 |
| --- | ---: | ---: |
| 冻结两晋级 | 38/50 | 71,528 |
| 现有成对两晋级 | 39/50 | 71,474 |
| 成对两晋级沿用首档名次 | 37/50 | 72,821 |

7 局进入模型分支，候选保持现有成对设置的全部晋级名单，并在 6 局改选最终首步。7551 的现有成对设置从 14 获胜，候选选择 35。7570 的两个现有设置都从 21 获胜，候选选择 6。固定预算新搜索确认，现有成对设置在这两局的晋级名单各有一个可解队列。候选比现有成对设置多展开 1,347 个节点，继续保留为实验配置。

两次完整运行均执行 100 次真实终端调用和 50 次候选搜索。报告和 39 份胜局轨迹逐字节一致，全部轨迹精确重跑。另核对 14 次晋级队列固定预算搜索，三组分别有 12、11、13 次未解并保留已有输出。 [逐局对照](../reports/matched_opening_final_rank_holdout_7551_7600/comparison.json) · [独立核验](../reports/matched_opening_final_rank_holdout_7551_7600/verification.json)

~~~powershell
$primary = 'reports/matched_opening_final_rank_holdout_7551_7600'
$copy = 'reports/matched_opening_final_rank_holdout_7551_7600_reproduction'
python -B -m benchmarks.compare_matched_opening_final_rank_holdout --verification reports/matched_opening_final_scores_7201_7550/verification.json --output-dir $copy
python -B -m benchmarks.compare_matched_opening_final_rank_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 实际晋级队列的 50 节点暂停标签

重现 7201–7600 全部 42 个模型分支中的两种终端晋级名单。保存 50 节点暂停时用于打分的牌面、节点身份、两组实际冻结分数与晋级位置。每条队列继续到 1,080 节点，并和从同一首步新建的固定预算搜索逐项对照。两组共计 168 次晋级记录，按发牌与实际坐标去重后有 142 条标签。

| 队列来源 | 标签数 | 可解标签 | 同局同时含胜负队列 | 同局胜负对 |
| --- | ---: | ---: | ---: | ---: |
| 冻结两晋级 | 84 | 10 | 8 局 | 8 |
| 成对两晋级 | 84 | 9 | 5 局 | 5 |
| 合并去重 | 142 | 15 | 9 局 | 23 |

7547 的冻结设置选中胜步 21，成对设置晋级胜步 30，最终选择 13。7551 的胜步 14 同时入围，冻结设置选择 10，成对设置选择 14。7570 的胜步 21 为两种设置共同选中，成对设置晋级的 6 在固定预算内未解。

按发牌划分四折，验证折分别含 11、11、10、10 局，其中含同局胜负对的发牌为 3、2、2、2 局。独立核验对照 84 个终端选择，逐行重建 142 份暂停牌面和对应结果，并精确重跑 15 份胜局轨迹。两次报告、数据文件和轨迹逐字节一致。7601–7650 保留为独立验证发牌。 [数据清单](../reports/matched_finalist_pause_labels_7201_7600/comparison.json) · [暂停标签](../reports/matched_finalist_pause_labels_7201_7600/finalist_pauses.jsonl) · [独立核验](../reports/matched_finalist_pause_labels_7201_7600/verification.json)

~~~powershell
$primary = 'reports/matched_finalist_pause_labels_7201_7600'
$copy = 'reports/matched_finalist_pause_labels_7201_7600_reproduction'
python -B -m benchmarks.build_matched_finalist_pause_labels --verification reports/matched_opening_final_rank_holdout_7551_7600/verification.json --output-dir $copy
python -B -m benchmarks.build_matched_finalist_pause_labels --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 合并 92 局的最终价值读出四折验证

合并 5601–5950 已验收的 50 个模型分支与 7201–7600 的 42 个模型分支，共 242 条标签。较早的 100 条来自冻结首档晋级的队列，新增的 142 条来自两种首档实际晋级队列的并集。两批都使用 50 节点暂停牌面和 1,080 节点胜负结果，共有 16 局提供 30 个同局胜负对。按发牌与批次分层四折，每折用其他三折拟合同局胜负排序。共享编码器和原价值头冻结，只更新复制的线性读出。7601–7650 保持预留。

在每个验证折上实际运行冻结首档和成对首档。每种首档均比较现有 50 节点冻结评分及该折拟合读出，沿用同一八候选、两档探测、两个晋级位及最终预算。两种最终评分保持实际晋级名单和暂停牌面一致，所选队列另以固定上限的新搜索核对。

| 首档评分 | 冻结终选解出 | 折外读出解出 | 冻结终选分支展开 | 折外读出分支展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结首档 | 12/92 | 10/92 | 61,701 | 63,143 |
| 成对首档 | 13/92 | 13/92 | 62,618 | 62,620 |

使用冻结首档时，新读出新增 5844、7423、7568，损失 5764、5812、5813、7401、7480。使用成对首档时，新读出补回 7547，损失 7401，累计多展开 2 个节点。每折留出 23 局，均含 4 个提供胜负对的独立发牌。用全部 92 局拟合的最终读出固定供下一批成对首档配对验证。

两次报告、读出及 26 份胜局轨迹逐字节一致。独立复核重新拟合四个折内读出和一个全量读出，核对 368 个折外最终选择并精确重跑胜局。 [逐局报告](../reports/matched_finalist_readout_5601_7600/comparison.json) · [独立核验](../reports/matched_finalist_readout_5601_7600/verification.json)

~~~powershell
$primary = 'reports/matched_finalist_readout_5601_7600'
$copy = 'reports/matched_finalist_readout_5601_7600_reproduction'
$legacy = 'reports/opening_finalist_readouts_5601_5950/verification.json'
$recent = 'reports/matched_finalist_pause_labels_7201_7600/verification.json'
python -B -m benchmarks.train_matched_finalist_readout --verification $recent --legacy-verification $legacy --output-dir $copy
python -B -m benchmarks.train_matched_finalist_readout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 锁定最终价值读出的独立 50 局

在 7601–7650 上对照冻结两晋级、成对首档加冻结终选及成对首档加 92 局最终读出。两种现有配置通过真实终端运行。候选从已验收归档加载固定权重，只在 50 节点暂停时改变最终读出，保持成对首档、晋级名单和 1,080 节点最终上限。三组适用 5,000 节点总预算并关闭补搜。运行前核对权重摘要及新发牌与拟合、回顾和此前 3,850 个评估发牌的隔离。

| 配置 | 解出 | 展开节点 |
| --- | ---: | ---: |
| 冻结两晋级 | 40/50 | 60,783 |
| 成对首档加冻结终选 | 40/50 | 60,784 |
| 成对首档加锁定最终读出 | 40/50 | 60,784 |

三种配置解出同一批 40 局。7624、7646 是仅有的两个模型分支。两种成对配置逐局选中相同的首步 35 和 19，两个晋级名单中的四条队列在 1,080 节点内均未解。固定权重将在 7651–7700 继续复测，以增加实际进入最终评分的样本。

两次运行的报告和 40 份胜局轨迹逐字节一致。独立验收重建模型分支的 4 份 50 节点暂停牌面，用锁定权重复算分数，并核对 4 次晋级队列固定预算搜索及三组各 10 次未解时保留已有输出。 [逐局对照](../reports/matched_finalist_readout_holdout_7601_7650/comparison.json) · [独立核验](../reports/matched_finalist_readout_holdout_7601_7650/verification.json)

~~~powershell
$primary = 'reports/matched_finalist_readout_holdout_7601_7650'
$copy = 'reports/matched_finalist_readout_holdout_7601_7650_reproduction'
python -B -m benchmarks.compare_matched_finalist_readout_holdout --verification reports/matched_finalist_readout_5601_7600/verification.json --output-dir $copy
python -B -m benchmarks.compare_matched_finalist_readout_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 锁定最终价值读出的独立百局复测

在 7651–7700 复跑同样的三组配置。沿用锁定的 92 局最终读出、成对首档、两晋级和 1,080 节点最终上限。两种现有设置逐局从真实终端运行。开始前核对新发牌与此前 3,900 个评估发牌及模型训练、校准、读出拟合和回顾清单的隔离。合并百局时重新复算两批的求解结果、暂停牌面与胜局轨迹。

| 配置 | 7651–7700 解出 | 7651–7700 展开 | 7601–7700 解出 | 7601–7700 展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结两晋级 | 39/50 | 65,568 | 79/100 | 126,351 |
| 成对首档加冻结终选 | 39/50 | 65,422 | 79/100 | 126,206 |
| 成对首档加锁定最终读出 | 39/50 | 65,257 | 79/100 | 126,041 |

百局有 7 局进入模型分支。锁定读出相对现有成对设置在 7678、7683、7698 改选最终首步，三局的两个晋级队列均未解。7 局的 14 条成对晋级队列中，只有 7695 的两条队列可解，两种成对设置都选中首步 12。三组解出同一批 79 局。锁定读出较现有成对设置少展开 165 个节点，继续保留为实验配置。

两次完整实跑的报告及新增 40 份胜局轨迹逐字节一致，三组各 11 次未解均保留已有输出。百局复核独立复算 300 个求解结果、重建 14 个实际评分暂停牌面，核对 14 次固定预算搜索，并精确重跑 80 份胜局轨迹。 [逐局与百局对照](../reports/matched_finalist_readout_holdout_7651_7700/comparison.json) · [独立核验](../reports/matched_finalist_readout_holdout_7651_7700/verification.json)

~~~powershell
$primary = 'reports/matched_finalist_readout_holdout_7651_7700'
$copy = 'reports/matched_finalist_readout_holdout_7651_7700_reproduction'
$previous = 'reports/matched_finalist_readout_holdout_7601_7650/verification.json'
python -B -m benchmarks.compare_matched_finalist_readout_holdout --verification reports/matched_finalist_readout_5601_7600/verification.json --previous-holdout $previous --output-dir $copy
python -B -m benchmarks.compare_matched_finalist_readout_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 最终读出复测的全首步回查

从 7551–7700 三批已核验终端对照取出全部 14 个模型分支。固定实际终选上限 1,080、默认搜索顺序、对称去重及深度 199，分别实搜每一个合法首步坐标。复跑两种现有终端设置的八候选、晋级和终选，逐局核对原选择、计数及轨迹，以首次漏掉全部可解坐标的阶段归类。7701–7750 保持预留。

| 固定预算下的结果 | 冻结首档 | 成对首档 |
| --- | --- | --- |
| 已解 | 7570、7695 | 7551、7570、7695 |
| 有可解坐标，八候选未覆盖 | 7595、7698 | 7595、7698 |
| 可解坐标已入围，均未晋级 | 7560、7593、7683 | 7560、7568、7593、7683 |
| 可解坐标已晋级，终选选择了另一条队列 | 7551、7568 | — |
| 上限内无可解坐标 | 5 局 | 5 局 |

481 个合法首步中，57 个坐标在 1,080 节点内可解，覆盖 9 局及 19 个对称类。7595 的八候选使用坐标 29，同类只有坐标 26 可解。7698 的八候选使用坐标 7，同类的 5、6 可解。7695 也存在同类胜负分化，两种设置都选到了可解首步。下一轮将固定候选类，比较不同类内代表进入两档搜索后的实际表现。

两次实跑的报告和 57 份胜局轨迹逐字节一致，独立复核核对了 481 个坐标、28 个终端选择及每个对称类的胜负，精确重跑全部胜局轨迹。 [逐局回查](../reports/matched_finalist_successors_7551_7700/successors.json) · [独立核验](../reports/matched_finalist_successors_7551_7700/verification.json)

~~~powershell
$primary = 'reports/matched_finalist_successors_7551_7700'
$copy = 'reports/matched_finalist_successors_7551_7700_reproduction'
python -B -m benchmarks.analyze_matched_finalist_readout_successors --verification reports/matched_finalist_readout_holdout_7651_7700/verification.json --output-dir $copy
python -B -m benchmarks.analyze_matched_finalist_readout_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 固定候选类的代表对照

使用 7351–7450 和 7551–7700 的 27 局历史模型分支。每局固定现有八个对称类及处理顺序，分别使用现有坐标、冻结动作分数加启发式调整后的类内首名，以及合法顺序最前的类内坐标。每种代表都用冻结首档和成对首档实跑，20／50 节点探测，两条队列晋级，冻结终选，所选队列累计续至 1,080 节点。沿用两份全首步回查的可解坐标标签。

两种替代规则在全部 27 局选出相同的坐标。八候选覆盖从 11 局增至 13 局，两种替代都纳入 7595 的坐标 26 和 7698 的坐标 5。冻结首档晋级覆盖由 6 局增至 8 局，并解出 7595。7698 的坐标 5 在冻结首档晋级后输给坐标 21。成对首档两局均未晋级可解坐标，且在 7695 改选了未解的坐标 9。7430 的三种设置均保留坐标 23，唯一可解坐标 26 继续未入围。

| 首档评分 | 现有代表解出 | 替代代表解出 | 模型分支实际展开 |
| --- | ---: | ---: | ---: |
| 冻结 | 3 | 4 | 17,502 → 17,309 |
| 成对读出 | 4 | 3 | 17,751 → 18,395 |

162 次实跑逐字节复现。独立核验按原候选类复算了晋级、终选和展开量，核对 54 次现有终端结果，精确重放 8 条不同的胜局路径。7701–7750 留给下一轮配对验证。 [逐局对照](../reports/opening_class_representatives_7351_7700/comparison.json) · [独立核验](../reports/opening_class_representatives_7351_7700/verification.json)

~~~powershell
$primary = 'reports/opening_class_representatives_7351_7700'
$copy = 'reports/opening_class_representatives_7351_7700_reproduction'
$earlier = 'reports/opening_first_probe_readout_cli_successors_7351_7450/verification.json'
$recent = 'reports/matched_finalist_successors_7551_7700/verification.json'
python -B -m benchmarks.compare_opening_class_representatives --verification $earlier $recent --output-dir $copy
python -B -m benchmarks.compare_opening_class_representatives --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 类内代表的独立 50 局对照

在 7701–7750 交叉比较现有代表、合法顺序最前的代表与两种首档评分。每局用正式终端命令实跑两个原配置，再通过同一路由实跑两个替代配置。只替换八个对称类中的实际坐标，保留类的顺序、20／50 节点探测、两个晋级位与冻结终选。冻结动作类内首名只用于核对坐标是否与合法顺序一致。发牌独立于 3,950 局历史验证及已记录的训练和回顾分区。

36 局在首轮结束，8 局续搜原队列，6 局进入模型分支。冻结动作类内首名与合法顺序最前的坐标在这 6 局仍完全一致。替换后，冻结和成对首档分别有 4 和 6 局的晋级坐标顺序改变，3 和 2 局的终选坐标改变。对应的胜局名单均保持一致。7729 的两个冻结设置均用坐标 6 解出，两个成对设置均选坐标 10 并耗尽预算。

| 首档评分 | 现有代表解出 | 合法顺序代表解出 | 整批实际展开 |
| --- | ---: | ---: | ---: |
| 冻结 | 37 | 37 | 70,571 → 70,861 |
| 成对读出 | 36 | 36 | 70,514 → 70,600 |

两次各实跑 200 个配置。报告和 37 份胜局轨迹逐字节一致。独立核验重跑 16 条不同的终选队列，复核 24 个模型分支配置，并精确复放全部胜路。7751–7800 继续留给下一轮复测。 [逐局对照](../reports/opening_representatives_holdout_7701_7750/comparison.json) · [独立核验](../reports/opening_representatives_holdout_7701_7750/verification.json)

~~~powershell
$primary = 'reports/opening_representatives_holdout_7701_7750'
$copy = 'reports/opening_representatives_holdout_7701_7750_reproduction'
$source = 'reports/opening_class_representatives_7351_7700/verification.json'
python -B -m benchmarks.compare_opening_representatives_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_representatives_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 类内代表的独立百局复测

在 7751–7800 沿用前一批锁定的四组配置和终端路由。每局保持候选类顺序、20／50 节点探测、两个晋级位和冻结终选。合并先前的 7701–7750 后，按发牌逐局核对两种代表的得失局、搜索展开量、晋级和终选。下一批 7801–7850 继续预留。

新批次 50 局中，36 局在首轮结束，11 局续搜原队列，3 局进入模型分支。四组配置解出了相同的 39 局。更换代表后，冻结首档的展开量持平，成对首档多展开 114 个节点。7799 在两种首档下都改选了末档续搜坐标，四个坐标均耗尽预算。

| 首档评分 | 百局更换前后胜局 | 百局更换前后实际展开 |
| --- | ---: | ---: |
| 冻结 | 76 → 76 | 135,635 → 135,925 |
| 成对读出 | 75 → 75 | 135,200 → 135,400 |

合并的 9 个模型分支上，冻结动作类内首名仍与合法顺序最前的坐标一致。更换代表后，冻结与成对首档分别有 5 和 9 局的晋级坐标顺序改变，4 和 3 局的终选坐标改变。两种首档各自的胜局名单保持一致，收束全量替换对照。下一步在这 9 局逐个实搜合法首步。

新批次 200 个配置的实跑报告和 40 份胜局轨迹逐字节复现。两批合并独立核对 400 个配置结果，并精确重放 77 份胜局轨迹。 [逐局对照与合并汇总](../reports/opening_representatives_holdout_7751_7800/comparison.json) · [独立核验](../reports/opening_representatives_holdout_7751_7800/verification.json)

~~~powershell
$primary = 'reports/opening_representatives_holdout_7751_7800'
$copy = 'reports/opening_representatives_holdout_7751_7800_reproduction'
$source = 'reports/opening_class_representatives_7351_7700/verification.json'
$previous = 'reports/opening_representatives_holdout_7701_7750/verification.json'
python -B -m benchmarks.compare_opening_representatives_holdout --verification $source --previous-holdout $previous --output-dir $copy
python -B -m benchmarks.compare_opening_representatives_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 类内代表复测的全首步回查

逐个实搜 7701–7800 中 9 个模型分支的所有合法首步。首步之后各用 1,080 节点和深度 199，与四个终端配置的末档续搜保持一致。每个走法坐标独立搜索，按对称类汇总时保留同类胜负不同的情况。核对正式归档中的四套八候选、20／50 节点探测、晋级、终选、实际展开量和胜局路径。7801–7850 继续预留。

309 个坐标中有 48 个在预算内可解，分布于 5 局、14 个对称类。7709 和 7715 各有同类坐标的胜负不同。7720、7723、7751、7799 的全部合法首步在预算内均未解。

| 配置 | 解出 | 八候选漏掉可解坐标 | 可解坐标入围但未晋级 |
| --- | --- | --- | --- |
| 现有代表，冻结首档 | 7729、7792 | — | 7709、7715、7717 |
| 现有代表，成对首档 | 7792 | — | 7709、7715、7717、7729 |
| 合法顺序代表，冻结首档 | 7729、7792 | 7709 | 7715、7717 |
| 合法顺序代表，成对首档 | 7792 | 7709 | 7715、7717、7729 |

7709 在现有八候选中使用可解坐标 28，替换后用同类未解的 27。7729 的两个冻结配置都晋级并选中坐标 6，两个成对配置均未晋级可解坐标。7792 的冻结与成对首档分别在坐标 31 和 19 解出，完整解法分别为 89 和 82 步。可解坐标一旦晋级，这批对应配置都解出了该局。7717 实际入围的唯一胜步是坐标 6，解出前已生成 1,078 个节点，适合用来检验末档预算是否被压缩。

两次全量扫描逐字节一致。核验核对了全部 309 个坐标、36 个配置的终选结果及 23 条不同的终选队列，精确复放 48 条胜局路径。 [逐局回查](../reports/opening_representative_successors_7701_7800/successors.json) · [独立核验](../reports/opening_representative_successors_7701_7800/verification.json)

~~~powershell
$primary = 'reports/opening_representative_successors_7701_7800'
$copy = 'reports/opening_representative_successors_7701_7800_reproduction'
$source = 'reports/opening_representatives_holdout_7751_7800/verification.json'
python -B -m benchmarks.analyze_opening_representative_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_opening_representative_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 固定最终上限的晋级安排对照

合并三份全首步回查中的 36 个历史模型分支，固定每局现有八个首步坐标。冻结和成对首档均在 20 节点评分，分别实跑两条晋级至 50 节点、三条晋级至 35 节点、四条晋级至 30 节点。第二档和终选均使用冻结估值。在八条首档和全部晋级探测完成时，三种安排分给其他队列的额度均为 170 节点，因此 1,250 节点分支预算都给最终所选队列留下累计 1,080 节点。晋级覆盖按该上限的实搜标签核对。7801–7850 继续预留。

| 首档评分 | 晋级安排 | 可解首步晋级的局数 | 解出 | 实际展开 |
| --- | --- | ---: | ---: | ---: |
| 冻结 | 2 条至 50 节点 | 8 | 5 | 137,087 |
| 冻结 | 3 条至 35 节点 | 10 | 6 | 136,597 |
| 冻结 | 4 条至 30 节点 | 11 | 5 | 137,397 |
| 成对读出 | 2 条至 50 节点 | 5 | 5 | 136,901 |
| 成对读出 | 3 条至 35 节点 | 8 | 4 | 136,430 |
| 成对读出 | 4 条至 30 节点 | 10 | 3 | 138,525 |

冻结首档的三晋级补回 7568，保留原有的 5 局。四晋级也补回 7568，但丢掉 7401。成对首档的三晋级补回 7423，丢掉 7401、7551；四晋级补回 7729，丢掉 7401、7551、7695。7709 的胜步始终未晋级。7715 的胜步在冻结首档的三晋级和四晋级中晋级，7717 的胜步在成对首档的四晋级中晋级，两局仍在终选时漏掉。锁定冻结首档的三晋级至 35 节点作为下一批独立对照的候选。

216 个配置均进入末档，所选队列的累计上限均为 1,080 节点。两次实跑报告逐字节一致，核验复查 72 个原终端配置，独立重跑 105 条不同的终选队列，并精确重放 12 条不同的胜局路径。 [逐局对照](../reports/equal_cap_opening_promotions_7351_7800/comparison.json) · [独立核验](../reports/equal_cap_opening_promotions_7351_7800/verification.json)

~~~powershell
$primary = 'reports/equal_cap_opening_promotions_7351_7800'
$copy = 'reports/equal_cap_opening_promotions_7351_7800_reproduction'
$first = 'reports/opening_first_probe_readout_cli_successors_7351_7450/verification.json'
$second = 'reports/matched_finalist_successors_7551_7700/verification.json'
$third = 'reports/opening_representative_successors_7701_7800/verification.json'
python -B -m benchmarks.compare_equal_cap_opening_promotions --verification $first $second $third --output-dir $copy
python -B -m benchmarks.compare_equal_cap_opening_promotions --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 固定末档上限的三晋级独立对照

在预留发牌 7801–7850 逐局通过正式终端入口运行冻结首档和成对首档的两条晋级至 50 节点。第三组使用冻结首档、三条晋级至 35 节点，沿用同一首轮路由、候选坐标与冻结终选。两阶段首步分支总上限为 1,250 节点，正常续搜的所选队列累计上限为 1,080 节点。用独立固定上限搜索标出八候选中的可解首步。试验发牌与 4,050 个历史评估发牌及已记录的训练、校准和回顾分区隔离，7851–7900 继续预留。

31 局在首轮结束，14 局沿原队列续搜，5 局触发模型分支。三组解出相同的 35 局。候选的 5 个模型分支均以累计 1,080 节点继续终选队列。只有 7833 的八候选含可解首步，冻结两组用坐标 21，成对首档用坐标 26，均解出。候选相对冻结两晋级在 7829 和 7836 改选首步，两局仍未解出。

| 配置 | 解出 | 整批实际展开 |
| --- | ---: | ---: |
| 冻结首档，两条至 50 节点 | 35 | 83,462 |
| 成对首档，两条至 50 节点 | 35 | 83,573 |
| 冻结首档，三条至 35 节点 | 35 | 83,751 |

两次各 150 个配置的报告与 36 份胜局轨迹逐字节一致。独立核验重跑 40 个候选搜索、10 条不同的终选队列，精确复放全部胜路。第二批继续使用锁定的三组配置。 [逐局对照](../reports/equal_cap_opening_promotion_holdout_7801_7850/comparison.json) · [独立核验](../reports/equal_cap_opening_promotion_holdout_7801_7850/verification.json)

~~~powershell
$primary = 'reports/equal_cap_opening_promotion_holdout_7801_7850'
$copy = 'reports/equal_cap_opening_promotion_holdout_7801_7850_reproduction'
$source = 'reports/equal_cap_opening_promotions_7351_7800/verification.json'
python -B -m benchmarks.compare_equal_cap_opening_promotion_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_equal_cap_opening_promotion_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 固定末档上限的三晋级独立百局复测

在 7851–7900 沿用已锁定的三组配置和首轮路由。冻结及成对首档的两条晋级至 50 节点继续使用正式终端命令，候选仍为冻结首档的三条晋级至 35 节点。合并 7801–7850 后，逐发牌复算胜局得失、可解首步晋级覆盖、终选差异和实际展开量。7901–7950 继续预留。

新批次的 31 局在首轮结束，11 局续搜原队列，8 局进入模型分支。三组解出相同的 33 局，累计展开分别为 87,409、86,369 和 87,008 个节点。8 个模型分支的八候选均没有预算内可解首步。候选相对冻结两晋级改选 5 局的终选队列，5 局均仍失败。

| 配置 | 百局解出 | 百局实际展开 |
| --- | ---: | ---: |
| 冻结首档，两条至 50 节点 | 68 | 170,871 |
| 成对首档，两条至 50 节点 | 68 | 169,942 |
| 冻结首档，三条至 35 节点 | 68 | 170,759 |

合并后的 13 个模型分支中，仅 7833 的八候选含预算内可解首步，三组都晋级了可解首步并解出。三晋级相对冻结两晋级改选 7 局的终选队列，累计少展开 112 个节点；相对成对两晋级多展开 817 个节点。收束三晋级配置，转向固定已晋级队列后的终选评分对照。

新批次两次各实跑 150 个配置，归档报告和 33 份胜局轨迹逐字节一致。独立核验按发牌复算两批的 300 个配置、晋级覆盖及实际展开量，重跑 104 个候选搜索和 29 条不同的终选队列，精确复放 69 份胜局轨迹。 [逐局对照与百局汇总](../reports/equal_cap_opening_promotion_holdout_7851_7900/comparison.json) · [独立核验](../reports/equal_cap_opening_promotion_holdout_7851_7900/verification.json)

~~~powershell
$primary = 'reports/equal_cap_opening_promotion_holdout_7851_7900'
$copy = 'reports/equal_cap_opening_promotion_holdout_7851_7900_reproduction'
$source = 'reports/equal_cap_opening_promotions_7351_7800/verification.json'
$previous = 'reports/equal_cap_opening_promotion_holdout_7801_7850/verification.json'
python -B -m benchmarks.compare_equal_cap_opening_promotion_holdout --verification $source --previous-holdout $previous --output-dir $copy
python -B -m benchmarks.compare_equal_cap_opening_promotion_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 固定晋级名单的前三牌面终选对照

回查三份全首步扫描的 36 个历史模型分支及 7801–7900 的 13 个独立模型分支。逐局重跑冻结和成对首档实际晋级的两条队列，固定首档分数和晋级顺序。在 50 节点暂停处比较现有单牌面冻结评分、队列顺序前 3 个不同牌面的冻结均值与最高值。每条规则实跑选中的队列，按累计 1,080 节点独立搜索全部晋级坐标作为胜负对照。7901–7950 继续预留。

| 首档评分 | 单牌面解出 | 前三均分解出 | 前三最高分解出 | 单牌面／均分／最高分实际展开 |
| --- | ---: | ---: | ---: | ---: |
| 冻结 | 6 | 7 | 5 | 186,599／186,148／187,674 |
| 成对读出 | 6 | 6 | 5 | 185,484／185,650／186,741 |

冻结首档的均分规则在 7568 改选可解坐标 31，保留原有 6 局。单牌面分数略偏向坐标 5，均分为坐标 31 的 0.2559 和坐标 5 的 0.1465。最高分也补回 7568，丢失 7401 和 7729。7423 和 7551 的冻结首档三种规则均未选中已晋级的胜步。成对首档在 7551 的单牌面和均分均选中可解坐标 14，最高分改选坐标 35 并耗尽预算。

每种首档有 98 条晋级队列。单牌面终选为每条队列估值一次，前三牌面规则总共使用 294 个牌面分数。均分在冻结首档下少展开 451 个节点，评估牌面数增加到三倍。两次实跑分别完成 294 次终选续搜，报告和 14 份胜局轨迹逐字节一致。独立核验重跑 170 条不同的晋级队列，核对 98 个现有终端配置。锁定冻结首档加前三牌面均分，交给预留 50 局独立对照。 [逐局对照](../reports/finalist_frontier_scores_7351_7900/comparison.json) · [独立核验](../reports/finalist_frontier_scores_7351_7900/verification.json)

~~~powershell
$primary = 'reports/finalist_frontier_scores_7351_7900'
$copy = 'reports/finalist_frontier_scores_7351_7900_reproduction'
$source = 'reports/equal_cap_opening_promotion_holdout_7851_7900/verification.json'
python -B -m benchmarks.compare_finalist_frontier_scores --verification $source --output-dir $copy
python -B -m benchmarks.compare_finalist_frontier_scores --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 前三牌面均分终选的独立 50 局对照

在预留发牌 7901–7950 逐局通过正式终端入口实跑冻结与成对首档。候选使用冻结首档，只在晋级队列的 50 节点暂停处按前三个不同牌面的冻结均分终选。保留原先的八个候选、20／50 节点探测、两个晋级位与末档累计 1,080 节点上限。逐局核对晋级覆盖、胜局和实际展开数，将终选估值的牌面数单列。7951–8000 继续预留。

35 局在首轮结束，8 局续搜原队列，7 局触发模型分支。均分与冻结单牌面在 7 局均选中同一队列，两组解出同样的 40 局。7901 和 7916 的八候选含可解首步。7916 的冻结首档让可解坐标 2 晋级并解出，成对首档未让可解首步晋级。

| 配置 | 解出 | 整批实际展开 | 终选估值牌面数 |
| --- | ---: | ---: | ---: |
| 冻结首档，单牌面终选 | 40 | 77,229 | 14 |
| 成对首档，单牌面终选 | 39 | 77,704 | 14 |
| 冻结首档，前三牌面均分终选 | 40 | 77,229 | 42 |

两次各实跑 150 个配置，报告与 41 份胜局轨迹逐字节一致。独立核验复搜 56 个候选坐标、12 条不同终选队列，复放全部胜路。锁定三组配置进入第二批独立复测。 [逐局对照](../reports/finalist_frontier_holdout_7901_7950/comparison.json) · [独立核验](../reports/finalist_frontier_holdout_7901_7950/verification.json)

~~~powershell
$primary = 'reports/finalist_frontier_holdout_7901_7950'
$copy = 'reports/finalist_frontier_holdout_7901_7950_reproduction'
$source = 'reports/finalist_frontier_scores_7351_7900/verification.json'
python -B -m benchmarks.compare_finalist_frontier_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_finalist_frontier_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 前三牌面均分终选的独立百局复测

在 7951–8000 沿用已锁定的三组配置，冻结和成对首档仍通过正式终端运行，候选继续使用冻结首档加前三牌面均分终选。两组冻结首档共用候选坐标、20／50 节点探测与晋级名单。合并 7901–7950 后，按发牌核对终选胜负、可解首步晋级覆盖、实际展开量与终选估值牌面数。8001–8050 继续预留。

新批 36 局在首轮结束，5 局续搜原队列，9 局触发模型分支。冻结单牌面和均分解出相同的 41 局，成对首档解出 39 局。均分仅在 7964 改选终选坐标，从 6 改为 5，仍耗尽预算，少展开 3 个节点。

| 配置 | 百局解出 | 百局实际展开 | 百局终选估值牌面数 |
| --- | ---: | ---: | ---: |
| 冻结首档，单牌面终选 | 81 | 140,933 | 32 |
| 成对首档，单牌面终选 | 78 | 142,876 | 32 |
| 冻结首档，前三牌面均分终选 | 81 | 140,930 | 96 |

百局中的 16 个模型分支有 6 局在八候选内存在可解首步，冻结两组在其中 4 局晋级，成对首档在 2 局晋级。7981 和 7996 的胜步在三组均未晋级。7969 的胜步 22 未被成对首档晋级，7988 的胜步 26 则在成对首档晋级后被终选漏掉。两种冻结终选在独立百局的胜局名单一致，收束均分对照，转向全合法首步回查。 [逐局对照与百局汇总](../reports/finalist_frontier_holdout_7951_8000/comparison.json) · [独立核验](../reports/finalist_frontier_holdout_7951_8000/verification.json)

新批次两次各实跑 150 个配置，报告和 41 份胜局轨迹逐字节一致。独立核验按发牌复算两批的 300 个配置，重跑 128 个候选搜索和 28 条不同的终选队列，精确复放 82 份胜局轨迹。

~~~powershell
$primary = 'reports/finalist_frontier_holdout_7951_8000'
$copy = 'reports/finalist_frontier_holdout_7951_8000_reproduction'
$source = 'reports/finalist_frontier_scores_7351_7900/verification.json'
$previous = 'reports/finalist_frontier_holdout_7901_7950/verification.json'
python -B -m benchmarks.compare_finalist_frontier_holdout --verification $source --previous-holdout $previous --output-dir $copy
python -B -m benchmarks.compare_finalist_frontier_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 前三牌面均分独立百局的全首步回查

逐坐标实搜 7901–8000 的 16 个模型分支，首步之后各使用累计 1,080 节点及深度 199。保留每条走法的实际坐标和对称类。按三组归档的八候选、晋级名单和终选结果，逐局定位最先失去全部可解首步的位置。当八候选含可解首步所属的对称类时，单独核对同类是否选中了实际可解的坐标。8001–8050 继续预留。

562 个合法坐标中有 56 个在预算内可解，分布于 8 局、22 个对称类。所有 8 局的候选池都纳入了至少一个含胜步的对称类。三组在 7913 和 7963 都漏在类内坐标选择，另有 8 局在预算内没有找到可解首步。

| 最早漏解位置 | 两组冻结首档 | 成对首档 |
| --- | --- | --- |
| 同类候选坐标未解出 | 7913、7963 | 7913、7963 |
| 可解坐标未晋级 | 7981、7996 | 7916、7969、7981、7996 |
| 可解队列晋级后未被选中 | — | 7988 |
| 解出 | 7901、7916、7969、7988 | 7901 |

7913 的候选坐标 13 和 29 未解，分别与胜步 12 和胜步 30、31 属于同一对称类。7963 的候选坐标 16 未解，同类的 13、14、15 均可解。7981 和 7996 已有胜步 20 和 10 分别入围，但三组均未晋级这两步。7988 的成对首档晋级了胜步 26，最终选了未解的坐标 7。

两次全量扫描逐字节一致。核验逐项复核 562 个坐标、48 个配置的终选结果和 28 条不同的终选队列，精确复放 56 条胜局路径。 [逐局回查](../reports/finalist_frontier_successors_7901_8000/successors.json) · [独立核验](../reports/finalist_frontier_successors_7901_8000/verification.json)

~~~powershell
$primary = 'reports/finalist_frontier_successors_7901_8000'
$copy = 'reports/finalist_frontier_successors_7901_8000_reproduction'
$source = 'reports/finalist_frontier_holdout_7951_8000/verification.json'
python -B -m benchmarks.analyze_finalist_frontier_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_finalist_frontier_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 首步后等价布局实搜

沿用 7901–8000 百局的 16 个模型分支和全部 562 个合法首步。首步照原坐标落子，再分别搜索原始后继和按牌键固定顺序整理的后继。牌列按完整列的牌键序列排序，空当先按占用的牌键排序，再放空槽。两个版本都用默认优先级、内部对称去重、累计 1,080 节点及深度 199。每个坐标均单独实搜，原始结果逐项与已验收的全首步扫描核对。

整理只在首步后执行一次。对每条胜路，报告保留整理后到原始布局的置换、整理后的续走，以及映回原坐标的续走。核验在两边逐步应用相应走法，检查每步牌面仍对应同一个置换，且最后均为胜局。同一对称类的整理结果、搜索统计及续走一致后，再按坐标、对称类和八候选统计增减。8001–8050 继续预留。

| 全部 562 个坐标 | 原始布局 | 固定顺序 |
| --- | ---: | ---: |
| 可解坐标 | 56 | 56 |
| 含可解首步的对称类 | 22 | 17 |
| 存在可解首步的发牌 | 8 | 7 |
| 八候选含可解首步的发牌 | 6 | 6 |
| 实际展开节点总数 | 353,158 | 349,319 |

7963 的入围坐标 16 变为可解。7913 原有的 3 个胜步均消失。7901 的坐标 5 仍可解，但冻结两组原选坐标 32、成对组原选坐标 4 均失去胜路。7981 也失去唯一入围胜步 20。将固定布局保留在实验归档。

两次对照逐字节一致，复核 178 个对称类。从原始发牌起重新执行 56 条映回的胜路，共复放 5,158 步。集中维护核对了最近三个节点中 110 个不同的文件引用，清理 6 份逐字节一致的复跑报告和 97 份轨迹副本。 [逐坐标对照](../reports/opening_layouts_7901_8000/comparison.json) · [独立核验](../reports/opening_layouts_7901_8000/verification.json)

~~~powershell
$primary = 'reports/opening_layouts_7901_8000'
$copy = 'reports/opening_layouts_7901_8000_reproduction'
$source = 'reports/finalist_frontier_successors_7901_8000/verification.json'
python -B -m benchmarks.compare_opening_layouts --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_layouts --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 前三牌面均分的首档晋级对照

在 7901–8000 的 16 个模型分支上复查首档晋级。两组使用同一批原坐标八候选，分别实跑 20 节点暂停后按现行单牌面分数或前三个不同牌面的冻结均分晋级。沿用队列弹出顺序取样，排序配平时按原八候选顺序。只改晋级分，均用两条晋级队列、50 节点单牌面终选、1,250 节点分支预算，以及所选队列累计 1,080 节点。终选结果逐项比对原先验收的全首步结果。早期首档均分回查在另一批中也曾丢失基线胜局。8001–8050 继续预留。

| 16 个模型分支 | 单牌面 | 前三牌面均分 |
| --- | ---: | ---: |
| 解出发牌 | 4 | 4 |
| 晋级可解首步的发牌 | 4 | 4 |
| 晋级的可解首步 | 4 | 5 |
| 分支实际展开 | 9,180 | 8,692 |
| 晋级估值牌面 | 128 | 384 |
| 终选估值牌面 | 32 | 32 |

7996 的胜步 10 由第 3 名升至第 1 名，晋级后被选中并解出。7901 的胜步 32 从第 2 降至第 3，原先晋级并解出的胜路丢失。7981 的唯一入围胜步 20 由第 8 升至第 6，两组都未晋级。此次把全量均分留作回查，下一步验证保留单牌面首名、按两种首名是否一致补第二个晋级位的规则。

两次对照逐字节一致。核验重跑 32 个两级配置，从后继牌面独立搜索 25 条不同的终选队列，精确复放 6 条不同的胜路，并用原坐标的全首步报告逐项核对续搜。 [逐局晋级、终选及估值](../reports/first_probe_frontier_7901_8000/comparison.json) · [独立核验](../reports/first_probe_frontier_7901_8000/verification.json)

~~~powershell
$primary = 'reports/first_probe_frontier_7901_8000'
$copy = 'reports/first_probe_frontier_7901_8000_reproduction'
$source = 'reports/finalist_frontier_successors_7901_8000/verification.json'
python -B -m benchmarks.compare_first_probe_frontier --verification $source --output-dir $copy
python -B -m benchmarks.compare_first_probe_frontier --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 保留单牌面首名的两晋级回查

在 7901–8000 已观察的 16 个模型分支上，固定原始布局、八候选、20／50 节点探测、两条晋级队列和单牌面终选。首档始终晋级单牌面首名。两种首名一致时，第二位给单牌面次名；不一致时，第二位给前三牌面均分的首名。两种名次使用同一批暂停快照和冻结权重，分数相同时沿用原候选顺序。最终所选队列累计上限为 1,080 节点，分支总上限 1,250 节点。上轮两种规则也在本次逐局实跑，并逐字段对照验收归档。8001–8050 继续预留。

| 16 个模型分支 | 单牌面 | 前三牌面均分 | 保留单牌面首名 |
| --- | ---: | ---: | ---: |
| 解出发牌 | 4 | 4 | 4 |
| 晋级可解首步的发牌 | 4 | 4 | 5 |
| 分支实际展开 | 9,180 | 8,692 | 8,999 |
| 晋级估值牌面 | 128 | 384 | 384 |
| 终选估值牌面 | 32 | 32 | 32 |

新规则保留 7901、7916、7969、7988 的全部胜局，在 7928、7963、7966、7996 换了第二位。7996 的晋级从 5、28 改为 5、10。50 节点单牌面终选给坐标 5 约 0.03593、给可解的坐标 10 约 0.01860，因此仍选了 5。7981 的可解坐标 20 仍未晋级。在下一节点固定这两条实际晋级队列，只对照 50 节点的终选评分。

两次报告逐字节一致。核验重跑 48 个两级配置，独立搜索 25 条不同的终选队列，精确重放 6 条胜路。 [逐局对照](../reports/paired_promotion_7901_8000/comparison.json) · [独立核验](../reports/paired_promotion_7901_8000/verification.json)

~~~powershell
$primary = 'reports/paired_promotion_7901_8000'
$copy = 'reports/paired_promotion_7901_8000_reproduction'
$source = 'reports/first_probe_frontier_7901_8000/verification.json'
python -B -m benchmarks.compare_first_probe_frontier --paired-promotion $source --output-dir $copy
python -B -m benchmarks.compare_first_probe_frontier --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 固定两晋级队列的终选均分回查

实跑 7901–8000 百局的 16 个模型分支。两组均保留原坐标、八候选、20 节点晋级规则及两条队列的实际晋级次序。只改变 50 节点暂停时的终选估值。一组使用首个牌面，另一组对队列顺序中前三个不同牌面取冻结均分。分数相同按原候选顺序，分支总上限为 1,250 节点，所选队列累计至 1,080 节点。逐项核对两组的首档采样、晋级名单、50 节点搜索统计和首个牌面的分数。

| 16 个模型分支 | 单牌面终选 | 前三牌面均分终选 |
| --- | ---: | ---: |
| 解出发牌 | 4 | 4 |
| 晋级可解首步的发牌 | 5 | 5 |
| 实际展开节点 | 8,999 | 8,994 |
| 首档估值牌面 | 384 | 384 |
| 终选估值牌面 | 32 | 96 |

两组均解出 7901、7916、7969、7988。均分改选 7963 和 7964 的队列，两局仍未解出。7996 的坐标 5 和胜步 10 都已晋级，均分分别为 0.02560 和 0.00756，坐标 5 仍排在前面。7981 的胜步还未晋级。终选均分留作历史回查。

两次全量报告逐字节一致。核验复查 32 条晋级队列和 32 个两级配置，独立重搜 18 条不同的终选队列，精确复放 4 条胜路。集中维护重跑了最近三个节点的核验入口，核对 13 个不同的归档引用，并清理 6 份逐字节一致的复跑报告。 [逐局终选和估值](../reports/paired_finalist_frontier_7901_8000/comparison.json) · [独立核验](../reports/paired_finalist_frontier_7901_8000/verification.json)

下一批从 8001–8050 做首次独立检验，比较现行两级评分、保留单牌面首名的两晋级，以及在后一组基础上用首档均分首名处理首档分歧。第三组只在首档两个首名不同时、且均分首名在 50 节点后仍可续搜时优先选它，其余情况沿用冻结单牌面终选。保留现有预算和提前解出行为。候选规则依据历史结果提出，进入后续阶段的条件是独立批次新增胜局且保住全部基线胜局。

~~~powershell
$primary = 'reports/paired_finalist_frontier_7901_8000'
$copy = 'reports/paired_finalist_frontier_7901_8000_reproduction'
$source = 'reports/paired_promotion_7901_8000/verification.json'
python -B -m benchmarks.compare_paired_finalist_frontier --verification $source --output-dir $copy
python -B -m benchmarks.compare_paired_finalist_frontier --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两晋级和首档分歧终选的独立 50 局

首次使用预留的 8001–8050，先核对与此前 4,250 个评估发牌及已记录的冻结模型训练、验证、校准、拟合和回顾发牌隔离。基线逐局使用真实终端的 `--fusion-two-stage`。另两组走同一路由，使用相同的原坐标八候选、20／50 节点探测和两个晋级位。分支总上限为 1,250 节点，完整探测后所选队列累计上限为 1,080 节点，三组均关闭额外补搜。

两种候选均把首个晋级位给单牌面首名。两种首名一致时沿用单牌面次名，有分歧时第二位给均分首名。第二组按冻结单牌面终选。第三组仅在两种首名有分歧、且均分首名在 50 节点后仍有队列可续搜时优先选它，其他情况按相同冻结单牌面评分终选。提前解出的队列直接返回。逐局记录可解首步的晋级覆盖、终选、实际展开、估值牌面数及胜局。预先约定独立批次新增胜局且保住全部基线胜局后才继续验证。8051–8100 保持预留。

| 独立 50 局 | 现行冻结两级 | 保留单牌面首名 | 首档分歧终选 |
| --- | ---: | ---: | ---: |
| 解出发牌 | 34 | 34 | 34 |
| 实际展开节点 | 84,775 | 84,777 | 85,219 |
| 首档估值牌面 | 72 | 216 | 216 |
| 终选估值牌面 | 18 | 18 | 18 |

32 局在首轮结束，9 局走原队列续搜，9 局进入模型分支。8003、8029、8036 的八候选内有可解首步，三组都只在 8003 保住并选中胜步。首档分歧出现在 8006、8036、8040，两种候选确实换了 8006、8036 的第二个晋级位。分歧终选在这两局改选坐标，结果仍未解出；8040 原冻结终选已经选了均分首名。两种候选均无新增胜局，按预定条件结束这一对照。

两次各实跑 150 个配置，报告和 34 份胜路逐字节一致。独立核验复搜 72 个原坐标候选及 11 条不同的终选队列，精确复放 34 份胜局轨迹。 [逐局独立对照](../reports/paired_promotion_holdout_8001_8050/comparison.json) · [独立核验](../reports/paired_promotion_holdout_8001_8050/verification.json)

~~~powershell
$primary = 'reports/paired_promotion_holdout_8001_8050'
$copy = 'reports/paired_promotion_holdout_8001_8050_reproduction'
$source = 'reports/paired_finalist_frontier_7901_8000/verification.json'
python -B -m benchmarks.compare_paired_promotion_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_paired_promotion_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 独立 50 局的全首步两档回查

从 8001–8050 已验收的独立批次取出 9 个模型分支，逐个实搜 306 个合法首步。按原坐标落子，默认优先级、内部对称去重和深度 199 保持一致。先搜索到累计 1,080 节点，只在保有暂停队列时继续到累计 1,250 节点。两档共享已结束的搜索结果，原坐标与胜路完整保留。独立核验另从首步后的牌面分别直接搜索两档，与暂停续跑结果逐字段比较。

把三组实际八候选、晋级名单及已选坐标与每档的可解坐标、对称类对照，逐局定位最先漏在候选对称类、类内坐标、晋级还是终选。全档都没有胜步的发牌单列。累计 1,250 节点档用于衡量把完整分支预算集中给单个首步时的可解性。8051–8100 保持预留。

| 全部 306 个实际坐标 | 1,080 节点 | 1,250 节点 |
| --- | ---: | ---: |
| 可解坐标 | 26 | 36 |
| 含可解坐标的对称类 | 7 | 11 |
| 存在可解首步的发牌 | 3 | 4 |
| 实际展开节点 | 201,020 | 235,659 |

三组均在 8003 晋级并选中坐标 6。8029 仅坐标 33 入围且可在 1,080 节点内解出，首档排第 3；8036 仅坐标 27 入围且可解，首档排第 4。8011 是 1,250 节点档唯一新增的可解发牌，六条胜步中仅坐标 2 入围，三组均把它排在第 4。三组实际选中的坐标在较高上限下也没有新增胜局。其余五局均未找到预算内胜步。

280 个坐标从较低档接续原队列。两份报告及全部胜路逐字节一致。核验逐项重搜 612 个预算结果，复核 27 个已验收的终端配置、11 条不同的实际终选队列，并精确复放 36 条胜路。 [逐坐标两档回查](../reports/paired_promotion_successors_8001_8050/successors.json) · [独立核验](../reports/paired_promotion_successors_8001_8050/verification.json)

~~~powershell
$primary = 'reports/paired_promotion_successors_8001_8050'
$copy = 'reports/paired_promotion_successors_8001_8050_reproduction'
$source = 'reports/paired_promotion_holdout_8001_8050/verification.json'
python -B -m benchmarks.analyze_paired_promotion_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_paired_promotion_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 两批模型分支的等预算晋级回查

合并 7901–8000 的 16 个模型分支及 8001–8050 的 9 个模型分支。固定八个原坐标候选、20 节点冻结首档及同一冻结单牌面终选，实跑两条到 50、三条到 35、四条到 30 节点三种晋级安排。三种均以 1,250 节点作为分支总预算，为最终所选队列留下累计 1,080 节点。终选逐一核对两份已有全首步报告中的固定预算结果。

| 25 个模型分支 | 两条至 50 | 三条至 35 | 四条至 30 |
| --- | ---: | ---: | ---: |
| 解出发牌 | 5 | 4 | 4 |
| 晋级可解首步的发牌 | 5 | 7 | 8 |
| 模型分支实际展开 | 14,694 | 15,378 | 14,989 |
| 首档估值牌面 | 200 | 200 | 200 |
| 终选估值牌面 | 50 | 75 | 100 |

三条晋级补回 7996，丢失 7988、8003。8029 的胜步 33 在三条晋级时已入围，直到四条至 30 节点才被终选。四条晋级补回 8029、8036 并保住 8003，丢失 7901、7969、7988；这三局原有胜步在四条晋级时都进入终选候选。8011 的入围坐标 2 仍仅在 1,250 节点可解，保留为预算对照。8051–8100 继续预留。

两次实跑的 75 个配置逐字节一致。核验复跑 25 个现行终端基线，独立搜索 46 条不同的终选队列，并精确复放 9 条胜路。 [逐局等预算对照](../reports/equal_cap_promotions_7901_8050/comparison.json) · [独立核验](../reports/equal_cap_promotions_7901_8050/verification.json)

集中维护重跑最近三个节点的验收入口，核对 89 个不同的正式文件引用，清理逐字节一致的 6 份复跑报告和 70 份轨迹副本。

~~~powershell
$primary = 'reports/equal_cap_promotions_7901_8050'
$copy = 'reports/equal_cap_promotions_7901_8050_reproduction'
$first = 'reports/finalist_frontier_successors_7901_8000/verification.json'
$second = 'reports/paired_promotion_successors_8001_8050/verification.json'
python -B -m benchmarks.compare_recent_equal_cap_promotions --verification $first $second --output-dir $copy
python -B -m benchmarks.compare_recent_equal_cap_promotions --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四条晋级至 30 节点的终选均分回查

使用 7901–8050 的 25 个历史模型分支，固定原八候选、20 节点冻结首档和四条晋级至 30 节点的顺序。终选对照现行单牌面评分与队列顺序中前三个不同牌面的冻结均分。两组都给所选队列累计 1,080 节点。复跑时逐项核对首档、晋级次序、30 节点暂停状态与首个牌面的分数。以已核验的两条晋级至 50 节点作为历史参照。8051–8100 继续预留。

| 25 个模型分支 | 两条至 50 历史参照 | 四条至 30 单牌面 | 四条至 30 前三均分 |
| --- | ---: | ---: | ---: |
| 解出发牌 | 5 | 4 | 5 |
| 模型分支实际展开 | 14,694 | 14,989 | 15,138 |
| 首档估值牌面 | 200 | 200 | 200 |
| 终选估值牌面 | 50 | 100 | 300 |

固定四条晋级时，均分找回 7901 的坐标 32 和 7969 的坐标 22，保住 8003 和 8036，丢失 8029 的坐标 33。7988 两种终选均选坐标 30，该局的胜步 10 与 26 都已晋级。相对两条至 50 节点，均分补回 8036、丢失 7988，并多展开 444 个节点。

两次报告逐字节一致。核验复跑 50 个四晋级配置，核对 100 条固定晋级队列和 25 个两晋级基线，另独立复搜 37 条终选队列，精确复放 7 条不同胜路。 [逐局终选对照](../reports/four_finalist_frontier_7901_8050/comparison.json) · [独立核验](../reports/four_finalist_frontier_7901_8050/verification.json)

~~~powershell
$primary = 'reports/four_finalist_frontier_7901_8050'
$copy = 'reports/four_finalist_frontier_7901_8050_reproduction'
$source = 'reports/equal_cap_promotions_7901_8050/verification.json'
python -B -m benchmarks.compare_four_finalist_frontier --verification $source --output-dir $copy
python -B -m benchmarks.compare_four_finalist_frontier --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级终选的 30 节点暂停标签

从 7351–7900 的 49 个模型分支建立拟合候选集，从 7901–8050 的 25 个模型分支建立回顾集。两批的原八候选均按冻结的 20 节点首档评分决定四个晋级位，再把各队列推进到 30 节点。对每条实际晋级队列保存原坐标、对称类、晋级次序、暂停牌面与冻结分数。胜负标签来自同一队列续至累计 1,080 节点的实搜，同时保存累计与新增展开量。

按发牌物理分成两份 JSONL。只用有暂停牌面的队列统计同局胜负对，每组胜步可与同一发牌的未解首步配对。拟合、回顾和预留发牌互斥。核验从对应原坐标独立搜索至 30 节点并续至 1,080 节点，再用直接搜索校验累计上限下的计数和胜负，复放每条归档胜路。8051–8100 继续预留。

| 分区 | 发牌 | 暂停标签 | 可解队列 | 同时有胜负队列的发牌 | 同局胜负对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 拟合候选 7351–7900 | 49 | 196 | 18 | 12 | 40 |
| 回顾 7901–8050 | 25 | 100 | 12 | 8 | 26 |

所有实际晋级队列均在 30 节点暂停，并保存了可用于估值的牌面。每局的四条队列作为一组进入后续拟合或验证，按同局配对读取。 [拟合候选标签](../reports/four_finalist_pause_labels_7351_8050/fit_finalist_pauses.jsonl) · [回顾标签](../reports/four_finalist_pause_labels_7351_8050/review_finalist_pauses.jsonl)

两次构建的清单、两份标签文件及 30 份胜路逐字节一致。核验重建了 296 个暂停牌面及对应的累计 1,080 节点结果，精确复放全部胜路。另用当前状态特征编码核对 66 个同局胜负对，每对的两份输入均可区分。 [构建清单](../reports/four_finalist_pause_labels_7351_8050/comparison.json) · [独立核验](../reports/four_finalist_pause_labels_7351_8050/verification.json)

~~~powershell
$primary = 'reports/four_finalist_pause_labels_7351_8050'
$copy = 'reports/four_finalist_pause_labels_7351_8050_reproduction'
$fit = 'reports/finalist_frontier_scores_7351_7900/verification.json'
$review = 'reports/four_finalist_frontier_7901_8050/verification.json'
python -B -m benchmarks.build_four_finalist_pause_labels --verification $fit $review --output-dir $copy
python -B -m benchmarks.build_four_finalist_pause_labels --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级终选的线性读出四折对照

在 49 局拟合候选上按发牌分组做四折，按能否形成同局胜负对分层。冻结原状态编码器与原估值头，从该头复制线性读出，只用训练折内同一发牌的可解队列与未解队列拟合，每个可配对发牌等权。每折实跑验证发牌的单牌面、前三牌面均分和学习读出终选。八候选、冻结首档、四条晋级队列及累计 1,080 节点末档上限固定。

完成折外评价后，仅用全拟合集重拟合并写出冻结权重。随后打开独立存放的 25 局回顾标签，加载已写出的头再对照三种终选。逐局比较真实续搜结果、展开量与估值牌面数。8051–8100 继续预留。

| 分区与指标 | 冻结单牌面 | 冻结前三均分 | 学习读出 |
| --- | ---: | ---: | ---: |
| 拟合折外 49 局胜局 | 6 | 5 | 6 |
| 拟合折外分支实际展开 | 31,712 | 30,575 | 30,729 |
| 拟合折外终选估值牌面 | 196 | 588 | 196 |
| 冻结后回顾 25 局胜局 | 4 | 5 | 4 |
| 回顾分支实际展开 | 14,989 | 15,138 | 14,744 |
| 回顾终选估值牌面 | 100 | 300 | 100 |

每折验证集均有 3 局形成同局胜负对。折外学习读出相对单牌面补回 7551、丢失 7568，少展开 983 个节点。回顾集相对单牌面补回 7988、7996，丢失 8029、8036；相对前三均分补回相同两局，丢失 7901、7969、8036。将学习读出和冻结分数的互补结果保留为后续组合排名的对照。

两次训练的折头、全量权重及报告逐字节一致。核验独立重拟合四折和全量读出，复核 147 个折外配置与 75 个冻结回顾配置，复搜 139 条不同的已选队列，精确复放 17 条胜路，并逐张量核对原编码器及估值头。 [逐局报告](../reports/four_finalist_readout_7351_8050/comparison.json) · [冻结读出](../reports/four_finalist_readout_7351_8050/readout.json) · [独立核验](../reports/four_finalist_readout_7351_8050/verification.json)

集中维护重跑三个节点的核验入口，核对 43 个不同的正式文件引用，清理逐字节一致的 9 份复跑报告、数据和权重副本，以及 30 份轨迹副本。

~~~powershell
$primary = 'reports/four_finalist_readout_7351_8050'
$copy = 'reports/four_finalist_readout_7351_8050_reproduction'
$source = 'reports/four_finalist_pause_labels_7351_8050/verification.json'
python -B -m benchmarks.train_four_finalist_readout --verification $source --output-dir $copy
python -B -m benchmarks.train_four_finalist_readout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级终选的等权名次和

沿用 49 局按发牌隔离的四折权重，以及只用该拟合集训练后冻结的全量读出。分别在 49 局折外和 25 局回顾的实际晋级队列上，将学习读出的同局名次与冻结单牌面名次、前三牌面均分名次等权相加。单项估值及名次和并列时，均按原八候选顺序。原八候选、冻结 20 节点首档、四条至 30 节点的晋级及 1,080 节点终选上限保持一致。

每种单项评分先通过实际暂停队列复现，再让两种名次和从相同的四条队列选择并实际续搜。估值牌面数按独立使用该规则时的两项模型估值次数合计。8051–8100 继续预留。

| 分区与指标 | 单牌面 | 前三均分 | 学习读出 | 单牌面加读出 | 均分加读出 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 拟合折外 49 局胜局 | 6 | 5 | 6 | 5 | 5 |
| 拟合折外分支展开 | 31,712 | 30,575 | 30,729 | 31,299 | 30,807 |
| 回顾 25 局胜局 | 4 | 5 | 4 | 5 | 3 |
| 回顾分支展开 | 14,989 | 15,138 | 14,744 | 14,362 | 15,488 |
| 回顾终选估值次数 | 100 | 300 | 100 | 200 | 400 |

两种组合的折外胜局与前三均分相同，均漏掉单牌面解出的 7568 和学习读出解出的 7551。回顾集上，单牌面加读出保住四晋级单牌面的 4 个胜局并补回 7988，少展开 627 个节点。相对前三均分，补回 7988、8029，丢失 7901、7969。均分加读出仍解出 7988，但相对前三均分丢失 7901、7969、8036。学习读出独有的 7996 在两种组合中均未解出。

两次报告逐字节一致。核验复现 222 个单项对照、98 个折外名次和配置及 50 个回顾名次和配置。独立复搜 146 条不同的已选队列，并精确复放 17 条胜路。 [逐局名次和对照](../reports/four_finalist_rank_fusion_7351_8050/comparison.json) · [独立核验](../reports/four_finalist_rank_fusion_7351_8050/verification.json)

~~~powershell
$primary = 'reports/four_finalist_rank_fusion_7351_8050'
$copy = 'reports/four_finalist_rank_fusion_7351_8050_reproduction'
$source = 'reports/four_finalist_readout_7351_8050/verification.json'
python -B -m benchmarks.compare_four_finalist_rank_fusion --verification $source --output-dir $copy
python -B -m benchmarks.compare_four_finalist_rank_fusion --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级名次和的独立 50 局

首次使用预留的 8051–8100。运行前核对发牌与已有评估、拟合、回顾及冻结模型的训练和校准分区隔离。基线逐局实跑正式终端的 `--fusion-two-stage`。两个候选沿用原路由、八候选与 20 节点冻结首档，选择四条队列探测至 30 节点。候选终选分别使用单牌面冻结估值，以及同一暂停牌面上单牌面与冻结读出的等权名次和。每项评分及名次和并列时沿用原八候选顺序。三组关闭补搜，全局上限为 5,000 节点，完成探测后所选队列累计上限为 1,080 节点。8101–8150 继续预留。

| 独立 50 局 | 现行两晋级 | 四晋级单牌面 | 四晋级名次和 |
| --- | ---: | ---: | ---: |
| 解出发牌 | 34 | 34 | 34 |
| 实际展开节点 | 82,968 | 83,084 | 82,956 |
| 首档估值次数 | 40 | 40 | 40 |
| 终选估值次数 | 10 | 20 | 40 |

三组胜局逐局一致。32 局在首轮结束，13 局走原队列续搜，5 局进入模型分支且均未解出。8065 的可解坐标 10 和 8088 的可解坐标 15 都进入三组终选。三组在 8065 选坐标 20，在 8088 选坐标 27。8088 的坐标 15 与 27 名次和均为 3，原八候选顺序把坐标 27 排在前面。名次和相对四晋级单牌面只改选 8057，该局仍未解出，少展开 128 个节点。相对现行两晋级，名次和少展开 12 个节点。

两次各实跑 150 个配置，报告与 34 份胜局轨迹逐字节一致。独立核验复搜 40 条原坐标候选和 9 条不同的终选队列，精确复放 34 份胜路。 [逐局独立对照](../reports/four_finalist_rank_holdout_8051_8100/comparison.json) · [独立核验](../reports/four_finalist_rank_holdout_8051_8100/verification.json)

~~~powershell
$primary = 'reports/four_finalist_rank_holdout_8051_8100'
$copy = 'reports/four_finalist_rank_holdout_8051_8100_reproduction'
$source = 'reports/four_finalist_rank_fusion_7351_8050/verification.json'
python -B -m benchmarks.compare_four_finalist_rank_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_four_finalist_rank_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级名次和首名并列回查

用冻结折头和全量读出回查 49 局折外、25 局回顾及 8051–8100 的 5 个模型分支。固定原八候选、实际四条晋级队列、冻结单牌面和读出的等权名次和，以及 1,080 节点终选上限。只对名次和最小值并列的发牌增加两次实跑，分别在同分队列中优先单牌面名次或学习读出名次。各组件内部同分继续沿用八候选原顺序。核对首名唯一的发牌，并保留 8101–8150 用于后续独立对照。

| 回查范围 | 首名并列 | 原候选顺序胜局 | 单牌面优先胜局 | 读出优先胜局 |
| --- | ---: | ---: | ---: | ---: |
| 49 局折外 | 14 | 5 | 5 | 5 |
| 25 局回顾 | 7 | 5 | 5 | 5 |
| 最近独立批次的 5 个模型分支 | 2 | 0 | 0 | 1 |

读出优先在 8088 由坐标 27 改选坐标 15，沿原晋级队列在预算内解出。该局的两条队列原名次和均为 3。单牌面优先只在 8057 改选，仍未解。8065 首名唯一，三组均选坐标 20。折外读出优先多展开 91 个节点，回顾和 5 个独立模型分支分别少展开 403、405 个节点。折外与回顾的 10 个原有胜局均保留。本回查使用了已观察的 8088，下一批检验会使用未见发牌。

两次复跑逐字节一致。核验复现 79 个原始配置与 46 个并列改选配置，独立复搜 105 条已选队列，并精确复放 14 条胜路。集中维护重跑最近三个节点的核验入口，核对 68 个文件引用，清理 6 份一致的复跑报告与 35 份轨迹副本。 [逐局并列对照](../reports/four_finalist_rank_ties_7351_8100/comparison.json) · [独立核验](../reports/four_finalist_rank_ties_7351_8100/verification.json)

~~~powershell
$primary = 'reports/four_finalist_rank_ties_7351_8100'
$copy = 'reports/four_finalist_rank_ties_7351_8100_reproduction'
$source = 'reports/four_finalist_rank_holdout_8051_8100/verification.json'
python -B -m benchmarks.compare_four_finalist_rank_ties --verification $source --output-dir $copy
python -B -m benchmarks.compare_four_finalist_rank_ties --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级同分规则的独立 50 局

首次使用 8101–8150，实跑现行两条至 50 节点，以及四条至 30 节点的两种等权名次和。两种名次和使用同一冻结单牌面、冻结读出和实际晋级队列，分别在最小名次和并列时按原候选顺序或优先学习读出。三组共享冻结首档和原分流，全局上限 5,000 节点，正常终选累计上限 1,080 节点，关闭补搜。核对 4,350 个历史发牌和模型数据分割，8151–8200 继续预留。

| 独立 50 局 | 现行两晋级 | 四晋级原候选顺序 | 四晋级同分读出优先 |
| --- | ---: | ---: | ---: |
| 解出局数 | 35 | 36 | 35 |
| 模型分支中解出 | 2 | 3 | 2 |
| 晋级覆盖可解首步的发牌数 | 2 | 3 | 3 |
| 实际展开节点 | 89,359 | 88,665 | 89,388 |
| 晋级估值次数 | 64 | 64 | 64 |
| 终选估值次数 | 16 | 64 | 64 |

32 局在首轮结束，10 局走原队列续搜，8 局进入模型分支。八候选在 8106、8108、8122 含预算内可解首步。8122 的坐标 27 首档排名第 3，只在四晋级中进入终选，与 31、22 的名次和同为 4。原候选顺序选中 27，完整胜路 94 步。读出优先与现行两晋级均选 31，达到预算后仍未解。首名并列还见于 8107、8127、8129，读出优先另在 8107 改选，两组均未解。四晋级沿原候选顺序保留现行全部 35 局胜局，少展开 694 个节点。读出优先较原候选顺序少解 1 局，多展开 723 个节点。

两次独立实跑各 150 个配置，报告和 36 份胜局轨迹逐字节一致。核验复搜 64 个首步候选和 14 条不同的终选队列，精确重跑全部 36 份胜路。下一批将冻结同样三组做独立复测，并汇总两批逐发牌的配对结果。 [逐局独立对照](../reports/four_finalist_tie_holdout_8101_8150/comparison.json) · [独立核验](../reports/four_finalist_tie_holdout_8101_8150/verification.json)

~~~powershell
$primary = 'reports/four_finalist_tie_holdout_8101_8150'
$copy = 'reports/four_finalist_tie_holdout_8101_8150_reproduction'
$source = 'reports/four_finalist_rank_ties_7351_8100/verification.json'
python -B -m benchmarks.compare_four_finalist_tie_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_four_finalist_tie_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 四晋级同分规则的独立百局

首次使用 8151–8200，沿用 8101–8150 的冻结模型、首档估值、分流和终选规则。固定现行两条至 50 节点，以及四条至 30 节点的原候选顺序和同分读出优先。每组全局上限为 5,000 节点，正常终选累计 1,080 节点，关闭补搜。校验两批输入的来源及摘要，逐局合并 8101–8200 的结果。8201–8250 继续预留。

| 对照指标 | 现行两晋级 | 四晋级原候选顺序 | 四晋级同分读出优先 |
| --- | ---: | ---: | ---: |
| 8151–8200 解出局数 | 37 | 37 | 37 |
| 8151–8200 实际展开节点 | 76,103 | 76,387 | 76,171 |
| 百局解出局数 | 72 | 73 | 72 |
| 百局晋级覆盖可解首步的发牌数 | 3 | 4 | 4 |
| 百局实际展开节点 | 165,462 | 165,052 | 165,559 |
| 百局晋级估值次数 | 144 | 144 | 144 |
| 百局终选估值次数 | 36 | 144 | 144 |

复测的 10 个模型分支中，只有 8199 的八候选含 1,080 节点内的可解首步，三组均选中坐标 22 并解出。8169、8177 触发首名并列，读出优先改选，两组仍未解。两批合计 68 局在首轮结束、14 局走原队列续搜、18 局进入模型分支。4 局的八候选含预算内可解首步，6 局触发首名并列，读出优先改选 4 局。唯一的配对胜负差异仍为 8122。四晋级原候选顺序合计少展开 410 个节点，终选估值增加 108 次。新增胜局仍只出现在第一批，继续沿用现行入口设置。

两次复测各实跑 150 个配置，报告和 37 份胜局轨迹逐字节一致。独立核验复搜百局中的全部 144 条首步候选和 31 条终选队列，精确重跑两批的 73 份胜路。 [复测逐局与百局汇总](../reports/four_finalist_tie_holdout_8151_8200/comparison.json) · [独立核验](../reports/four_finalist_tie_holdout_8151_8200/verification.json)

~~~powershell
$primary = 'reports/four_finalist_tie_holdout_8151_8200'
$copy = 'reports/four_finalist_tie_holdout_8151_8200_reproduction'
$source = 'reports/four_finalist_tie_holdout_8101_8150/verification.json'
python -B -m benchmarks.compare_four_finalist_tie_holdout --replicate $source --output-dir $copy
python -B -m benchmarks.compare_four_finalist_tie_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 独立百局的全首步两档回查

回查 8101–8200 的 18 个模型分支，在 625 个合法首步坐标上各搜索至累计 1,080 节点；610 条仍可续搜的队列继续至累计 1,250 节点。两档均使用现行搜索优先级、深度和对称处理，保留各组实际入围、晋级和终选坐标。按搜索档位分别查验预算内无胜步、对称类漏入围、代表坐标漏入围、漏晋级和漏终选。保留 8201–8250 供独立对照。

| 诊断项 | 累计 1,080 节点 | 累计 1,250 节点 |
| --- | ---: | ---: |
| 有可解首步的牌局 | 5 | 7 |
| 可解首步坐标 | 15 | 29 |
| 可解首步所在的对称类数 | 5 | 11 |
| 八候选覆盖可解首步的牌局 | 4 | 5 |
| 八候选覆盖可解首步所在对称类的牌局 | 4 | 6 |

在 1,080 节点档，14 局的八候选没有可解首步。8177 的坐标 5 可解，所在对称类未入围；其余 13 局的所有合法首步均未解。8122 的可解坐标 27 已入围，在现行两晋级未晋级，四晋级原候选顺序选中并解出，读出优先最终漏选。

在 1,250 节点档，8176 的坐标 18–21 可解，均未入围。8190 的坐标 1 可解，已经入围但三组均未晋级。8177 新增坐标 4 可解，八候选的坐标 3 与它同类，仍未解。三组原来选中的队列在加档后均无新增胜局。

两次扫描的报告和 29 份胜局轨迹逐字节一致。独立核验重跑 1,250 个固定档位搜索、54 个实际终选配置和 31 条不同的终选队列。集中维护重跑两批终选对照及本节回查的核验入口，核对 116 个不同的文件引用，清理 6 份已比对的报告与 102 份轨迹副本。 [两档逐坐标回查](../reports/four_finalist_tie_successors_8101_8200/successors.json) · [独立核验](../reports/four_finalist_tie_successors_8101_8200/verification.json)

~~~powershell
$primary = 'reports/four_finalist_tie_successors_8101_8200'
$copy = 'reports/four_finalist_tie_successors_8101_8200_reproduction'
$source = 'reports/four_finalist_tie_holdout_8151_8200/verification.json'
python -B -m benchmarks.analyze_four_finalist_tie_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_four_finalist_tie_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 固定 5,000 节点的首轮预算回查

在已观察的 8101–8200 上完整复跑首轮 3,750、3,500 和 3,250 节点。剩余预算分别为 1,250、1,500 和 1,750，三组共用 2,500 次展开的窗口规则，按各自的首轮进展决定原队列续搜或模型分支。固定冻结模型、八候选、首档 20 节点、两条晋级至 50 节点，并关闭附加补搜。完整模型探测后的单队列累计上限依次为 1,080、1,330、1,580 节点。上轮终端基线作为逐局核对来源，8201–8250 继续预留。

| 首轮／剩余预算 | 解出局数 | 实际展开节点 | 首轮结束 | 原队列续搜 | 模型分支 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,750／1,250 | 72 | 165,462 | 68 | 14 | 18 |
| 3,500／1,500 | 72 | 164,500 | 67 | 16 | 17 |
| 3,250／1,750 | 69 | 169,279 | 64 | 23 | 13 |

3,500 组的胜局与现行逐局相同。8105 从首轮结束转为原队列续搜，沿当时的相同队列解出。8107 从模型分支转为原队列续搜，仍未解。3,250 组将 8106、8108、8199 从模型分支转为原队列续搜，三局改走原队列后均未解。两种候选分配均无新增胜局。3,250 组累计多展开 3,817 个节点。

两次各实跑 300 个配置，报告逐字节一致。核验独立重跑全部配置，匹配 100 个归档终端基线。三组的所有胜路均可引用现有的 72 份轨迹，逐局在实际预算下重算并核对动作。 [预算分配逐局对照](../reports/routed_initial_budget_splits_8101_8200/comparison.json) · [独立核验](../reports/routed_initial_budget_splits_8101_8200/verification.json)

~~~powershell
$primary = 'reports/routed_initial_budget_splits_8101_8200'
$copy = 'reports/routed_initial_budget_splits_8101_8200_reproduction'
$source = 'reports/four_finalist_tie_holdout_8151_8200/verification.json'
python -B -m benchmarks.compare_routed_initial_budget_splits --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_initial_budget_splits --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 首轮 3,500 节点的独立 50 局

首次启用 8201–8250，配对现行 `--fusion-two-stage` 的首轮 3,750 节点和候选首轮 3,500 节点。两组总上限为 5,000 节点，共用 2,500 次展开的分流窗口、冻结模型、八候选、20 节点探测和两条至 50 节点的晋级规则。完整探测后终选累计上限分别为 1,080 和 1,330 节点。归档校验覆盖 4,450 个历史发牌和冻结模型数据分割，8251–8300 继续预留。

| 方案 | 解出局数 | 实际展开节点 | 首轮结束 | 原队列续搜 | 模型分支 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮 3,750 | 29 | 93,355 | 28 | 13 | 9 |
| 首轮 3,500 | 29 | 93,301 | 28 | 13 | 9 |

两组胜局和分流逐局一致。9 个模型分支均选中相同的首步，两组均未解出。3,500 组少展开 54 个节点，约占整批现行展开的 0.06%。观察百局中的节省幅度在独立批次未复现，现行入口继续使用 3,750 节点。

两次各实跑 100 个配置，报告和 29 份胜局轨迹逐字节一致。独立核验逐局重跑两组分流与搜索，复查 18 个模型分支配置，并精确重跑 29 份不同胜路。 [逐局独立对照](../reports/routed_budget_split_holdout_8201_8250/comparison.json) · [核验记录](../reports/routed_budget_split_holdout_8201_8250/verification.json)

~~~powershell
$primary = 'reports/routed_budget_split_holdout_8201_8250'
$copy = 'reports/routed_budget_split_holdout_8201_8250_reproduction'
$source = 'reports/routed_initial_budget_splits_8101_8200/verification.json'
python -B -m benchmarks.compare_routed_budget_split_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_budget_split_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 首轮暂停后的双路线回查

合并已观察的 8101–8250，取现行首轮 3,750 节点后仍有可续搜队列的发牌。每局实跑两条路线，一条沿原队列续搜至累计 5,000 节点，另一条使用相同的 1,250 节点剩余预算，从初始牌面按冻结模型探测八个首步，首档 20 节点、两条晋级至 50 节点，正常终选队列累计上限 1,080 节点。两条路线共用同一个首轮暂停结果，关闭附加补搜。核对现行 2,500 次展开窗口选中的路线是否与归档实际结果一致，8251–8300 继续预留。

| 54 个暂停局的路线 | 实际解出 | 暂停后展开 | 含首轮展开 |
| --- | ---: | ---: | ---: |
| 全走原队列续搜 | 4 | 50,703 | 213,682 |
| 全走模型分支 | 6 | 37,462 | 200,441 |
| 现行窗口逐局分流 | 5 | 42,054 | 205,033 |

原队列独有 8124、8176、8210、8228。模型分支独有 8106、8108、8117、8186、8199、8235。两条路线均可解的牌局为 0，两条均未解的为 44。现行窗口各选 27 局，漏掉原队列可解的 8176、8210 和模型分支可解的 8117、8186、8235。加上 96 个首轮直接胜局，现行合计解出 101 局；逐局取可解路线得到的观察上限为 106 局。

两次各实跑 108 个配置，报告和 5 份新增胜路逐字节一致。独立核验重跑首轮、两种路线及模型终选，复核 54 个实际窗口结果和 10 份不同胜路。集中维护再次运行预算回查、独立 50 局和本节双路线回查的核验入口，核对 124 个不同的文件引用，清理 6 份已比对的报告和 34 份轨迹副本。 [逐局双路线回查](../reports/paused_initial_routes_8101_8250/comparison.json) · [独立核验](../reports/paused_initial_routes_8101_8250/verification.json)

~~~powershell
$primary = 'reports/paused_initial_routes_8101_8250'
$copy = 'reports/paused_initial_routes_8101_8250_reproduction'
$source = 'reports/routed_budget_split_holdout_8201_8250/verification.json'
python -B -m benchmarks.compare_paused_initial_routes --verification $source --output-dir $copy
python -B -m benchmarks.compare_paused_initial_routes --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 分流窗口选择与观察段复核

沿用 8101–8250 已核验的双路线归档，首轮 3,750 节点、剩余 1,250 节点。首轮暂停时，有归堆峰值且距首次达到峰值的展开次数小于窗口才沿原队列续搜。8101–8200 对照六种窗口，按丢失现行胜局最少、新增胜局最多、展开最少、窗口最短依次排序。窗口确定后，在已观察的 8201–8250 只复核选中窗口和现行 2,500 次窗口。8251–8300 继续预留。

| 8101–8200 窗口 | 解出 | 新增胜局 | 丢失胜局 | 实际展开节点 |
| --- | ---: | --- | --- | ---: |
| 250 | 74 | 8117、8186 | 无 | 160,472 |
| 1,000 | 74 | 8117、8186 | 无 | 160,749 |
| 1,500 | 74 | 8117、8186 | 无 | 161,662 |
| 2,000 | 72 | 无 | 无 | 163,656 |
| 2,500 | 72 | 无 | 无 | 165,462 |
| 3,000 | 71 | 8176 | 8106、8199 | 167,784 |

250、1,000 和 1,500 次窗口解出相同的 74 局，250 次窗口以展开最少入选。它在选择段将 13 局从原队列续搜改为模型分支，少展开 4,990 个节点。在 8201–8250 的观察段复核中，250 次窗口将 11 局改走模型分支，保住现行 29 个胜局并补回 8235，实际展开从 93,355 降到 92,129。两段合计补回 3 局，少展开 6,216 个节点。

两次归档计算逐字节一致。核验独立重算选择段 600 个配置和复核段 100 个配置，实跑 24 个改选路线，逐步匹配 3 份新增胜路。 [逐局窗口对照](../reports/paused_route_windows_8101_8250/comparison.json) · [独立核验](../reports/paused_route_windows_8101_8250/verification.json)

~~~powershell
$primary = 'reports/paused_route_windows_8101_8250'
$copy = 'reports/paused_route_windows_8101_8250_reproduction'
$source = 'reports/paused_initial_routes_8101_8250/verification.json'
python -B -m benchmarks.calibrate_paused_route_windows --verification $source --output-dir $copy
python -B -m benchmarks.calibrate_paused_route_windows --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 250 次分流窗口的独立 50 局

首次启用 8251–8300，对照现行终端 `--fusion-two-stage` 的 2,500 次展开窗口与已冻结的 250 次展开窗口。两组使用同一冻结模型，首轮 3,750、剩余 1,250 节点，探测八候选至 20 节点、两条晋级至 50 节点，关闭附加补搜。正常终选队列累计上限 1,080 节点。归档核对 4,500 个历史发牌及冻结模型的数据分割，8301–8350 继续预留。

| 8251–8300 | 现行 2,500 次窗口 | 250 次窗口 |
| --- | ---: | ---: |
| 解出局数 | 38 | 36 |
| 实际展开节点 | 65,668 | 64,192 |
| 首轮结束 | 34 | 34 |
| 原队列续搜 | 12 | 3 |
| 模型分支 | 4 | 13 |

250 次窗口把 9 局从原队列续搜改为模型分支，丢失 8256、8286 两个胜局，少展开 1,476 个节点。8256 的原队列胜路有 124 步，改走模型分支后选坐标 19；8286 的原队列胜路有 140 步，改走模型分支后选坐标 33。两个模型终选队列均在累计 1,080 节点内未解。观察段新增胜局的效果在独立批次未复现，现行分流继续使用 2,500 次窗口。

两次各实跑 100 个配置，报告和 38 份胜局轨迹逐字节一致。核验逐局重跑两组分流与搜索，另强制复跑两个胜负分歧局的两条路线。 [逐局独立对照](../reports/paused_route_window_holdout_8251_8300/comparison.json) · [独立核验](../reports/paused_route_window_holdout_8251_8300/verification.json)

~~~powershell
$primary = 'reports/paused_route_window_holdout_8251_8300'
$copy = 'reports/paused_route_window_holdout_8251_8300_reproduction'
$source = 'reports/paused_route_windows_8101_8250/verification.json'
python -B -m benchmarks.compare_paused_route_window_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_paused_route_window_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 分流独立批次的全首步回查

回查 8251–8300 中任一组进入模型分支的发牌。同局两组都进入模型分支时共用同一条已核验模型记录。逐个枚举合法首步坐标及其对称类，先搜索至累计 1,080 节点，仍可续搜的队列继续至累计 1,250 节点。沿用现行搜索优先级、深度和对称处理。每档分别核对胜步是否在八候选、晋级或最终选中的队列中，并保留窗口改选牌局的原队列续搜结果。8301–8350 继续预留。

| 13 个模型分支，共 454 个合法首步 | 累计 1,080 节点 | 累计 1,250 节点 |
| --- | ---: | ---: |
| 有可解首步的牌局 | 2 | 3 |
| 可解坐标 | 5 | 9 |
| 八候选含可解坐标的牌局 | 1 | 2 |
| 原终选坐标可解的牌局 | 0 | 0 |

8256 的坐标 31–34 在两档均可解，坐标 31 已晋级，实际终选选了 19。8286 的全部合法首步在两档均未解，原队列的 140 步胜路重放通过。8260 的可解坐标 15 所在对称类漏在八候选外。8296 仅在较高档存在可解首步，入围的坐标 22 未晋级。提高上限后，原终选队列没有新增胜局。

两次扫描的报告和 9 份首步胜局轨迹逐字节一致。核验独立重跑 908 个固定档位搜索、13 个模型分支配置和 9 个改选局的原队列续搜，精确复现 8256 与 8286 的原队列胜路。集中维护重跑窗口回顾、独立 50 局和全首步诊断的核验入口，核对 71 个不同的文件引用，清理 6 份复跑报告和 47 份轨迹副本。 [逐坐标回查](../reports/paused_route_window_successors_8251_8300/successors.json) · [独立核验](../reports/paused_route_window_successors_8251_8300/verification.json)

~~~powershell
$primary = 'reports/paused_route_window_successors_8251_8300'
$copy = 'reports/paused_route_window_successors_8251_8300_reproduction'
$source = 'reports/paused_route_window_holdout_8251_8300/verification.json'
python -B -m benchmarks.analyze_window_holdout_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_window_holdout_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 待展开队列归堆信号回顾

在已观察的 8101–8300 对照现行 2,500 次窗口、250 次窗口，以及在 250 次窗口上加入待展开队列信号。首轮 3,750 节点后，若前 20 个待展开牌面中有一个归堆数距峰值至多一张且可立即归堆，则沿原队列继续。三组共享 5,000 节点总上限和同一冻结模型分支。每局重跑首轮并检查暂停位置；已记录的路线沿用核验结果，缺少的原队列续搜直接从这次暂停续到总上限。8301–8350 继续预留。

| 已观察批次 | 2,500 次窗口胜局 | 250 次窗口胜局 | 250 次加归堆信号胜局 |
| --- | ---: | ---: | ---: |
| 8101–8200 | 72 | 74 | 73 |
| 8201–8250 | 29 | 30 | 30 |
| 8251–8300 | 38 | 36 | 36 |
| 合计 | 139 | 140 | 139 |
| 实际展开节点合计 | 324,485 | 316,793 | 324,262 |

70 局在首轮暂停，25 局触发归堆信号，其中 20 局从短窗口的模型分支改为原队列续搜。信号保留了短窗口补回的 8117、8186、8235。8256、8286 均未触发，仍漏解；8106 触发后改走原队列，新增一局失利。8266、8270 的原队列此前无归档，补跑至累计 5,000 节点均未解。加信号较短窗口少解 1 局、多展开 7,469 个节点。

两次报告逐字节一致。独立核验用完整暂停队列重跑 200 个首轮及 70 份快照，实际重跑 20 个归堆信号改选和 2 条补测路线。 [逐局信号对照](../reports/paused_queue_home_signal_8101_8300/comparison.json) · [独立核验](../reports/paused_queue_home_signal_8101_8300/verification.json)

~~~powershell
$primary = 'reports/paused_queue_home_signal_8101_8300'
$copy = 'reports/paused_queue_home_signal_8101_8300_reproduction'
$source = 'reports/paused_route_window_holdout_8251_8300/verification.json'
python -B -m benchmarks.compare_paused_queue_home_signal --verification $source --output-dir $copy
python -B -m benchmarks.compare_paused_queue_home_signal --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 分流分歧局的等预算短续搜

在已观察的 8101–8300 中，两种窗口对 33 局作出不同的分流。沿用 167 局的共同路线结果。对有分歧的 33 局，从首轮 3,750 节点的原队列暂停点分别续搜 100 或 250 节点，仍未解则把剩余 1,150 或 1,000 节点交给冻结模型分支。模型探测仍为八候选、首档 20 节点、两条晋级至 50 节点，完整探测后的终选上限分别为 980 和 830 节点。两组总上限均为 5,000 节点。8301–8350 继续预留。

| 8101–8300 方案 | 解出 | 实际展开节点 | 从 33 局直接续搜解出 | 从 33 局模型分支解出 |
| --- | ---: | ---: | ---: | ---: |
| 现行 2,500 次窗口 | 139 | 324,485 | 2 | 0 |
| 250 次窗口 | 140 | 316,793 | 0 | 3 |
| 先续搜 100 节点 | 139 | 317,175 | 0 | 2 |
| 先续搜 250 节点 | 137 | 317,687 | 0 | 0 |

现行方案在这 33 局沿原队列解出 8256、8286。两种短续搜均未在试探阶段解出牌局，这两局转进模型后仍未解。100 节点方案保住短窗口的 8186、8235，漏掉 8117。250 节点方案丢失短窗口新增的全部三局。100 节点方案与现行同为 139 局，胜局名单替换了两局，总展开少 7,310 个节点。其实际展开较短窗口多 382 个节点。

两次实跑的报告与 2 份胜路逐字节一致。独立核验重跑 66 个配置，比较各次短续搜与相同累计上限的直接搜索，并验证最终模型队列及预算。 [逐局预算回查](../reports/paused_queue_preview_8101_8300/comparison.json) · [独立核验](../reports/paused_queue_preview_8101_8300/verification.json)

~~~powershell
$primary = 'reports/paused_queue_preview_8101_8300'
$copy = 'reports/paused_queue_preview_8101_8300_reproduction'
$source = 'reports/paused_queue_home_signal_8101_8300/verification.json'
python -B -m benchmarks.compare_paused_queue_preview --verification $source --output-dir $copy
python -B -m benchmarks.compare_paused_queue_preview --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 分流分歧胜路的最小节点上限

针对 8101–8300 的 33 个分流分歧局，对只有一条归档路线解出的五局测量最小保留节点上限。原队列从首轮 3,750 节点的实际暂停位置继续；模型路线固定原来晋级并选中的队列，从累计 50 节点起续搜。每次将累计上限加一，找到第一条胜路后，从新建牌面独立重跑临界值减一、临界值、临界值加一以及归档上限。三局模型路线各额外实跑刚低一档及刚够的完整两级探测配置，检查分数、晋级、终选和开销。

| seed | 可解路线 | 所选队列最小累计上限 | 模型探测额外开销 | 给原队列的预算条件 |
| --- | --- | ---: | ---: | --- |
| 8117 | 模型首步 8 | 1,078 | 170 | 至多 2 |
| 8186 | 模型首步 20 | 860 | 170 | 至多 220 |
| 8235 | 模型首步 18 | 925 | 170 | 至多 155 |
| 8256 | 原队列 | 4,773 | 0 | 至少 1,023 |
| 8286 | 原队列 | 4,102 | 0 | 至少 352 |

两档探测累计分配 220 节点，其中选中队列已经用掉的 50 节点计入其累计上限，额外开销为 170 节点。保住三条模型胜路至少需要 1,248 节点，保住两条原队列胜路至少需要 1,023 个附加节点。固定首轮 3,750 节点时，统一分配的总预算至少为 6,021 节点，现行 5,000 节点少 1,021 个节点。这个区间只针对五条已核验胜路与固定的模型终选。

两次逐节点扫描各确认 4,088 个未解上限，报告与 5 份临界胜局轨迹逐字节一致。独立核验重跑 20 次固定上限的搜索、6 次完整模型探测及临界胜路。集中维护重跑归堆信号、等预算短续搜和临界预算三个归档的核验入口，核对 28 个不同的文件引用，清理 6 份复跑报告和 7 份轨迹副本。 [临界节点报告](../reports/queue_preview_limits_8101_8300/comparison.json) · [独立核验](../reports/queue_preview_limits_8101_8300/verification.json)

~~~powershell
$primary = 'reports/queue_preview_limits_8101_8300'
$copy = 'reports/queue_preview_limits_8101_8300_reproduction'
$source = 'reports/paused_queue_preview_8101_8300/verification.json'
python -B -m benchmarks.measure_queue_preview_limits --verification $source --output-dir $copy
python -B -m benchmarks.measure_queue_preview_limits --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 首轮暂停牌面与开局候选的冻结价值对照

在已观察的 8101–8300 上，为所有首轮暂停局的前 20 个待展开牌面和实际八候选的开局后继计算同一冻结状态价值。八候选复用筛选全部合法首步时形成的分数。取八候选最高值减待展开牌面最高值作为分差，按正负分别选模型分支或原队列，分差为零时沿用现行窗口。两条路线共享 5,000 节点总上限，复用已核验的配对结果并补测缺失路线。按三个观察段核对独有胜局的分差排序和逐局配对，8301–8350 继续预留。

| 已观察批次 | 暂停局 | 原队列独有 | 模型分支独有 | 现行窗口解出 | 分差择路解出 | 分差排序 AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8101–8200 | 32 | 2 | 5 | 72 | 70 | 0.40 |
| 8201–8250 | 22 | 2 | 1 | 29 | 30 | 0.50 |
| 8251–8300 | 16 | 4 | 0 | 38 | 36 | — |
| 合计 | 70 | 8 | 6 | 139 | 136 | 0.542 |

合计有 14 局只有一条路线可解，另外 56 局两条路线均未解。两类独有胜局交叉形成的 48 对中，26 对按预期有更高的模型分差。分差择路命中 5 个原队列独有胜局和 1 个模型独有胜局，现行窗口分别命中 6 个和 3 个。分差改选 39 局，补回 8176、8210，丢失 8106、8124、8199、8256、8286，实际展开从 324,485 增至 331,309。AUC 衡量独有胜局的分差排序，最近一批只有原队列独有胜局，无法单批计算。

共估值 1,400 个待展开牌面和 2,429 个合法开局后继，560 个八候选牌面直接复用筛选分数。补测 5 条缺失路线，均未解。两次报告逐字节一致；核验用完整暂停队列重算 70 局的估值，核对两组牌面的特征格式，独立重跑 5 条补测路线。 [逐局冻结估值](../reports/paused_route_values_8101_8300/comparison.json) · [独立核验](../reports/paused_route_values_8101_8300/verification.json)

~~~powershell
$primary = 'reports/paused_route_values_8101_8300'
$copy = 'reports/paused_route_values_8101_8300_reproduction'
$source = 'reports/paused_queue_home_signal_8101_8300/verification.json'
python -B -m benchmarks.compare_paused_route_values --verification $source --output-dir $copy
python -B -m benchmarks.compare_paused_route_values --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两晋级终选的 50 节点暂停标签

使用 8101–8300 的首轮暂停发牌，按冻结首档评分和原八候选实跑两晋级，保存每条实际晋级队列在累计 50 节点时用于终选估值的牌面。标签来自该队列续搜至累计 1,080 节点的真实胜负，保存发牌、合法首步坐标、对称类、暂停来源和搜索计数。8101–8250 归入拟合候选，8251–8300 单独保留作观察复核，两个 JSONL 按发牌隔离。8301–8350 继续预留。

| 分区 | 发牌数 | 50 节点暂停牌面 | 可解队列 | 同局胜负对 |
| --- | ---: | ---: | ---: | ---: |
| 8101–8250 拟合候选 | 54 | 108 | 7 | 7 |
| 8251–8300 观察复核 | 16 | 32 | 1 | 1 |

拟合候选中的胜负对来自 8106、8108、8117、8186、8199、8235 和 8246。8246 的可解首步 31 已经晋级，原终选选了 4。观察复核中只有 8256 构成胜负对，可解首步 31 已晋级，原终选选了 19。两份数据合计 8 条可解队列，其中 6 条已被原终选选中。复核段只有一个同局胜负对，训练时保留整段按发牌复核。

两次实跑的报告、两个 JSONL 和 8 份胜局轨迹逐字节一致。核验重跑 70 个原两档模型分支，从新建队列直接构建 140 个 50 节点暂停牌面，再按累计 1,080 节点核对全部标签。 [标签目录与逐局清单](../reports/two_finalist_pause_labels_8101_8300/comparison.json) · [独立核验](../reports/two_finalist_pause_labels_8101_8300/verification.json)

~~~powershell
$primary = 'reports/two_finalist_pause_labels_8101_8300'
$copy = 'reports/two_finalist_pause_labels_8101_8300_reproduction'
$source = 'reports/paused_route_values_8101_8300/verification.json'
python -B -m benchmarks.build_two_finalist_pause_labels --verification $source --output-dir $copy
python -B -m benchmarks.build_two_finalist_pause_labels --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两晋级终选读出的分组四折对照

合用 7201–7600 归档由冻结首档实际晋级的 42 局与 8101–8250 的 54 局拟合候选。两份数据使用同一冻结动作与价值模型，均采用 50 节点暂停牌面及累计 1,080 节点的队列胜负。96 局共有 15 个同局胜负对。冻结编码器和首档评分，只拟合终选线性读出，以同局胜负对计算损失。按发牌生成四折，分来源均衡同局胜负对。每折用实际队列对照冻结单牌面与拟合读出，首档、晋级次序和末档预算固定。全量重拟合并保存权重后才读取观察复核的 16 局。8301–8350 继续预留。

| 分区 | 冻结单牌面解出 | 成对读出解出 | 冻结单牌面展开节点 | 成对读出展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 96 局折外 | 11 | 10 | 64,850 | 65,231 |
| 16 局全量拟合后复核 | 0 | 0 | 10,271 | 10,089 |

每折有 72 局训练和 24 局验证，验证中历史胜负对各 2 个，新批次依次有 2、2、2、1 个。折外成对读出改选 36 局，补回 7297、7568、8246，丢失 7401、7480、8117、8235，多展开 381 个节点。观察复核改选 4 局，少展开 182 个节点。复核段唯一同局胜负对是 8256，两种评分均选坐标 19，胜步坐标 31 未被选中。

两次拟合的报告、四个折头与全量读出逐字节一致。独立核验重新拟合权重、核对编码器参数、实跑 192 个折外配置和 32 个复核配置，并独立重跑所选队列。集中维护重跑冻结价值分流、终选标签与分组拟合三个归档的核验入口，核对 42 个不同的文件引用，清理 6 份报告、2 份标签、1 份权重和 8 份轨迹的复跑副本。 [逐局读出对照](../reports/two_finalist_readout_7201_8300/comparison.json) · [冻结权重](../reports/two_finalist_readout_7201_8300/readout.json) · [独立核验](../reports/two_finalist_readout_7201_8300/verification.json)

~~~powershell
$primary = 'reports/two_finalist_readout_7201_8300'
$copy = 'reports/two_finalist_readout_7201_8300_reproduction'
$new = 'reports/two_finalist_pause_labels_8101_8300/verification.json'
$old = 'reports/matched_finalist_pause_labels_7201_7600/verification.json'
python -B -m benchmarks.train_two_finalist_readout --verification $new $old --output-dir $copy
python -B -m benchmarks.train_two_finalist_readout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两晋级终选读出的冻结分差门槛

在同一 96 局的四个外折内，比较全用冻结终选评分与五种改选门槛 0.005、0.01、0.02、0.04、0.08。冻结两队分差至多为门槛时，才由成对读出评分。每个外折只使用其训练发牌做四个分组内折拟合，以内折验证选择门槛。依次优先保住冻结胜局、补回更多胜局、减少展开节点、使用更保守的门槛。将选定的门槛与该外折已归档的成对读出配套，实跑终选。最终门槛由 96 局原始折外结果决定，全量读出与门槛确定后才读取单独保留的 16 局。8301–8350 继续预留。

四个外折依次选出 0.01、0.04、全用冻结评分和 0.01。外折合计 8 局进入学习评分，7360、7430 改选首步且仍未解。两组解出相同的 11 局，带门槛方案少展开 65 个节点。

用全部 96 局的原始折外结果定档时，0.01 与 0.02 都保住 11 个冻结胜局并补回 7568、8246。0.02 比 0.01 少展开 42 个节点，因此固定为最后的候选门槛。16 局观察复核中，8258、8287 改选首步，两组均未解，带门槛方案少展开 3 个节点。唯一有一条可解晋级队列的 8256，冻结分差约为 0.10550，两组均选坐标 19，漏掉可解坐标 31。

两次对照报告逐字节一致。核验重新拟合 16 个内折读出，重跑 192 个外折配置、32 个复核配置和 116 条已选队列，精确重放 11 条胜路。 [逐局和各档对照](../reports/two_finalist_score_gate_7201_8300/comparison.json) · [独立核验](../reports/two_finalist_score_gate_7201_8300/verification.json)

~~~powershell
$primary = 'reports/two_finalist_score_gate_7201_8300'
$copy = 'reports/two_finalist_score_gate_7201_8300_reproduction'
$source = 'reports/two_finalist_readout_7201_8300/verification.json'
python -B -m benchmarks.calibrate_two_finalist_score_gate --verification $source --output-dir $copy
python -B -m benchmarks.calibrate_two_finalist_score_gate --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两晋级冻结分差门槛的独立 50 局

首次启用 8301–8350。以现行 `--fusion-two-stage` 为基线，候选复用归档的全量成对读出和 0.02 门槛。两组保持 5,000 节点总上限、3,750 节点首轮和 2,500 次展开分流窗口。模型分支从八个首步探测至 20 节点，沿冻结评分选两条队列续至 50 节点。只有两条队列皆暂停且冻结值之差至多为 0.02 时，候选才用成对读出终选。完整探测后所选队列的累计上限为 1,080 节点。预先约定候选须保住所有基线胜局并至少新增一局，才进入后续采用评估。8351–8400 继续预留。

两组解出相同的 35 局，累计都展开 77,307 个节点。33 局止于首轮、10 局继续原队列、7 局进入模型分支。模型分支中只有 8312 解出。7 局的冻结分差都超过 0.02，最小的是 8346 的 0.05751，最大的是 8324 的 0.23448。门槛没有触发改选，候选未达到新增胜局的条件。 [逐局对照](../reports/two_finalist_score_gate_holdout_8301_8350/comparison.json)

两次运行的报告及 35 份胜局轨迹逐字节一致。核验重新运行 100 个配置，重跑两组的 14 条所选模型队列，并精确重放 35 条胜路。 [独立核验](../reports/two_finalist_score_gate_holdout_8301_8350/verification.json)

~~~powershell
$primary = 'reports/two_finalist_score_gate_holdout_8301_8350'
$copy = 'reports/two_finalist_score_gate_holdout_8301_8350_reproduction'
$gate = 'reports/two_finalist_score_gate_7201_8300/verification.json'
$prior = 'reports/paused_route_window_holdout_8251_8300/verification.json'
python -B -m benchmarks.compare_two_finalist_score_gate_holdout --verification $gate --previous-holdout $prior --output-dir $copy
python -B -m benchmarks.compare_two_finalist_score_gate_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 8301–8350 模型分支的全首步回查

从独立对照提取实际进入模型分支的 7 局。按原发牌枚举每个合法首步和对称类，分别核对该队列累计 1,080 和 1,250 节点的搜索结果。第二档从第一档的暂停点续搜。用归档的实际首步、八候选和晋级名单定位可解队列最早被漏掉的环节。另一条实际晋级队列若在 1,080 节点可解，使用同一归档成对读出回查无门槛终选，并记录原门槛是否允许改选。8351–8400 继续预留。

共扫描 238 个合法首步，223 条队列从 1,080 节点档续到 1,250。1,080 档有 15 个可解坐标，分属 4 个对称类，覆盖 8312、8327。8312 由现行配置解出。8327 的可解坐标 5 已入围，在 20 节点档排第三，冻结值比第二名低约 0.02058。1,250 档有 19 个可解坐标，分属 5 个对称类，新增可解发牌 8337。8337 已选中的坐标 28 在 1,250 档解出，另外四局在两档均未找到可解首步。7 局均没有另一条实际晋级队列能在 1,080 节点内解出，本次没有触发无门槛读出回查。 [逐坐标对照](../reports/two_finalist_gate_successors_8301_8350/successors.json)

两次扫描的报告和 19 份轨迹逐字节一致。核验独立重跑两个档位共 476 个固定上限配置与 7 个现行模型分支，精确重放 19 条胜路。集中维护重跑了门槛定档、独立 50 局和本节回查的验收入口，核对 86 个不同的文件引用，清理 4 份逐字节一致的复跑报告及核验记录和 54 份轨迹副本。 [独立核验](../reports/two_finalist_gate_successors_8301_8350/verification.json)

~~~powershell
$primary = 'reports/two_finalist_gate_successors_8301_8350'
$copy = 'reports/two_finalist_gate_successors_8301_8350_reproduction'
$source = 'reports/two_finalist_score_gate_holdout_8301_8350/verification.json'
python -B -m benchmarks.analyze_two_finalist_gate_holdout_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_two_finalist_gate_holdout_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 固定总预算下的两晋级与三晋级

在已观察的 8101–8350 对照现行两晋级和三晋级。两组沿用 5,000 节点总上限、首轮 3,750 节点及 2,500 次展开的分流窗口。在实际模型分支使用同一八候选和冻结首档评分，分别推进两条、三条队列至累计 50 节点，再用冻结估值选终局队列。第三条队列占用 30 节点，完整探测后终选累计上限由 1,080 降到 1,050。复用四批已核验的现行结果，另在实际模型分支实跑三晋级。在三晋级的实际终选上限内逐条独立搜索所有晋级队列，用于区分终选失误和预算不足。8351–8400 继续预留。

250 局中有 38 局进入模型分支。两晋级解出 174 局，三晋级解出 173 局。三晋级改选 8 局，少展开 398 个节点，丢失 8199 且没有补回胜局。8199 的原胜步是坐标 22，在 1,050 上限的独立搜索未解，三晋级最终改选坐标 14。

三晋级漏掉两条在 1,050 节点档可解的晋级队列。8122 的坐标 27 解出时展开 111 个节点，终选选了坐标 31。8327 的坐标 5 解出时展开 168 个节点，终选仍选坐标 28。两个可解首步都是八候选的原首名，也是冻结首档的第三名。 [逐局对照](../reports/routed_three_finalists_8101_8350/comparison.json)

两次对照报告逐字节一致。独立核验重跑 250 个现行配置、38 个三晋级配置及 114 次晋级队列的固定上限搜索，逐局核对已选胜路。 [独立核验](../reports/routed_three_finalists_8101_8350/verification.json)

~~~powershell
$primary = 'reports/routed_three_finalists_8101_8350'
$copy = 'reports/routed_three_finalists_8101_8350_reproduction'
$source = 'reports/two_finalist_score_gate_holdout_8301_8350/verification.json'
python -B -m benchmarks.compare_routed_three_finalists --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_three_finalists --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 八候选原首名的两晋级替换

8122、8327 的可解首步都是八候选的原首名、冻结首档第三名。在已观察的 8101–8350 实跑两种替换规则。八候选原首名恰好为冻结首档第三名且队列仍暂停时，用它替换第二名。两组分别用冻结评分终选，或在替换队列仍待搜时优先续搜它。总上限 5,000、首轮 3,750、分流窗口 2,500，完整探测后仍给最终队列 1,080 节点。8351–8400 保留作首次独立检验。

38 个模型分支中，11 局触发替换，均为基线未解局。只替换时改选 5 局，保住相同的 174 个胜局，少展开 289 个节点。优先续搜时改选 11 局，补回 8122 的坐标 27 和 8327 的坐标 5，胜路分别为 94 步、97 步，总共解出 176 局，少展开 1,169 个节点。用来提出规则的两局也包含在这个结果中。候选达到回顾对照的后续独立检验条件。 [逐局对照](../reports/routed_original_leader_8101_8350/comparison.json)

两次对照的报告和两份新增胜路逐字节一致。核验对齐 250 个现行结果，独立重跑 38 个现行模型分支与 76 个候选配置，精确重放两份新增胜路。 [独立核验](../reports/routed_original_leader_8101_8350/verification.json)

~~~powershell
$primary = 'reports/routed_original_leader_8101_8350'
$copy = 'reports/routed_original_leader_8101_8350_reproduction'
$source = 'reports/routed_three_finalists_8101_8350/verification.json'
python -B -m benchmarks.compare_routed_original_leader --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_original_leader --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 原首名替换的独立 50 局

首次启用 8351–8400。基线逐局运行现行 `--fusion-two-stage`。候选固定已归档的规则，当八候选原首名恰好排冻结首档第三且仍暂停时，用它替换第二名，晋级后如果仍可继续就优先续搜。两组使用同一冻结模型、5,000 节点总上限、3,750 首轮节点、2,500 次展开分流窗口和 1,080 节点终选上限。预设采用评估条件为保住所有基线胜局且至少新增一局。8401–8450 继续预留。

两组解出相同的 31 局。28 局止于首轮、15 局继续原队列、7 局进入模型分支；7 个模型分支均未解。8365 是唯一触发局，八候选原首名坐标 5 替换首档第二名坐标 13，终选从基线坐标 31 改成坐标 5。两组均未解，候选多展开 112 个节点，全批累计分别为 96,156 和 96,268。该规则仍为实验候选。 [逐局对照](../reports/routed_original_leader_holdout_8351_8400/comparison.json)

两次对照的报告和 31 份轨迹逐字节一致。独立核验重新运行 100 个配置，重跑 14 条所选模型队列并精确重放 31 条胜路。集中维护重跑晋级数、回顾替换与独立 50 局的三个核验入口，核对 220 个不同的文件引用，清理 3 份复跑报告和 33 份轨迹副本。 [独立核验](../reports/routed_original_leader_holdout_8351_8400/verification.json)

~~~powershell
$primary = 'reports/routed_original_leader_holdout_8351_8400'
$copy = 'reports/routed_original_leader_holdout_8351_8400_reproduction'
$source = 'reports/routed_original_leader_8101_8350/verification.json'
python -B -m benchmarks.compare_routed_original_leader_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_original_leader_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 8351–8400 模型分支的双路线回查

提取独立对照中实际进入模型分支的 7 局。从原始发牌重现 3,750 节点的首轮暂停，把原队列续到总上限 5,000。另逐一枚举合法首步和对称类，按相同搜索规则检查每条队列累计 1,080、1,250 节点的胜负。把已选坐标与独立固定预算搜索对齐，分别核对现行两晋级与原首名替换在入围、晋级、终选时的覆盖。1,250 档是单条首步队列的诊断上限，完整探测后的现行终选上限仍为 1,080。8401–8450 继续预留。

7 局的原队列继续到 5,000 均未解。共搜索 238 个合法坐标，233 条暂停队列继续到较高档。1,080 和 1,250 两档分别有 5 和 8 个可解坐标，均集中在 8365、8366 的两个对称类。8365 的两个实际终选坐标 31、5 在两档均未解，入围的可解坐标 23 冻结首档排第八，两组都未晋级。8366 的 18–21 只相差目标空闲格，1,080 档仅坐标 21 解出，入围代表 18 在 1,250 档才解出。坐标 18 在实跑的两组均未晋级。另外 5 局在两档均未找到可解首步。 [双路线与逐坐标记录](../reports/routed_original_leader_successors_8351_8400/successors.json)

两次回查的报告与 8 份胜路逐字节一致。核验独立重跑 476 个固定上限搜索、14 个模型分支配置和 7 条原队列，精确重放 8 条胜路。 [独立核验](../reports/routed_original_leader_successors_8351_8400/verification.json)

~~~powershell
$primary = 'reports/routed_original_leader_successors_8351_8400'
$copy = 'reports/routed_original_leader_successors_8351_8400_reproduction'
$source = 'reports/routed_original_leader_holdout_8351_8400/verification.json'
python -B -m benchmarks.analyze_original_leader_holdout_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_original_leader_holdout_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 首步后只整理空闲格的对照

合用 8301–8350 和 8351–8400 的全部 14 个实际模型分支。在首步落下后保持牌列和归堆顺序，比较原样、占用空闲格靠左、占用空闲格靠右。两种整理都按牌的键排序占用格，保留真实首步和原始坐标。每条队列分别在累计 1,080、1,250 节点下核对胜负。对整理后的每条胜路，逐步检查置换关系并映回原发牌，按坐标、对称类、入围与实际终选记录增减。此处只比较单条队列，8401–8450 继续预留。

1,080 档中，原样、占用格靠左、占用格靠右均有 20 个可解坐标，对称类数分别为 6、5、5。占用格靠左在 8312 增加坐标 29，丢失 8366 唯一可解的坐标 21。占用格靠右在 8366 补回坐标 18、19、20，包含入围代表 18，同时丢失 8312 的坐标 26、27、28，其中 26 是现行终选。1,250 档三组分别有 27、24、28 个可解坐标。占用格靠左丢失 8337 的整个可解类，靠右在 8337 补回坐标 26，保住该档全部原坐标胜局。 [逐坐标与置换胜路](../reports/opening_free_cell_layouts_8301_8400/comparison.json)

两次报告逐字节一致。独立固定预算核验复现 952 个原坐标和预算档组合，核对 1,904 个整理后坐标和预算档组合，逐步复放 92 条映回原坐标的胜路。 [独立核验](../reports/opening_free_cell_layouts_8301_8400/verification.json)

~~~powershell
$primary = 'reports/opening_free_cell_layouts_8301_8400'
$copy = 'reports/opening_free_cell_layouts_8301_8400_reproduction'
$first = 'reports/two_finalist_gate_successors_8301_8350/verification.json'
$second = 'reports/routed_original_leader_successors_8351_8400/verification.json'
python -B -m benchmarks.compare_opening_free_cell_layouts --verification $first --second-scan $second --output-dir $copy
python -B -m benchmarks.compare_opening_free_cell_layouts --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 空闲格动作的同优先级排序

沿用 8301–8400 的 14 个模型分支、476 个合法首步和两档预算。首步后的原样、占用格靠左、占用格靠右三种布局分别运行。实验在空闲格移往归堆或牌列的动作优先级相同时，按源牌的键排序，再按目标列坐标决胜。其他搜索优先级、预算和对称去重沿用现行求解器。对比三种布局在胜负和搜索计数上的差异，同时核对原坐标、入围和实际终选的胜局增减。8401–8450 继续预留。

1,080 和 1,250 两档原先分别有 8 和 4 个坐标的胜负随布局变化。按牌排序后，两档的三种布局均逐坐标得到相同胜负和搜索计数。1,080 档仍有 20 个可解原坐标，增加 8312 的坐标 29 和 8366 的 18、19、20，丢失 8365 的 23–26。8312 的现行终选坐标 26 仍可解。1,250 档从 27 个可解坐标降到 24 个，丢失 8337 的 27–29，包括原终选坐标 28。 [逐坐标对照](../reports/free_cell_move_ties_8301_8400/comparison.json)

两次报告逐字节一致。独立固定预算核验逐一对齐 2,856 个排序、布局与预算组合，复放 132 条映回原坐标的胜路。集中维护重跑双路线回查、空闲格排列与同优先级排序的三个核验入口，核对 17 个不同的文件引用，清理 3 份复跑报告和 8 份轨迹副本。 [独立核验](../reports/free_cell_move_ties_8301_8400/verification.json)

~~~powershell
$primary = 'reports/free_cell_move_ties_8301_8400'
$copy = 'reports/free_cell_move_ties_8301_8400_reproduction'
$source = 'reports/opening_free_cell_layouts_8301_8400/verification.json'
python -B -m benchmarks.compare_free_cell_move_ties --verification $source --output-dir $copy
python -B -m benchmarks.compare_free_cell_move_ties --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 空闲格同优先级动作的四种牌顺序

沿用 8301–8400 的 14 个模型分支、476 个合法首步、三种空闲格布局和 1,080、1,250 两档。对空闲格起手的同优先级动作比较花色优先、点数优先各自的升序和降序。花色升序沿用牌键的 `CLUBS`、`DIAMONDS`、`HEARTS`、`SPADES` 顺序，降序反转整组牌键。两档都要求布局间胜负与计数一致，并保留全部原坐标胜局。满足这两项且补回可解坐标，或两档合计减少展开，才进入完整求解流程复测。8401–8450 继续预留。

| 排序 | 1,080 档可解坐标 | 1,250 档可解坐标 | 两档展开变化 |
| --- | ---: | ---: | ---: |
| 现行坐标顺序 | 20 | 27 | 0 |
| 花色升序 | 20 | 24 | +1,238 |
| 花色降序 | 16 | 28 | −2,773 |
| 点数升序 | 12 | 28 | −13,632 |
| 点数降序 | 20 | 24 | +11,727 |

四种牌顺序的胜负和搜索计数在三种布局之间均逐坐标一致。花色降序在 1,250 档保住全部原坐标胜局并补回 8337 的坐标 26，但在 1,080 档丢失 8312 的 10–13 和 8366 的 21。点数升序在 1,250 档补回 8346 的 20–23，但丢失 8337 的 27–29，包括原终选 28。四种牌顺序均未通过保留全部原坐标胜局的条件。 [逐坐标和排序汇总](../reports/free_cell_card_orders_8301_8400/comparison.json)

两次报告逐字节一致。独立固定预算核验逐一对齐 11,424 个排序、坐标、布局和预算组合，复放 516 条映回原坐标的胜路。报告保留逐坐标计数及每种排序完整结果的摘要，复跑会重建并核对所有映回走法。 [独立核验](../reports/free_cell_card_orders_8301_8400/verification.json)

~~~powershell
$primary = 'reports/free_cell_card_orders_8301_8400'
$copy = 'reports/free_cell_card_orders_8301_8400_reproduction'
$source = 'reports/free_cell_move_ties_8301_8400/verification.json'
python -B -m benchmarks.compare_free_cell_card_orders --verification $source --output-dir $copy
python -B -m benchmarks.compare_free_cell_card_orders --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 八候选的 20 与 50 节点暂停复核

取 8301–8400 的 14 个实际模型分支，沿用当时的八候选、原坐标和冻结价值模型。每条首步队列分别记录累计 20、50 节点时实际待展开的牌面、来源、搜索计数和分数。继续同一队列到 1,080 节点，与此前逐坐标核验的结果逐项对齐，以真实胜负计算两档的前一、前二覆盖；同分沿用原候选顺序。若八条队列均探测至 50 节点，1,250 节点分支分配下只能给最终队列累计 900 节点。本节的 1,080 标签用于比较评分排序。8401–8450 继续预留。

112 条候选队列在两档均取得暂停牌面，在 1,080 节点内有 5 条可解，分布于 8312、8327、8365。两档前一都只覆盖 8312。20 节点档前二也只覆盖 8312，50 节点档额外覆盖 8327。8327 的坐标 5 从第三升到第二，8365 的坐标 23 从第八升到第六。8366 在该预算内可解的坐标 21 未入围，因此不计入八候选的覆盖分母。 [排序与胜负汇总](../reports/eight_opening_pause_review_8301_8400/comparison.json) · [暂停标签数据](../reports/eight_opening_pause_review_8301_8400/shortlist_pauses.jsonl)

两次报告和 JSONL 标签数据逐字节一致。独立核验从每个首步后继重新以固定上限搜索，复现 14 个实际模型分支、224 个暂停牌面和 112 个终局标签。 [独立核验](../reports/eight_opening_pause_review_8301_8400/verification.json)

~~~powershell
$primary = 'reports/eight_opening_pause_review_8301_8400'
$copy = 'reports/eight_opening_pause_review_8301_8400_reproduction'
$first = 'reports/two_finalist_gate_successors_8301_8350/verification.json'
$second = 'reports/routed_original_leader_successors_8351_8400/verification.json'
python -B -m benchmarks.build_eight_opening_pause_review --verification $first --second-scan $second --output-dir $copy
python -B -m benchmarks.build_eight_opening_pause_review --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 历史学习读出在八候选上的复核

固定历史归档 `opening_pause_value_folds_4651_5050` 导出的 20、50 节点同局成对读出。校对编码器摘要和历史训练、复核发牌，确保与当前 8301–8400 及预留发牌隔离。在 112 条候选的实际暂停牌面上逐局比较冻结评分与学习评分的前一、前二，以及同局可解和未解队列的两两排序。另用归档的 1,080 节点胜负回算首档晋级和终选各用冻结或学习评分的四种组合。首档只晋级两条，终选只在这两条之间比较。8401–8450 继续预留。

20 节点档，8327 的可解坐标 5 由第三升到第一，8365 的坐标 23 由第八升到第二，8312 的原胜步 26 由第一降到第三。同局 29 个胜负对中，可解队列排名在前的数量由 16 增至 21。50 节点档，学习读出让 8327 从第二升到第一，保住 8312 的第一名，两种评分的前二均覆盖这两局。这个档位的同局胜负对正确排序从 19/29 降到 12/29，8365 的可解坐标由第六降至第八。

| 首档与终选 | 回算胜局 | 模型分支累计展开 |
| --- | --- | ---: |
| 冻结、冻结 | 8312 | 9,767 |
| 冻结、学习 | 8312 | 9,947 |
| 学习、冻结 | 8327、8365 | 9,816 |
| 学习、学习 | 8327 | 10,916 |

学习首档配冻结终选补回两局并丢失 8312，较现行多展开 49 个节点。两个学习档全部启用时，8365 的可解坐标虽然晋级，最终仍选了坐标 19。 [逐局名次与回算](../reports/eight_opening_pause_heads_8301_8400/comparison.json)

两次报告逐字节一致。独立核验从历史系数复算 448 个冻结与学习评分，并逐局核对 56 个归档配置的选择与胜负。集中维护另重跑四种牌顺序与八候选暂停的核验，共核对 15 个不同文件引用，清理 3 份复跑报告及 1 份逐字节一致的标签副本。 [独立核验](../reports/eight_opening_pause_heads_8301_8400/verification.json)

~~~powershell
$primary = 'reports/eight_opening_pause_heads_8301_8400'
$copy = 'reports/eight_opening_pause_heads_8301_8400_reproduction'
$source = 'reports/eight_opening_pause_review_8301_8400/verification.json'
$fit = 'reports/opening_pause_value_folds_4651_5050/verification.json'
python -B -m benchmarks.compare_eight_opening_pause_heads --verification $source --historical-fit $fit --output-dir $copy
python -B -m benchmarks.compare_eight_opening_pause_heads --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 保留冻结首名的历史学习读出组合

对照已观察的 8101–8400。三组沿用 5,000 节点总上限、首轮 3,750 节点、2,500 次展开分流窗口、八候选和两个晋级位。候选保留 20 节点冻结评分的首名，另一个位置交给历史 20 节点读出在其余待搜队列中择优。两组候选分别用冻结评分与历史 50 节点读出终选，完整探测后的终选累计上限仍为 1,080。沿用固定历史权重，在模型分支实跑候选并独立重跑已选队列。8401–8450 继续预留。

| 配置 | 胜局 | 相对现行增减 | 累计展开 |
| --- | ---: | --- | ---: |
| 现行两晋级 | 205 | — | 497,948 |
| 保留冻结首名、冻结终选 | 204 | 丢失 8199 | 498,736 |
| 保留冻结首名、学习终选 | 205 | 补回 8327，丢失 8106 | 499,281 |

45 个模型分支中，35 局改变晋级名单，两种候选有 19 局终选不同。8312 的坐标 26 保持晋级，两组都从坐标 26 解出。8327 的坐标 5 取代坐标 32 晋级，只有学习终选选中它。8365 的可解坐标 23 已入围，学习首档优先晋级坐标 19，两个终选都选坐标 31。8199 的冻结终选从可解坐标 22 改到 26；8106 的学习终选从可解坐标 19 改到 12。两组均未保住全部原胜局。 [逐局与配对胜负](../reports/routed_preserved_leader_heads_8101_8400/comparison.json)

两次报告及 8327 的新增胜路逐字节一致。独立核验重跑 300 个现行配置和 90 个模型分支候选配置，逐局核对首档评分、实际晋级名单和所选队列，精确重放新增胜路。 [独立核验](../reports/routed_preserved_leader_heads_8101_8400/verification.json)

~~~powershell
$primary = 'reports/routed_preserved_leader_heads_8101_8400'
$copy = 'reports/routed_preserved_leader_heads_8101_8400_reproduction'
$source = 'reports/eight_opening_pause_heads_8301_8400/verification.json'
python -B -m benchmarks.compare_routed_preserved_leader_heads --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_preserved_leader_heads --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两档学习一致时终选

继续使用 8101–8400 已观察发牌。晋级保留冻结首档首名，由历史 20 节点读出选择另一个位置。两条队列都完成第二档探测后，在仍暂停的晋级队列中分别取历史 20、50 节点评分首名。两者一致就续搜共同首选，有分歧就续搜仍暂停的首档冻结首名。沿用 5,000 节点总上限、3,750 首轮、2,500 分流窗口和完整探测后的 1,080 节点终选上限。逐局实跑并核对原对照中从未被选中的终选队列。8401–8450 继续预留。

300 局现行解出 205 局，新规则保住全部胜局并补回 8327，总计 206 局。累计展开由 497,948 增至 499,116。45 个模型分支中，21 局两档分歧并回退到首档冻结首名。与上一轮直接学习终选相比，仅 8106、8150 改选。8106 回退到坐标 19 后解出，8150 新测试坐标 19 仍未解。8199 和 8312 分别回退到 22、26 并解出；8327 两档同选坐标 5，沿用已归档的 97 步胜路。该规则从已观察发牌提出，达到首次独立对照的条件。 [逐局与配对胜负](../reports/routed_head_agreement_8101_8400/comparison.json)

两次对照报告逐字节一致。独立核验对齐 300 个现行结果，实跑 45 个候选模型分支，固定预算重搜各条终选队列，并校验所用胜路与归档逐步一致。 [独立核验](../reports/routed_head_agreement_8101_8400/verification.json)

~~~powershell
$primary = 'reports/routed_head_agreement_8101_8400'
$copy = 'reports/routed_head_agreement_8101_8400_reproduction'
$source = 'reports/routed_preserved_leader_heads_8101_8400/verification.json'
python -B -m benchmarks.compare_routed_head_agreement --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_head_agreement --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 两档一致终选的独立 50 局

首次启用 8401–8450。逐局调用现行终端 `--fusion-two-stage` 作为基线。候选固定历史读出、保留冻结首名的晋级和两档一致终选。沿用相同的 5,000 节点总上限、3,750 节点首轮和 2,500 次展开分流窗口。完整探测后所选队列的累计上限为 1,080 节点。记录首档入选、两档学习首名、分歧回退、所选队列与实跑胜负。达到保住所有基线胜局且新增至少一局，才进入后续采用评估。8451–8500 继续预留。

两组解出相同的 37 局。33 局止于首轮、12 局继续原队列、5 局进入模型分支，5 个模型分支均未解。4 局改变晋级名单，4 局两档分歧并回退。相对基线改选终选的两局是 8410 和 8430。8410 从坐标 1 改为首档冻结首名 21，8430 从坐标 31 改为两档学习共同首名 11。候选累计展开 72,824，较基线多 229 个节点，未达到新增胜局的验收条件。 [逐局对照](../reports/routed_head_agreement_holdout_8401_8450/comparison.json)

两次独立对照的报告与 37 份胜局轨迹逐字节一致。核验重新运行 100 个配置，重跑 10 条所选模型队列，精确重放 37 条胜路。集中维护重跑最近三个归档的核验，核对 252 个不同的文件引用，清理 3 份复跑报告和 38 份轨迹副本。 [独立核验](../reports/routed_head_agreement_holdout_8401_8450/verification.json)

~~~powershell
$primary = 'reports/routed_head_agreement_holdout_8401_8450'
$copy = 'reports/routed_head_agreement_holdout_8401_8450_reproduction'
$source = 'reports/routed_head_agreement_8101_8400/verification.json'
python -B -m benchmarks.compare_routed_head_agreement_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_head_agreement_holdout --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 8401–8450 模型分支的双路线回查

回查独立对照中实际转入模型分支的 5 局。首先重现 3,750 节点的首轮暂停，将原队列续到总上限 5,000。另逐一枚举合法首步与对称类，分别搜索各条队列至累计 1,080 和 1,250 节点，再把结果与两组实际入围、晋级、终选逐局对齐。重点复查 8410 和 8430 在改选前后的四条队列。1,250 是单条首步的诊断上限，现行完整探测后的终选累计上限为 1,080。8451–8500 继续预留。

5 条原队列续到 5,000 均未解。179 个合法坐标中，1,080 档有 14 个可解坐标，1,250 档有 23 个，均集中在 8430、8449。8410 的坐标 1、21 与 8430 的坐标 31、11 在两档均未解。8430 的可解坐标 19、20 和入围坐标 21 同属一类，代表坐标 21 在两档均未解。8449 在 1,080 档的两个入围胜步为坐标 5、19。现行都漏在晋级，候选让坐标 5 晋级，分歧时回退到未解坐标 29。坐标 5 的独立搜索在生成 892 个节点时解出。较高档没有新增可解发牌，也没有补回两组已选的任何队列。 [逐局双路线与坐标](../reports/routed_head_agreement_successors_8401_8450/successors.json)

两次回查的报告和 23 份胜路逐字节一致。独立核验重跑 358 个固定上限搜索、10 个模型分支配置和 5 条原队列，精确重放 23 条胜路。 [独立核验](../reports/routed_head_agreement_successors_8401_8450/verification.json)

~~~powershell
$primary = 'reports/routed_head_agreement_successors_8401_8450'
$copy = 'reports/routed_head_agreement_successors_8401_8450_reproduction'
$source = 'reports/routed_head_agreement_holdout_8401_8450/verification.json'
python -B -m benchmarks.analyze_head_agreement_holdout_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_head_agreement_holdout_successors --compare-to "$primary/successors.json" --output-dir $copy
~~~

### 更新两档成对读出与后续发牌复核

合用旧归档的 38 局训练和 71 局历史复核标签，以及 8301–8400 新采的 14 局八候选标签。更新读出时，这 109 局历史数据全部归入拟合。沿用冻结编码器、40 轮 Adam、同局胜负对损失，分别拟合 20、50 节点的线性读出。按发牌隔离拟合与复核，先写出并校验两个读出，再读取 8401–8450 的双路线核验，补齐这批实际八候选的两档暂停牌面。用同一 1,080 节点胜负对照冻结、历史和更新读出，逐局检查排名与按两晋级规则回算的终选。8451–8500 继续预留。

拟合共 123 局、984 条候选，其中 47 条可解。后续复核为 5 个模型分支的 40 条候选及 80 个暂停牌面；两条可解候选都在 8449。20 节点档，冻结、历史、更新评分对同局 12 个胜负对分别排对 8、11、11 个。8449 的可解坐标 5 在冻结评分中排第四，两版学习评分均排第一。50 节点档正确排序依次为 3、5、8 对，更新版把 8449 的坐标 19、5 从历史版的第四、第六提到第三、第四；冻结首名坐标 29 在三版 50 节点评分中都排第一。

按两档统一用同一版评分回算，冻结两档没有解出这 5 局。两版学习读出都把 8449 的坐标 5、33 晋级，终选都选中坐标 5 并解出。五局模型分支累计展开为冻结 3,254、历史 3,012、更新 2,998。两版学习读出的回算胜局集合相同。 [逐局排名和回算](../reports/refreshed_opening_pause_heads_8401_8450/comparison.json) · [复核暂停标签](../reports/refreshed_opening_pause_heads_8401_8450/review_shortlist_pauses.jsonl)

两次运行的读出权重、报告和复核标签逐字节一致。独立核验先重拟合两档并核对冻结权重，再复跑 5 个模型分支，验证 80 个暂停牌面、40 个终局标签和发牌隔离。 [独立核验](../reports/refreshed_opening_pause_heads_8401_8450/verification.json)

~~~powershell
$primary = 'reports/refreshed_opening_pause_heads_8401_8450'
$copy = 'reports/refreshed_opening_pause_heads_8401_8450_reproduction'
$source = 'reports/eight_opening_pause_review_8301_8400/verification.json'
$fit = 'reports/opening_pause_value_folds_4651_5050/verification.json'
$later = 'reports/routed_head_agreement_successors_8401_8450/verification.json'
python -B -m benchmarks.train_refreshed_opening_pause_heads --verification $source --historical-fit $fit --later-review $later --output-dir $copy
python -B -m benchmarks.train_refreshed_opening_pause_heads --compare-to "$primary/comparison.json" --output-dir $copy
~~~

### 更新两档读出的 350 局实跑

对照已观察的 8101–8450。三组共用冻结编码器、5,000 节点总上限、3,750 节点首轮、2,500 次展开分流窗口及原八候选。20 节点评分决定两个晋级位，50 节点评分决定续搜哪条队列。两档分别全用冻结、历史或更新评分，同分按原入围顺序。两条晋级队列均完成探测时，终选队列累计上限为 1,080。224 局止于首轮，76 局续搜原队列，50 局进入模型分支。两个候选均实跑模型分支，非模型路线逐局独立复查。按至少新增一局且保留全部现行胜局筛选后续候选，8451–8500 继续预留。

| 范围 | 局数 | 冻结 | 历史 | 更新 |
| --- | ---: | ---: | ---: | ---: |
| 已观察全批 | 350 | 242 | 241 | 245 |
| 参与更新版拟合的发牌 | 14 | 1 | 1 | 3 |
| 其余已观察发牌 | 336 | 241 | 240 | 242 |
| 8401–8450 已观察复核批 | 50 | 37 | 38 | 38 |

历史版新增 8327、8449，丢失 8106、8199、8312，全批多展开 1,985 个节点。更新版保住 8106、8312，新增 8250、8327、8365、8449，只丢失 8199，少展开 649 个节点，其中 8327、8365 参与过更新版拟合。其余 336 局用更新版新增 8250、8449，丢失 8199，少展开 379 个节点。8199 的冻结胜步 22 未被两组学习读出晋级，两组均晋级 26、14。两版学习都实跑复现 8449 的晋级坐标 5、33 和终选坐标 5。全批两版均未达到后续采用评估条件。 [逐局对照与拟合集合](../reports/routed_refreshed_opening_heads_8101_8450/comparison.json)

两次报告与 4 份新增胜路逐字节一致。独立核验重跑 350 个基线和 100 个学习模型配置，精确重放全部新增胜路，并核对 5 个模型分支的实跑与回算、14 局拟合交集。集中维护重跑双路线回查、读出更新和本次实跑的核验入口，核对 285 个不同的文件引用，清理 3 份复跑报告、2 份权重和数据副本及 27 份重复轨迹。 661 项单元测试通过。 [独立核验](../reports/routed_refreshed_opening_heads_8101_8450/verification.json)

~~~powershell
$primary = 'reports/routed_refreshed_opening_heads_8101_8450'
$copy = 'reports/routed_refreshed_opening_heads_8101_8450_reproduction'
$source = 'reports/refreshed_opening_pause_heads_8401_8450/verification.json'
python -B -m benchmarks.compare_routed_refreshed_opening_heads --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_refreshed_opening_heads --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 更新版晋级与终选交叉对照

固定 350 局实跑时的更新版权重及 5,000 节点总上限。从该归档提取 50 个实际模型分支，按原八候选重跑四种组合。20 节点晋级比较更新评分前二，以及保留冻结首名并按更新评分选另一位。终选比较更新版 50 节点评分，以及两档更新评分对仍暂停的晋级队列一致时采用共同首选。分歧时如首档冻结首名仍暂停且已晋级，则续搜该队列，否则按更新版 50 节点评分续搜。完整探测后的终选累计上限仍为 1,080。全批以归档中 300 个未走模型分支的结果合计，共有 14 个模型分支参与更新版拟合。只有保住全部冻结版胜局并新增至少一个未拟合发牌，才继续独立验证。

| 20 节点晋级 | 终选 | 全批解出 | 新增 | 丢失 | 展开差值 |
| --- | --- | ---: | --- | --- | ---: |
| 冻结评分前二 | 冻结 50 节点 | 242 | — | — | 0 |
| 更新评分前二 | 更新 50 节点 | 245 | 8250、8327、8365、8449 | 8199 | −649 |
| 更新评分前二 | 一致或回退 | 245 | 8250、8327、8365、8449 | 8199 | −949 |
| 保留冻结首名，加更新评分最高的另一位 | 更新 50 节点 | 242 | 8327 | 8199 | +935 |
| 保留冻结首名，加更新评分最高的另一位 | 一致或回退 | 242 | 8327 | 8199 | +635 |

保留冻结首名使 8199 的可解坐标 22 进入第二档，20、50 节点更新评分均把未解坐标 26 排在前面。8250 和 8449 的可解坐标 1、5 也晋级，两局的更新首档都选中胜步，更新终选却改选未解的冻结首名 6、29。两档一致规则在 8199 因评分一致而继续选 26，在 8250、8449 因评分分歧而回退到同一未解首名。参与拟合的 8327 在四组都解出，8365 只在更新评分前二的两组解出。其余 336 局中，两个更新前二组合均新增 8250、8449，两个保留首名组合均无新增。四个组合均丢失 8199，8451–8500 继续预留。 [逐局晋级、终选与发牌分组](../reports/routed_updated_head_rules_8101_8450/comparison.json)

两次报告逐字节一致。独立核验重跑 50 个冻结基线和 200 个学习配置，50 个更新评分前二的原配置逐局匹配，全部胜路与先前归档的轨迹一致。661 项单元测试通过。 [独立核验](../reports/routed_updated_head_rules_8101_8450/verification.json)

~~~powershell
$primary = 'reports/routed_updated_head_rules_8101_8450'
$copy = 'reports/routed_updated_head_rules_8101_8450_reproduction'
$source = 'reports/routed_refreshed_opening_heads_8101_8450/verification.json'
python -B -m benchmarks.compare_routed_updated_head_rules --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_updated_head_rules --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 两晋级队列的 60 和 65 节点暂停

沿用 8101–8450 的 50 个实际模型分支、八候选和 20 节点首档。两条晋级队列固定为首档冻结首名与更新评分最高的另一条。逐条重现 50 节点暂停，再对同一队列续搜至 60、65，记录两个评分及实际搜索计数。四种实跑终选交叉使用 60 或 65 节点的暂停牌面与冻结或更新评分。更新评分沿用已归档的 50 节点系数。总上限为 5,000 节点，完整探测后，60 与 65 档的终选队列累计上限分别为 1,070 与 1,065。对每档分别独立重搜两晋级坐标与此前已知的胜步，逐一核对胜负、节点计数及原胜路。按是否参与更新版权重拟合列出结果，8451–8500 继续预留。

| 终选评分 | 350 局解出 | 新增 | 丢失 | 相对基线展开差值 |
| --- | ---: | --- | --- | ---: |
| 现行冻结 50 节点 | 242 | — | — | 0 |
| 冻结 60 节点 | 243 | 8449 | — | +192 |
| 更新 60 节点 | 242 | 8327、8449 | 8199、8312 | +1,224 |
| 冻结 65 节点 | 240 | — | 8108、8199 | +895 |
| 更新 65 节点 | 239 | 8327 | 8106、8108、8199、8312 | +296 |

两个较短终选上限都精确重现 8 个已知可解坐标的原胜路。两条晋级队列覆盖其中 7 局，参与拟合的 8365 未晋级。冻结 60 节点在 8199 选回坐标 22，在 8449 改选坐标 5。8250 的可解坐标 1 在两档均能复现，四组都选择未解坐标 6。冻结 60 节点是唯一保住全部基线胜局且新增未拟合发牌的方案。它在未参与拟合的 336 局中解出 242 局，较基线多一局并少展开 162 个节点。固定该方案进入 8451–8500 的独立测试。 [逐局暂停、终选与定额胜负](../reports/routed_later_finalist_pauses_8101_8450/comparison.json)

两次报告逐字节一致。独立核验重跑 200 个终选配置、202 个定额坐标搜索，并用从头定额探测核对 300 个暂停观测。661 项单元测试通过。 [独立核验](../reports/routed_later_finalist_pauses_8101_8450/verification.json)

~~~powershell
$primary = 'reports/routed_later_finalist_pauses_8101_8450'
$copy = 'reports/routed_later_finalist_pauses_8101_8450_reproduction'
$source = 'reports/routed_updated_head_rules_8101_8450/verification.json'
python -B -m benchmarks.compare_routed_later_finalist_pauses --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_later_finalist_pauses --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 60 节点终选的独立 50 局

首次启用预留的 8451–8500。逐局用现行终端 `--fusion-two-stage` 作基线，并对齐进程内的首轮、路线、胜负与胜路。候选固定 20 节点保留冻结首名、由更新读出补另一晋级位、60 节点冻结终选。两组共用冻结模型及 5,000 节点总上限，首轮为 3,750 节点，分流窗口为 2,500 次展开。两条晋级队列都完成探测后，基线与候选终选队列的累计上限分别为 1,080 和 1,070。搜索前核对既有观察范围、冻结模型数据分组及 123 个更新读出拟合发牌。只有保住全部基线胜局并至少新增一局才进入采用评估，8501–8550 继续预留。

| 独立 50 局方案 | 解出局数 | 展开节点 | 独有胜局 |
| --- | ---: | ---: | --- |
| 现行终端 | 37 | 74,972 | — |
| 更新评分参与晋级，冻结 60 节点终选 | 38 | 74,812 | 8494 |

33 局止于首轮，14 局继续原队列，3 局进入模型分支。3 个模型分支都改变了晋级。8456 从坐标 18 改选 10，两组均未解。8467 两组都选坐标 14，均未解。8494 的现行晋级坐标为 13、4，终选 4 未解。候选晋级 13、30，最终续搜坐标 30 并解出。候选保住全部基线胜局且少展开 160 个节点，达到采用评估门槛。 [逐局对照与分组](../reports/routed_later_finalist_holdout_8451_8500/comparison.json) · [8494 胜路](../reports/routed_later_finalist_holdout_8451_8500/traces/seed_008494/frozen_60.json)

两次报告及 38 份胜路逐字节一致。独立核验重跑 100 个配置和 6 条所选模型队列，精确重放全部胜路，并验证新发牌与 4,700 局历史观察范围及 123 局更新拟合集合隔离。集中维护重跑本节及前两个节点的核验入口，校验 57 个不同的文件引用，清理 3 份一致的复跑报告和 38 份轨迹副本。661 项单元测试通过。 [独立核验](../reports/routed_later_finalist_holdout_8451_8500/verification.json)

~~~powershell
$primary = 'reports/routed_later_finalist_holdout_8451_8500'
$copy = 'reports/routed_later_finalist_holdout_8451_8500_reproduction'
$source = 'reports/routed_later_finalist_pauses_8101_8450/verification.json'
python -B -m benchmarks.compare_routed_later_finalist_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_later_finalist_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 60 节点终选的第二批独立对照

首次启用 8501–8550。沿用第一批的现行终端基线，以及 20 节点保留冻结首名、由更新读出选另一晋级位、60 节点冻结终选的候选规则。保持原冻结模型、更新读出、两组预算与分流窗口。搜索前核对首批已核验报告及胜路的摘要、本批与既有观察和拟合发牌的隔离，以及 8551–8600 的预留范围。两批结果从逐局记录合计，按全部 100 局保住基线胜局且至少新增一局判断是否进入终端试用评估。

| 发牌范围 | 现行解出 | 候选解出 | 候选独有胜局 | 现行独有胜局 | 候选展开差值 |
| --- | ---: | ---: | --- | --- | ---: |
| 8451–8500 | 37 | 38 | 8494 | — | −160 |
| 8501–8550 | 39 | 39 | — | — | +18 |
| 两批合计 | 76 | 77 | 8494 | — | −142 |

第二批有 37 局止于首轮、10 局继续原队列、3 局进入模型分支。3 个模型分支均改变了晋级。8512 的终选从坐标 3 变成 1，两个方案均未解。8519 和 8528 分别续搜相同的坐标 10 和 30，均未解。合计 6 个模型分支中，6 局改变晋级，3 局改变终选，只有 8494 胜负发生变化。现行及候选在 100 局中分别展开 143,231 和 143,089 个节点，模型分支分别展开 23,543 和 23,401 个节点。 [逐局报告与 100 局汇总](../reports/routed_later_finalist_replication_8501_8550/comparison.json)

两次复测的报告和 39 份胜路逐字节一致。独立核验重跑第二批 100 个配置和 6 条所选模型队列，精确重放第二批全部胜路，并根据首批所核验的归档重新汇总 100 局。测试发牌与 123 局更新读出拟合集合隔离，661 项单元测试通过。 [独立核验](../reports/routed_later_finalist_replication_8501_8550/verification.json)

~~~powershell
$primary = 'reports/routed_later_finalist_replication_8501_8550'
$copy = 'reports/routed_later_finalist_replication_8501_8550_reproduction'
$source = 'reports/routed_later_finalist_holdout_8451_8500/verification.json'
python -B -m benchmarks.compare_routed_later_finalist_replication --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_later_finalist_replication --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 60 节点终选的终端试用

`autoplay.py --fusion-two-stage` 可通过 `--opening-finalist-60` 加载两批独立对照的核验记录。终端核对已验收的合计报告、冻结模型清单和更新读出摘要，然后沿用 20 节点保留冻结首名并从其余队列中选更新读出首名的规则。第二档冻结评分使用累计 60 节点的待展开牌面。终端输出录入的读出摘要、晋级坐标、所选坐标及累计上限。8494 的复现命令见 README。 [端到端试用命令](../README.md#60-节点终选试用)

两次终端核验的报告逐字节一致。每次分别用现行和试用命令实跑 8451–8550，共核对 200 个终端配置。两组仍分别解出 76 和 77 局，候选少展开 142 个节点。精确重放两个命令的 153 次胜局输出，并确认 47 次未解均保留已有输出。6 个候选模型分支的晋级、终选坐标与累计预算均逐局一致。8494 晋级 13、30，终选 30，在 1,070 节点的累计上限内复现 90 步胜路。5 种补搜组合通过，12 种无效输入被拒绝，2 个同路径与 12 个硬链接输出均保留原文件。661 项单元测试通过。 [终端试用核验](../reports/opening_finalist_60_cli/verification.json)

~~~powershell
python -B -m benchmarks.verify_opening_finalist_60_cli --verification reports/routed_later_finalist_replication_8501_8550/verification.json --output-dir reports/opening_finalist_60_cli_reproduction
~~~

### 60 节点终选试用的独立 50 局

首次启用 8551–8600。逐局调用现行 `--fusion-two-stage` 与显式试用参数 `--opening-finalist-60`，两组使用同一个 2,500 次展开分流窗口和 5,000 节点总预算。试用命令继续读取前两批 100 局的核验记录。逐局用进程内搜索对齐终端路线、晋级、终选、节点计数和胜路。两次独立运行按报告和胜路原始字节对照，三批共 150 局由逐局记录汇总。8601–8650 继续预留。

| 发牌范围 | 现行解出 | 试用解出 | 试用独有胜局 | 现行独有胜局 | 试用展开差值 |
| --- | ---: | ---: | --- | --- | ---: |
| 8451–8550 | 76 | 77 | 8494 | — | −142 |
| 8551–8600 | 36 | 37 | 8589 | — | −80 |
| 三批合计 | 112 | 114 | 8494、8589 | — | −222 |

新批次有 30 局止于首轮、12 局续搜原队列、8 局进入模型分支。8 局均改变了晋级，6 局改变了终选。8589 的现行晋级坐标为 22、5，终选 5 未解。试用晋级坐标为 22、18，终选 18，在 1,070 节点累计上限内解出。8592 的两组均选中坐标 24 并解出，分别核对现行 1,080 节点和试用 1,070 节点的胜路。三批共 14 局进入模型分支，全部改变晋级，9 局改变终选。 [逐局与合计报告](../reports/opening_finalist_60_cli_holdout_8551_8600/comparison.json) · [8589 胜路](../reports/opening_finalist_60_cli_holdout_8551_8600/traces/seed_008589/frozen_60.json)

两次各核对 100 个真实终端配置，报告与 38 份胜路逐字节一致。独立核验重跑 16 条所选模型队列，精确重放全部胜路，重新汇总 150 局并核对 123 局拟合发牌隔离。661 项单元测试通过。集中维护重跑第二批对照、终端试用和本批对照，校验 129 个不同文件引用，清理逐字节一致的 4 份报告及 77 份轨迹副本。 [独立核验](../reports/opening_finalist_60_cli_holdout_8551_8600/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_60_cli_holdout_8551_8600'
$copy = 'reports/opening_finalist_60_cli_holdout_8551_8600_reproduction'
$source = 'reports/opening_finalist_60_cli/verification.json'
python -B -m benchmarks.compare_opening_finalist_60_cli_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_60_cli_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 60 节点终选的四种组合与首步回查

回查 8451–8600 中实际进入模型分支的 14 局。保持原八候选、20 节点首档、两个晋级位、分流窗口和 5,000 节点总上限。晋级分别采用冻结评分前二和保留冻结首名并由成对读出选另一位，终选分别采用 50 和 60 节点冻结评分，实跑四种组合。两条队列均探测完时，50 和 60 档终选的累计上限分别为 1,080 和 1,070。逐一从原发牌的每个合法首步开始，在两个累计上限下独立核对胜负，保留每个上限的精确胜路。根据可解坐标与对称类，逐局检查候选覆盖、晋级和终选。8601–8650 继续预留。

| 晋级 | 冻结终选档 | 模型分支胜局 | 首步分支展开节点 |
| --- | ---: | --- | ---: |
| 冻结前二 | 50 | 8592 | 9,550 |
| 冻结前二 | 60 | 8592 | 9,437 |
| 保留冻结首名，成对读出补另一位 | 50 | 8589 | 10,206 |
| 保留冻结首名，成对读出补另一位 | 60 | 8494、8589、8592 | 9,328 |

8494 的可解坐标 30 由成对读出送入晋级，50 档终选仍选未解的 13，60 档选中 30。8589 的可解坐标 18 也由成对读出晋级，在 50、60 两档均被选中。8592 的可解坐标 24 在四组都晋级，成对读出晋级配 50 档时终选改为未解的 16，其余三组均选中 24。

485 个合法坐标在两个累计上限下各有相同的 24 个可解坐标，分布在 8494、8589、8592、8596，覆盖 6 个对称类。四局八候选都包含实际可解的坐标，另外 10 局在两档预算内均无可解坐标。8596 在八候选中唯一可解的坐标为 25，排冻结首档第三、成对读出第二，四组均未晋级。 [逐组合与全首步回查](../reports/opening_finalist_60_cli_successors_8451_8600/successors.json)

两次回查的报告和 48 份带累计上限的胜路逐字节一致。独立核验重跑 56 个模型分支配置，其中 28 个对应已归档的现行和试用配置，并重跑 970 个定额首步搜索。661 项单元测试通过。 [独立核验](../reports/opening_finalist_60_cli_successors_8451_8600/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_60_cli_successors_8451_8600'
$copy = 'reports/opening_finalist_60_cli_successors_8451_8600_reproduction'
$source = 'reports/opening_finalist_60_cli_holdout_8551_8600/verification.json'
python -B -m benchmarks.analyze_opening_finalist_60_cli_holdout --verification $source --output-dir $copy
python -B -m benchmarks.analyze_opening_finalist_60_cli_holdout --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 相同终选上限的两晋级与三晋级

沿用 8451–8600 三批测试中已观察的 14 个模型分支和已核验的合法首步。总预算、分流规则、八候选及 20 节点首档保持一致。两晋级组用当前试用规则，各探测到 60 节点。三晋级组各探测到 40 节点，分别比较冻结评分前三，以及保留冻结首名并用成对读出选两个晋级位。两种安排在全部晋级队列探测完后，都给终选队列累计 1,070 节点。逐局核对晋级、终选和此前已经复现的定额胜负及胜路。8601–8650 继续预留。

| 晋级及终选安排 | 晋级覆盖可解首步的局数 | 解出的模型分支 | 首步分支展开节点 |
| --- | ---: | --- | ---: |
| 两晋级，60 节点冻结终选 | 3 | 8494、8589、8592 | 9,328 |
| 冻结前三，40 节点冻结终选 | 3 | 8589、8592 | 9,022 |
| 冻结首名加成对读出前两位，40 节点冻结终选 | 4 | 8589、8592 | 9,736 |

8596 的可解坐标 25 在两组均晋级，40 节点冻结评分均把未解坐标 30 排在首位。8494 的可解坐标 30 在冻结前三组没晋级，在成对读出三晋级组则于终选时输给未解坐标 13。两种三晋级安排均保住 8589 和 8592、丢失 8494，新增胜局为零。 [逐局对照](../reports/opening_finalist_equal_cap_8451_8600/comparison.json)

两次报告逐字节一致。独立核验重跑 14 局的 42 个配置，把 7 次胜局逐步与已核验的定额坐标胜路对齐，并确认预留发牌隔离。661 项单元测试通过。 [独立核验](../reports/opening_finalist_equal_cap_8451_8600/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_equal_cap_8451_8600'
$copy = 'reports/opening_finalist_equal_cap_8451_8600_reproduction'
$source = 'reports/opening_finalist_60_cli_successors_8451_8600/verification.json'
python -B -m benchmarks.compare_opening_finalist_equal_cap --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_equal_cap --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 三晋级的 40 节点终选评分对照

固定此前覆盖全部 4 个可解发牌的三晋级规则。首档 20 节点保留冻结首名，并由成对读出选另外两条队列。三条队列探测到累计 40 节点，终选累计上限为 1,070。对同一组暂停牌面比较冻结评分与已归档的 50 节点成对读出，两组均使用相同的冻结编码器、晋级和探测预算。用此前合法首步回查的胜负和胜路核对终选，并与当前两晋级试用的胜局集合配对。8601–8650 继续预留。

| 终选方案 | 14 局中的胜局 | 首步分支展开节点 |
| --- | --- | ---: |
| 现行试用，两晋级、60 节点冻结评分 | 8494、8589、8592 | 9,328 |
| 三晋级、40 节点冻结评分 | 8589、8592 | 9,736 |
| 三晋级、40 节点牌面采用既有 50 节点读出 | 8589 | 9,758 |

同一组 42 个暂停牌面用成对读出评分后，14 局中有 9 局改选。8494 从坐标 13 改为 17，两者均未解，晋级的胜步 30 仍未选中。8596 从未解的坐标 30 改为未解的 5，胜步 25 在两套评分中均排第二。8589 两组均选中坐标 18 并解出，8592 从胜步 24 改为未解坐标 16。成对读出较冻结 40 节点评分多展开 22 个节点且少解一局，较现行试用少解两局。 [逐局评分与胜负](../reports/opening_finalist_40_readout_8451_8600/comparison.json)

两次报告逐字节一致。独立核验从头定额重搜 42 个暂停，再重跑 28 个终选配置，并将三次胜局与已核验的定额胜路逐步对齐。集中维护复验最近三个交付，校验 55 个不同文件引用，清理 3 份逐字节一致的报告及 48 份轨迹副本。661 项单元测试通过。 [独立核验](../reports/opening_finalist_40_readout_8451_8600/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_40_readout_8451_8600'
$copy = 'reports/opening_finalist_40_readout_8451_8600_reproduction'
$source = 'reports/opening_finalist_equal_cap_8451_8600/verification.json'
python -B -m benchmarks.compare_opening_finalist_40_readout --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_40_readout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 40 节点终选的成对监督数据

从 8101–8450 已核验的冻结对照中提取实际走模型分支的 50 局，复现原八候选、20 节点暂停身份和冻结评分。对每个入围坐标重建累计 40 节点的待展开牌面，并以该首步搜索至累计 1,070 节点的胜负为标签。每行记录原候选位置、首步、对称类、暂停状态、冻结评分、搜索计数和定额胜负，保留解出的完整胜路。只有同一局里都暂停到 40 节点且定额胜负相反的两个坐标才构成监督对。冻结名次按分数从高到低排列，同分按原入围顺序。

拟合发牌范围为 8101–8400，观察复核范围为 8401–8450，两个范围的实际模型分支分别写入独立的 JSONL 文件。8451–8600 用于随后对照已观察的实际分支，8601–8650 继续预留。 [逐局冻结名次和胜负对](../reports/opening_finalist_40_labels_8101_8450/comparison.json) · [拟合数据](../reports/opening_finalist_40_labels_8101_8450/fit_finalist_pauses.jsonl) · [观察复核数据](../reports/opening_finalist_40_labels_8101_8450/review_finalist_pauses.jsonl)

| 发牌范围 | 模型分支 | 40 节点暂停 | 可解首步 | 有监督对的局数 | 同局胜负对 | 冻结分正确排序 |
|---|---:|---:|---:|---:|---:|---:|
| 8101–8400，拟合 | 45 | 360 | 14 | 11 | 90 | 44 |
| 8401–8450，观察复核 | 5 | 40 | 2 | 1 | 12 | 5 |

两组均无冻结评分同分的胜负对。观察复核的 12 对都来自 8449，该局的两个可解首步 19、5 在八候选冻结评分中分别排第 3、第 7。后续用该局诊断排序变化，按独立发牌验证实跑效果。

两次采集的报告、两份数据和 16 条胜路共 19 个文件逐字节一致。独立核验从原首步分别定额搜索至 20、40 和 1,070 节点，核对全部 400 个暂停和定额标签，逐一复放胜路并复算同局胜负对。661 项单元测试通过。 [独立核验](../reports/opening_finalist_40_labels_8101_8450/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_40_labels_8101_8450'
$copy = 'reports/opening_finalist_40_labels_8101_8450_reproduction'
$source = 'reports/routed_refreshed_opening_heads_8101_8450/verification.json'
$boundary = 'reports/opening_finalist_40_readout_8451_8600/verification.json'
python -B -m benchmarks.build_opening_finalist_40_labels --verification $source --boundary-verification $boundary --output-dir $copy
python -B -m benchmarks.build_opening_finalist_40_labels --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 40 节点专用读出的拟合与复核

沿用冻结的状态编码器，以原线性状态价值头为初始权重，在 CPU 上用固定随机种子和 40 轮 Adam 拟合。8101–8400 的 45 个模型分支中，11 局贡献 90 个同局胜负对。每局先取成对损失的均值，再让提供胜负对的发牌等权参与拟合。先保存并复读权重，再打开 8401–8450 的观察复核 JSONL。比较同一组 40 节点牌面的冻结评分与专用读出，按原候选顺序处理同分，标签统一使用累计 1,070 节点的实搜胜负。

| 发牌范围 | 冻结评分排对 | 专用读出排对 | 至少一个可解首步排名第一的局数，冻结与专用 |
|---|---:|---:|---:|
| 8101–8400，拟合内 | 44/90 | 77/90 | 1、7 |
| 8401–8450，观察复核 | 5/12 | 12/12 | 0、1 |

观察复核的 12 个胜负对都来自 8449。可解首步 5 从第 7 升到第 1，首步 19 从第 3 升到第 2。另有 8410 的第一名从坐标 1 改为 17，八个入围坐标均未解。排名覆盖原八候选，后续实跑会固定三晋级安排，仅在实际晋级的队列中评分和续搜。8451–8600 留作既有实跑对照，8601–8650 继续预留。 [逐局排名](../reports/opening_finalist_40_fit_8101_8450/comparison.json) · [固定权重](../reports/opening_finalist_40_fit_8101_8450/readout.json)

两次拟合的权重和报告逐字节一致。独立核验在打开复核集前复现权重，并用线性运算重算评分，覆盖两组共 400 个暂停牌面和两种评分。661 项单元测试通过。 [独立核验](../reports/opening_finalist_40_fit_8101_8450/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_40_fit_8101_8450'
$copy = 'reports/opening_finalist_40_fit_8101_8450_reproduction'
$source = 'reports/opening_finalist_40_labels_8101_8450/verification.json'
python -B -m benchmarks.train_opening_finalist_40_readout --verification $source --output-dir $copy
python -B -m benchmarks.train_opening_finalist_40_readout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 40 节点专用读出的三晋级实跑

固定 8101–8400 拟合的专用读出，实跑 8451–8600 中的 14 个已观察模型分支。沿用 5,000 节点总上限、3,750 节点首轮、2,500 次展开分流窗口和原八候选。20 节点首档保留冻结首名，另两位使用原成对读出。三条晋级队列各探测到累计 40 节点，以专用读出给仍暂停的队列评分，按同一套规则选出续搜队列，完整探测后的累计终选上限为 1,070。逐局对齐此前已核验的三晋级冻结评分、三晋级沿用的 50 节点读出和两晋级试用规则。逐一复查各组实际终选坐标和三晋级中可解的坐标。候选须保住两晋级试用的胜局并新增至少一局，才进入 8601–8650 的独立对照。

| 终选规则 | 14 个模型分支中的胜局 | 首步分支累计展开 |
|---|---|---:|
| 两晋级试用，60 节点冻结评分 | 8494、8589、8592 | 9,328 |
| 三晋级，40 节点冻结评分 | 8589、8592 | 9,736 |
| 三晋级，40 节点牌面采用沿用的 50 节点读出 | 8589 | 9,758 |
| 三晋级，40 节点专用读出 | 8589、8592、8596 | 7,934 |

8596 的可解坐标 25 从三晋级冻结评分的第 2 升为第 1，在累计 1,070 节点上限内展开 210 个节点并解出。8494 的可解坐标 30 升至第 2，首名坐标 13 达到搜索节点上限仍未解。坐标 30 定额重搜时展开 121 个节点并解出。专用读出相对三晋级冻结评分新增 8596，少展开 1,802 个节点。相对两晋级试用新增 8596、丢失 8494，未达到启用预留发牌的条件。 [逐局排名、胜负与计数](../reports/opening_finalist_40_trained_8451_8600/comparison.json) · [8596 胜路](../reports/opening_finalist_40_trained_8451_8600/traces/seed_008596/learned_40.json)

两次报告和三条胜路逐字节一致。独立核验定额重搜 42 个暂停和 33 个首步坐标，重新执行 14 个专用读出终选分支，并逐步核对胜局。661 项单元测试通过。 [独立核验](../reports/opening_finalist_40_trained_8451_8600/verification.json)

本轮集中维护复跑 40 节点训练标签、专用读出拟合和三晋级实跑的核验入口，校验 36 个不同文件引用。清理两份数据、三份报告、一份权重和 19 条胜路的逐字节一致副本，同步 README、实验记录和项目交接。

~~~powershell
$primary = 'reports/opening_finalist_40_trained_8451_8600'
$copy = 'reports/opening_finalist_40_trained_8451_8600_reproduction'
$source = 'reports/opening_finalist_40_readout_8451_8600/verification.json'
$fit = 'reports/opening_finalist_40_fit_8101_8450/verification.json'
python -B -m benchmarks.compare_trained_opening_finalist_40 --verification $source --fit-verification $fit --output-dir $copy
python -B -m benchmarks.compare_trained_opening_finalist_40 --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 三晋级的 60 节点探测与缩短上限

沿用 8451–8600 中的 14 个已观察模型分支、原八候选、20 节点晋级规则、3,750 节点首轮和 5,000 节点总上限。三条晋级队列各探测到累计 60 节点，完整探测后的终选队列上限由 1,070 缩至 1,030。先将各晋级首步独立定额搜索至 1,030，并核对此前四个已知胜步能否复现原胜路。随后同场实跑两种终选。第一种使用 60 节点暂停牌面的冻结评分。第二种在同一队列续搜过程中记录 40 节点牌面，等探测到 60 节点后，用固定的 40 节点专用读出给仍暂停的队列排名。两种评分均按原入围顺序处理同分。

| 晋级探测与终选评分 | 模型分支胜局 | 首步分支累计展开 |
|---|---|---:|
| 两晋级试用，60 节点冻结评分 | 8494、8589、8592 | 9,328 |
| 三晋级探测到 40 节点，40 节点专用读出 | 8589、8592、8596 | 7,934 |
| 三晋级探测到 60 节点，60 节点冻结评分 | 8589、8592、8596 | 8,474 |
| 三晋级探测到 60 节点，40 节点专用读出 | 8589、8592、8596 | 7,694 |

四个已知晋级胜步都在 1,030 节点上限内逐步复现了 1,070 档胜路。两种 60 节点探测方案在 8 局选择不同。8494 的可解坐标 30 在两套评分中都排第 2，60 节点冻结评分选了未解的 17，40 节点专用读出选了未解的 13。8596 的可解坐标 25 在两套评分中都排第 1。两组都未保住两晋级试用的全部胜局，8601–8650 继续预留。 [逐局对照](../reports/opening_finalist_three_60_8451_8600/comparison.json) · [8494 的 1,030 节点上限胜路](../reports/opening_finalist_three_60_8451_8600/traces/seed_008494/move_030_nodes_1030.json)

两次报告和四条短上限胜路逐字节一致。独立核验从头重搜 42 个首步坐标、重建 84 个暂停观测并重跑 28 个模型分支配置。新增回归检查覆盖中间取样的真实暂停状态和探测中提前解出的节点计数。663 项单元测试通过。 [独立核验](../reports/opening_finalist_three_60_8451_8600/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_three_60_8451_8600'
$copy = 'reports/opening_finalist_three_60_8451_8600_reproduction'
$source = 'reports/opening_finalist_40_trained_8451_8600/verification.json'
python -B -m benchmarks.compare_opening_finalist_three_60 --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_three_60 --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 三晋级的 40 与 60 节点联合排序

在 8451–8600 的同一批 14 个模型分支上固定原八候选、20 节点晋级和三条队列各 60 节点的探测预算。40 节点专用读出和 60 节点冻结评分分别给仍暂停的晋级队列排名，同分按原入围顺序。每条队列取两档名次中较差的一档，优先选择这个名次最靠前的队列。联合名次并列时依次用 40 节点专用名次和原入围顺序。两档评分来自同一条续搜队列的实际暂停，完整探测后的终选队列累计上限为 1,030。新规则来自对已观察发牌的分析，验收条件是保住两晋级试用的全部胜局并新增至少一局。

| 终选规则 | 模型分支胜局 | 首步分支累计展开 |
|---|---|---:|
| 两晋级试用，60 节点冻结评分 | 8494、8589、8592 | 9,328 |
| 三晋级，60 节点冻结评分 | 8589、8592、8596 | 8,474 |
| 三晋级，探测到 60 节点并沿用 40 节点专用读出 | 8589、8592、8596 | 7,694 |
| 三晋级，两档联合排序 | 8494、8589、8592、8596 | 7,220 |

8494 的两档坐标次序分别为 13、30、17 和 17、30、13，联合排序选中两档均排第 2 的可解坐标 30。联合排序保住两晋级试用的三局，新增 8596，累计少展开 2,108 个节点。它达到进入独立对照的条件，8601–8650 留给下一交付首次测试。 [逐局名次、胜负与计数](../reports/opening_finalist_joint_ranks_8451_8600/comparison.json) · [8494 胜路](../reports/opening_finalist_three_60_8451_8600/traces/seed_008494/move_030_nodes_1030.json)

两次实跑报告逐字节一致。独立核验从头重建 84 个暂停观测，重跑 14 个联合终选并将选中的队列分别定额重搜。四条胜路均与此前已核验的 1,030 节点胜路逐步一致。665 项单元测试通过。 [独立核验](../reports/opening_finalist_joint_ranks_8451_8600/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_joint_ranks_8451_8600'
$copy = 'reports/opening_finalist_joint_ranks_8451_8600_reproduction'
$source = 'reports/opening_finalist_three_60_8451_8600/verification.json'
python -B -m benchmarks.compare_opening_finalist_joint_ranks --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_joint_ranks --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 两档联合排序的首次独立 50 局

首次启用 8601–8650，固定已有两晋级试用和已核验的两档联合排序。两组共用 5,000 节点总上限、3,750 节点首轮和 2,500 次展开分流窗口。两晋级基线逐局调用真实终端 `--fusion-two-stage --opening-finalist-60`，核对进程内的路线、晋级、终选坐标和胜路。联合排序通过同一进程内分流入口运行。各自的晋级队列均完成 60 节点探测后，基线与联合排序的终选累计上限分别为 1,070 和 1,030。搜索前核对历史观察范围、冻结模型分组和两份读出的训练发牌。独立试用的验收条件是保住全部基线胜局并新增至少一局，8651–8700 继续预留。

| 方案 | 50 局解出 | 累计展开 | 4 个模型分支累计展开 |
|---|---:|---:|---:|
| 两晋级 60 节点试用 | 41 | 57,807 | 3,074 |
| 三晋级，两档联合排序 | 41 | 57,452 | 2,719 |

两组解出同一批 41 局。40 局止于首轮，6 局继续原队列，4 局进入模型分支。联合排序把 8610 的终选从坐标 26 改为 31，把 8631 从坐标 10 改为 27，这两局和其余两个模型分支均未解。联合排序累计少展开 355 个节点，未达到新增胜局的验收条件。 [逐局与配对结果](../reports/opening_finalist_joint_holdout_8601_8650/comparison.json)

两次报告与 41 条共享胜路逐字节一致。独立核验重跑 100 个配置，重搜 8 条所选模型队列，重建 24 个暂停观测，并逐步复放全部胜路。搜索前核对了 4,850 个已观察发牌及两份读出的拟合集，分别包含 123 局和 45 局。665 项单元测试通过。 [独立核验](../reports/opening_finalist_joint_holdout_8601_8650/verification.json)

集中维护复跑三晋级探测、两档联合排序和本批独立对照的核验入口，校验 57 个不同文件引用，清理 3 份报告和 45 份胜路的逐字节一致副本，并同步 README、实验记录和项目交接。

~~~powershell
$primary = 'reports/opening_finalist_joint_holdout_8601_8650'
$copy = 'reports/opening_finalist_joint_holdout_8601_8650_reproduction'
$observed = 'reports/opening_finalist_joint_ranks_8451_8600/verification.json'
$baseline = 'reports/opening_finalist_60_cli_holdout_8551_8600/verification.json'
python -B -m benchmarks.compare_opening_finalist_joint_holdout --verification $observed --baseline-verification $baseline --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_joint_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 两档联合排序独立批次的全首步回查

回查 8601–8650 中实际进入模型分支的 8607、8610、8616、8631。按原发牌生成的顺序枚举所有合法首步，将首步后的牌面按对称状态归类。每个原始坐标分别核对累计 1,030、1,070 和 1,250 节点的胜负和搜索计数，前两档对应联合排序与两晋级试用的实际终选上限。对可解坐标再夹逼最低累计上限，检查该上限复现原胜路且少一个节点时未解。另从原发牌重现 3,750 节点暂停，再将原队列独立续至 5,000。逐局对齐两组归档的入围、晋级、终选与实际定额胜负。

| 发牌 | 合法坐标 | 对称类 | 1,030 节点内胜步 | 1,070 节点内胜步 | 1,250 节点内胜步 |
|---|---:|---:|---:|---:|---:|
| 8607 | 34 | 10 | 0 | 0 | 0 |
| 8610 | 37 | 13 | 0 | 0 | 0 |
| 8616 | 34 | 10 | 0 | 0 | 0 |
| 8631 | 33 | 9 | 0 | 0 | 8 |

四局原队列续至 5,000 节点均未解。8631 的可解坐标属于两个对称类，坐标 6–8 最少需要 1,084 节点，坐标 5 需要 1,108，坐标 26–29 均需要 1,100。两组实跑都把坐标 27 晋级。联合排序续搜 27，但累计上限为 1,030。两晋级试用续搜的坐标 10 在 1,250 内仍未解。八候选中还包含最少需 1,084 节点的坐标 6，该坐标未晋级。 [逐坐标结果和最低上限](../reports/opening_finalist_joint_successors_8601_8650/successors.json) · [坐标 27 的定额胜路](../reports/opening_finalist_joint_successors_8601_8650/traces/seed_008631/move_027_nodes_1250.json)

两次报告和八条胜路逐字节一致。独立核验重跑 414 个坐标预算组合、四条原队列、八个实际模型分支配置，并对八个最低上限复跑上限和少一个节点的相邻情况。665 项单元测试通过。8651–8700 继续预留。 [独立核验](../reports/opening_finalist_joint_successors_8601_8650/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_joint_successors_8601_8650'
$copy = 'reports/opening_finalist_joint_successors_8601_8650_reproduction'
$source = 'reports/opening_finalist_joint_holdout_8601_8650/verification.json'
python -B -m benchmarks.analyze_opening_finalist_joint_holdout_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_opening_finalist_joint_holdout_successors --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 联合排序的两档首轮预算回查

固定已观察的 8601–8650、两份读出、20 节点晋级和三条队列各 60 节点的联合排序。5,000 节点总上限和 2,500 次展开分流窗口保持一致。首轮分别采用 3,750、3,680 和 3,650 节点，完整探测后的单条终选上限分别为 1,030、1,100 和 1,130。3,680 档给 8631 的坐标 27 恰好留出已核验的最低上限，3,650 档多留 30 个节点。三种预算都逐局实跑，核对入围、晋级、终选、胜负及胜路。候选须保住 3,750 档的全部胜局并新增至少一局。多个候选符合时，先比较新增胜局数，再选首轮预算更高的一档。8651–8700 继续预留。

| 首轮节点 | 完整探测后的终选上限 | 解出局数 | 累计展开 |
|---:|---:|---:|---:|
| 3,750 | 1,030 | 41 | 57,452 |
| 3,680 | 1,100 | 42 | 57,394 |
| 3,650 | 1,130 | 42 | 57,465 |

两档均保住原有 41 局，且都在 8631 续搜坐标 27，复现之前核验的胜路。3,680 档的 50 局分流路线逐局与 3,750 档相同，少展开 58 个节点。3,650 档将 8610 从模型分支改为继续原队列，此局仍未解，累计多展开 13 个节点。按已记录的选择规则，固定 3,680 档进入下一批独立对照。 [逐局、路线和配对结果](../reports/opening_finalist_joint_root_budgets_8601_8650/comparison.json) · [8631 的 1,100 节点胜路](../reports/opening_finalist_joint_root_budgets_8601_8650/traces/seed_008631/joint_3680.json)

两次报告和 83 条新归档胜路逐字节一致。独立核验重跑 150 个配置，复现 50 个已归档的 3,750 档结果，并用定额重搜验证 11 条所选模型队列与全部新归档胜路。665 项单元测试通过。 [独立核验](../reports/opening_finalist_joint_root_budgets_8601_8650/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_joint_root_budgets_8601_8650'
$copy = 'reports/opening_finalist_joint_root_budgets_8601_8650_reproduction'
$source = 'reports/opening_finalist_joint_successors_8601_8650/verification.json'
python -B -m benchmarks.compare_opening_finalist_joint_root_budgets --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_joint_root_budgets --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 3,680 节点首轮的独立 50 局

首次启用 8651–8700。固定已验收的两晋级 60 节点试用、原 3,750 节点首轮的联合排序，以及经已观察批次选出的 3,680 节点首轮联合排序。两组联合排序沿用同一套 20 节点晋级、40 与 60 节点评分和三条队列各 60 节点的探测安排，完整探测后的终选上限分别为 1,030 和 1,100。两晋级试用的完整终选上限为 1,070，逐局另由真实终端复现。三组共用 5,000 节点总上限、2,500 次展开分流窗口和冻结模型。搜索前核对拟合、历史观察和预留范围，分别用两个对照组配对统计新增及丢失的胜局。8701–8750 继续预留。

| 方案 | 50 局解出 | 累计展开 | 首轮解出 | 原队列续搜 | 模型分支 |
|---|---:|---:|---:|---:|---:|
| 两晋级 60 节点试用 | 37 | 69,905 | 37 | 8 | 5 |
| 3,750 节点首轮联合排序 | 37 | 69,469 | 37 | 8 | 5 |
| 3,680 节点首轮联合排序 | 37 | 70,270 | 37 | 9 | 4 |

三组解出同一批 37 局。3,680 档较两晋级试用多展开 365 个节点，较原联合排序多展开 801 个。唯一改变分流的 8672 在两组对照中均走模型分支并选坐标 17，3,680 档改为继续原队列，较原联合排序多展开 958 个节点，三组均未解。两组联合排序在 8671、8698 分别选坐标 13、26，两晋级试用分别选 22、33，结果均未解。3,680 档相对两组对照均未新增胜局，8701–8750 继续预留。 [逐局路线、胜负与计数](../reports/opening_finalist_joint_root_holdout_8651_8700/comparison.json)

基线 50 局的真实终端结果逐局核对通过。两次报告及 74 条胜路逐字节一致。独立核验重跑 150 个配置和 14 条所选模型队列，重建 54 个暂停观测并精确复放胜路。发牌与 4,900 个已观察发牌及两份读出的拟合集隔离。665 项单元测试通过。 [独立核验](../reports/opening_finalist_joint_root_holdout_8651_8700/verification.json)

集中维护重跑全首步回查、首轮预算调整和本次独立对照的核验入口，校验 217 个不同文件引用，清理 3 份报告和 165 份胜路的逐字节一致副本，并同步 README、实验记录与项目交接。

~~~powershell
$primary = 'reports/opening_finalist_joint_root_holdout_8651_8700'
$copy = 'reports/opening_finalist_joint_root_holdout_8651_8700_reproduction'
$source = 'reports/opening_finalist_joint_root_budgets_8601_8650/verification.json'
python -B -m benchmarks.compare_opening_finalist_joint_root_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_opening_finalist_joint_root_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 3,680 节点独立批次的全首步与分流回查

回查 8651–8700 中至少有一组实际走入模型分支的 8657、8666、8671、8672、8698。按原发牌枚举所有合法首步及首步后的对称类，逐坐标核对 1,030、1,070、1,100 三档终选预算与 1,250、1,320 两档完整补搜预算。对可解坐标额外验证最低累计上限及少一个节点时的结果。另从 3,750 和 3,680 两个实际首轮暂停点分别将原队列续至 5,000。对唯一改走原队列的 8672，从同一 3,680 节点暂停强制走模型分支，使用原来的三晋级与联合排序，再把实际选中的坐标与定额搜索对齐。

| 发牌 | 合法首步 | 对称类 | 1,030、1,070、1,100 档各自可解首步数 | 1,250 档 | 1,320 档 | 原队列续至 5,000 |
|---|---:|---:|---:|---:|---:|---|
| 8657 | 37 | 13 | 0 | 0 | 0 | 解出 |
| 8666 | 35 | 11 | 0 | 0 | 0 | 未解 |
| 8671 | 33 | 9 | 0 | 8 | 8 | 未解 |
| 8672 | 34 | 10 | 4 | 4 | 4 | 未解 |
| 8698 | 36 | 12 | 0 | 2 | 7 | 未解 |

8657 从两个暂停点续搜都复现同一条原队列胜路。8672 的坐标 5 已入围并晋级，最低上限仅 739 节点。强制走模型分支后，固定联合排序在 1,100 节点上限下仍选中未解的坐标 17，本局还存在终选漏选。8671 两组联合排序选中的坐标 13 最少需要 1,133 节点，超过实跑上限。8698 的可解坐标 15 在八候选中，最少需要 1,250 节点，三组均未将它晋级。 [定额胜负、最低上限和分流记录](../reports/opening_finalist_joint_root_successors_8651_8700/successors.json) · [8657 的原队列胜路](../reports/opening_finalist_joint_root_successors_8651_8700/traces/seed_008657/original_queue.json)

两次报告与 46 条胜路逐字节一致。独立核验重搜 875 个坐标预算组合、10 次原队列续搜、15 个归档配置和 1 个强制模型分支，复核 19 个最低可解上限。665 项单元测试通过。8701–8750 继续预留。 [独立核验](../reports/opening_finalist_joint_root_successors_8651_8700/verification.json)

~~~powershell
$primary = 'reports/opening_finalist_joint_root_successors_8651_8700'
$copy = 'reports/opening_finalist_joint_root_successors_8651_8700_reproduction'
$source = 'reports/opening_finalist_joint_root_holdout_8651_8700/verification.json'
python -B -m benchmarks.analyze_opening_finalist_joint_root_holdout_successors --verification $source --output-dir $copy
python -B -m benchmarks.analyze_opening_finalist_joint_root_holdout_successors --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 两批首轮暂停的双路线回查

合用已观察的 8601–8650 和 8651–8700，覆盖全部 3,750 节点首轮暂停。两条路线使用相同的首轮搜索和 5,000 节点总上限。一条从暂停点继续原队列，另一条按固定的三晋级与两档联合排序实跑。保留首轮基础牌堆峰值、首次达到峰值的展开位置、距暂停的展开数，以及现行 2,500 窗口实际选择的路线。按发牌记录两条路线的预算、展开数、胜负与胜路。原规则实际选中的路线须逐局复现已归档结果。8701–8750 继续预留。

100 局中 77 局首轮解出，23 局暂停。现行规则选择原队列续搜 14 局、模型分支 9 局，暂停后仅解出 8615，全批合计 78 局。双路线实跑显示 8615 两条路线均可解，8657 仅原队列可解，余下 21 局两条路线均未解。两条路线的可解集合合计可覆盖 79 局。8657 首次达到基础牌堆峰值 12 张后又展开了 2,845 个节点，超出现行 2,500 次展开窗口。 [逐局双路线记录](../reports/joint_rank_paused_routes_8601_8700/comparison.json) · [8657 的原队列胜路](../reports/opening_finalist_joint_root_successors_8651_8700/traces/seed_008657/original_queue.json)

| 暂停后的路线安排 | 暂停后解出 | 23 局共计续搜展开 |
|---|---|---:|
| 现行 2,500 展开窗口 | 8615 | 17,948 |
| 全部继续原队列 | 8615、8657 | 21,563 |
| 全部走联合排序模型分支 | 8615 | 13,694 |

两次报告和新增的 8615 模型分支胜路逐字节一致。独立核验复查 100 个首轮、重跑 46 次暂停后搜索，核对 23 次现行分流与归档的结果，逐步核对既有胜路并精确复放新增胜路。665 项单元测试通过。 [独立核验](../reports/joint_rank_paused_routes_8601_8700/verification.json)

~~~powershell
$primary = 'reports/joint_rank_paused_routes_8601_8700'
$copy = 'reports/joint_rank_paused_routes_8601_8700_reproduction'
$source = 'reports/opening_finalist_joint_root_successors_8651_8700/verification.json'
python -B -m benchmarks.compare_joint_rank_paused_routes --verification $source --output-dir $copy
python -B -m benchmarks.compare_joint_rank_paused_routes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 2,500 与 2,850 展开分流窗口的观察回查

对 8451–8600 所有 3,750 节点首轮暂停逐局实跑两条路线，并合并 8601–8700 已核验的双路线记录。两条路线分别是原队列续至 5,000 和三晋级联合排序模型分支。冻结两份读出、5,000 节点总预算和原晋级探测参数，比较 2,500 与 2,850 两个分流窗口。窗口依据从首次达到基础牌堆峰值到首轮暂停之间的展开数选择路线，严格小于窗口时续搜原队列。统计两组全批胜负、分流和累计展开，并重跑所有改走另一条路线的发牌，核对较宽窗口的实搜结果。候选需保住现行全部胜局并新增胜局，8701–8750 继续预留。

| 展开窗口 | 250 局解出 | 累计展开 | 首轮解出 | 原队列续搜 | 模型分支 |
|---:|---:|---:|---:|---:|---:|
| 2,500 | 193 | 358,336 | 177 | 50 | 23 |
| 2,850 | 194 | 362,032 | 177 | 59 | 14 |

较宽窗口让 9 局改为继续原队列，补回 8528、8657，丢掉 8592，累计多展开 3,696 个节点。因此 2,850 未达到保住原有胜局的验收条件。8451–8600 中原联合排序解出的 8494、8589、8592、8596，原队列续至 5,000 均未解。8528 首次达到峰值后到暂停共展开 2,585 次，8592 为 2,598 次。严格小于窗口的分流规则为两局留出了可进一步核验的窗口范围。 [逐局、胜负和路由变化](../reports/joint_rank_route_window_8451_8700/comparison.json) · [8528 原队列胜路](../reports/joint_rank_route_window_8451_8700/traces/seed_008528/continuation.json)

两次报告和 4 条新归档胜路逐字节一致。独立核验回查 150 个早期首轮，复跑 100 个双路线配置，核对后续已验证的 46 个双路线配置，并用 2,850 窗口实跑全部 9 个改分流发牌。665 项单元测试通过。 [独立核验](../reports/joint_rank_route_window_8451_8700/verification.json)

集中维护重跑五局全首步、两批双路线和本次窗口回查的核验入口，校验 80 个不同文件引用，清理 3 份报告和 51 条胜路的逐字节一致副本，并同步 README、实验记录和项目交接。

~~~powershell
$primary = 'reports/joint_rank_route_window_8451_8700'
$copy = 'reports/joint_rank_route_window_8451_8700_reproduction'
$source = 'reports/joint_rank_paused_routes_8601_8700/verification.json'
python -B -m benchmarks.compare_joint_rank_route_window --verification $source --output-dir $copy
python -B -m benchmarks.compare_joint_rank_route_window --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 2,590 展开窗口的首次独立 50 局

先用已观察的 8451–8700 对照固定 2,500 和 2,590 两个窗口。基于已经逐局实跑的双路线记录复算胜负和展开数，并按 2,590 窗口重新运行所有改分流的发牌。只有保住现行全部胜局并至少新增一局，才首次启用 8701–8750。独立对照冻结两份读出、3,750 节点首轮、5,000 节点总上限和原三晋级联合排序，分别通过同一进程内分流入口实跑两种窗口。按发牌核对冻结模型、拟合和已观察范围的隔离，8751–8800 继续预留。

观察预检的 2,500 和 2,590 窗口分别解出 193、194 局。较宽窗口保住原有胜局，在 8528、8569、8672 把模型分支改为原队列续搜。8528 改走原队列后解出，另外两局都未解，累计多展开 1,211 个节点。三个改分流结果均实跑核对通过。

| 独立批次窗口 | 50 局解出 | 累计展开 | 首轮路线 | 原队列续搜 | 模型分支 |
|---:|---:|---:|---:|---:|---:|
| 2,500 | 33 | 84,226 | 31 | 13 | 6 |
| 2,590 | 33 | 84,226 | 31 | 13 | 6 |

独立批次的 19 个首轮暂停中，没有峰值距暂停的展开数处在 2,500 至 2,589 之间的发牌。两组逐局选择相同路线，8705、8719 经原队列续搜解出，六个模型分支均未解。胜局、总展开和路线逐局一致，本批未达到新增胜局的条件。 [预检、逐局与配对结果](../reports/joint_rank_narrow_window_holdout_8701_8750/comparison.json)

两次报告与 33 条胜路逐字节一致。独立核验重跑 100 个配置、12 次模型分支和两组共 72 个暂停观测，逐步复放胜路。搜索前核对了 4,950 个已观察发牌及两份读出的拟合集。665 项单元测试通过。 [独立核验](../reports/joint_rank_narrow_window_holdout_8701_8750/verification.json)

~~~powershell
$primary = 'reports/joint_rank_narrow_window_holdout_8701_8750'
$copy = 'reports/joint_rank_narrow_window_holdout_8701_8750_reproduction'
$source = 'reports/joint_rank_route_window_8451_8700/verification.json'
python -B -m benchmarks.compare_joint_rank_narrow_window_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_joint_rank_narrow_window_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 2,590 展开窗口的第二批独立对照与百局配对

首次启用 8751–8800 前，沿用 2,500 和 2,590 两个固定窗口、3,750 节点首轮、5,000 节点总上限、两份冻结读出与原三晋级联合排序。逐项核对本批与 5,000 个历史观察发牌、两份读出的拟合集合及冻结模型划分的隔离。8801–8850 继续预留。

| 发牌 | 2,500 解出 | 2,590 解出 | 每组累计展开 | 首轮路线 | 原队列续搜 | 模型分支 | 改分流 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8701–8750 | 33 | 33 | 84,226 | 31 | 13 | 6 | 0 |
| 8751–8800 | 34 | 34 | 80,555 | 31 | 12 | 7 | 0 |
| 合计 | 67 | 67 | 164,781 | 62 | 25 | 13 | 0 |

第二批 19 个首轮暂停的峰值距暂停均未落入 2,500 至 2,589 次展开的差异区间。按发牌配对汇总后，百局的路线、胜负和展开数逐局相同。两批都没有发牌实际触发窗口差异，独立结果未达到至少新增一局的采用条件。 [第二批逐局结果和百局配对](../reports/joint_rank_narrow_window_holdout_8751_8800/comparison.json)

第二批的两次对照报告及 34 条共享胜路逐字节一致。独立核验重跑第二批 100 个配置、14 次模型分支和 84 个暂停观测，并精确复放全部胜路。核验同时检查首批已验收报告及其胜路摘要，按发牌重新汇总两批。665 项单元测试通过。 [独立核验](../reports/joint_rank_narrow_window_holdout_8751_8800/verification.json)

~~~powershell
$proof = 'reports/joint_rank_narrow_window_holdout_8701_8750/verification.json'
$primary = 'reports/joint_rank_narrow_window_holdout_8751_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_joint_rank_narrow_window_replication --verification $proof --output-dir $copy
python -B -m benchmarks.compare_joint_rank_narrow_window_replication --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 两批窄窗口对照的双路线回查

从已验收的 8701–8800 百局归档重新确定 38 次首轮暂停。每局分别继续原队列和强制走模型分支，沿用 3,750 节点首轮、5,000 节点总上限、两份冻结读出及三晋级联合排序。逐局将现行 2,500 窗口所选路线与归档核对。8801–8850 继续预留。

| 发牌 | 暂停数 | 仅原队列续搜可解 | 仅模型分支可解 | 两条均可解 | 两条均未解 |
|---|---:|---|---|---:|---:|
| 8701–8750 | 19 | 8705、8719 | 0 局 | 0 | 17 |
| 8751–8800 | 19 | 8793 | 8762、8786 | 0 | 16 |
| 合计 | 38 | 3 局 | 2 局 | 0 | 33 |

原队列独占胜局 8705、8719、8793 的峰值距暂停依次为 0、1,266、1,873 次展开。模型分支独占胜局 8786、8762 分别为 2,938 和 3,200。现行窗口选中全部 5 条胜路，两条实跑路线上限内一共仍是 67 局可解。这批发牌上的改进空间集中在 33 个两条路线均未解的首轮暂停。 [双路线结果与峰值距暂停](../reports/joint_rank_narrow_window_pauses_8701_8800/comparison.json)

两份对照报告逐字节一致。独立核验从初始牌面重跑 100 个首轮和 76 次双路线搜索，核对 38 个现行分流结果。五个暂停胜局沿用各自的已验收轨迹并逐步对齐。665 项单元测试通过。 [独立核验](../reports/joint_rank_narrow_window_pauses_8701_8800/verification.json)

集中维护复跑两个独立窗口批次和本次双路线回查的三个核验入口。校验这三份归档中的 76 个不同文件引用，清理逐字节核对一致的三份复跑报告与 67 份胜路副本，并同步 README、实验记录和交接文档。

~~~powershell
$proof = 'reports/joint_rank_narrow_window_holdout_8751_8800/verification.json'
$primary = 'reports/joint_rank_narrow_window_pauses_8701_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_joint_rank_narrow_window_pauses --verification $proof --output-dir $copy
python -B -m benchmarks.compare_joint_rank_narrow_window_pauses --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 窄窗口双路线未解局的全首步回查

从 8701–8800 的已核验双路线归档提取两条路线均未解的 33 局。用模型终选的累计上限 1,030 节点，按现行搜索深度、优先级和对称去重逐个实跑 1,136 个合法首步坐标，并归入 344 个对称类。同一类保留每个坐标的结果，避免入围代表的胜负掩盖其他坐标。逐局将归档终选队列与独立定额搜索核对。8801–8850 继续预留。

仅 8729 存在预算内胜步。其第 8 个对称类共四个坐标，都从同一牌列移出同一张牌。八候选保留的是移到第一个空闲格的坐标 23，该坐标未解。移到其余三个空闲格的坐标 24、25、26 均在 145 次展开时解出。归档模型分支晋级 27、19、14，终选 27，胜步全部在入围代表处漏掉。其余 32 局在该上限内没有可解首步。 [逐坐标结果与筛选覆盖](../reports/narrow_window_failed_openings_8701_8800/successors.json) · [8729 的坐标 24 胜路](../reports/narrow_window_failed_openings_8701_8800/traces/seed_008729/move_024_nodes_1030.json)

8729 的峰值距暂停为 2,444 次展开，现行 2,500 窗口选择原队列续搜。该局的三条定额胜路只证明替代首步队列有解。要确认完整模型分支能否取得胜局，需要保持八候选所属对称类、晋级和终选预算并实跑替代坐标。

两次全首步报告与三条胜路逐字节一致。独立核验重跑 1,136 个定额首步搜索与 33 个模型分支，精确复放三条胜路。665 项单元测试通过。 [独立核验](../reports/narrow_window_failed_openings_8701_8800/verification.json)

~~~powershell
$proof = 'reports/joint_rank_narrow_window_pauses_8701_8800/verification.json'
$primary = 'reports/narrow_window_failed_openings_8701_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.analyze_narrow_window_failed_openings --verification $proof --output-dir $copy
python -B -m benchmarks.analyze_narrow_window_failed_openings --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 窄窗口批次的空闲格代表对照

在 8701–8800 已观察的 38 次首轮暂停上，两组都强制运行模型分支。候选组只将移入空闲格的首步替换为同类中目标格最靠右的合法坐标，八个对称类及顺序不变。两组使用相同的冻结读出、20 节点首档、三晋级、60 节点次档与 1,030 节点终选上限。报告同时按现行窗口记录原路线。8801–8850 继续预留。

| 强制模型分支的候选代表 | 38 局解出 | 累计展开 |
|---|---|---:|
| 现行坐标 | 8762、8786 | 131,144 |
| 同类最右空闲格 | 8762、8786 | 131,472 |

最右落点改变全部 38 局的入围坐标，29 局改变终选。8729 的可解坐标 26 替换同类坐标 23 后入围。候选的三晋级坐标为 27、22、31，终选 22 仍未解。8762 改用同类坐标 21，8786 改用同类坐标 20，两局均保住胜局。按现行分流回算，百局仍为同样的 67 局可解。 [两组逐局对照](../reports/narrow_window_opening_representatives_8701_8800/comparison.json)

两次报告和两条替代坐标的胜路逐字节一致。独立核验重跑 76 个模型分支配置，将 38 个现行代表配置与归档对齐，并精确复放两条新轨迹。665 项单元测试通过。 [独立核验](../reports/narrow_window_opening_representatives_8701_8800/verification.json)

~~~powershell
$proof = 'reports/narrow_window_failed_openings_8701_8800/verification.json'
$primary = 'reports/narrow_window_opening_representatives_8701_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_narrow_window_opening_representatives --verification $proof --output-dir $copy
python -B -m benchmarks.compare_narrow_window_opening_representatives --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 窄窗口批次的三晋级位回查

从已核验的 38 局最右空闲格对照取出每局的八个候选，在现行搜索参数和 1,030 节点终选上限下独立定额运行，逐局核对归档终选结果。对未晋级的可解候选，分别替换三个晋级位之一，保留另外两条队列及其顺序。八候选、20 节点首档、40 与 60 节点评分、联合排序和终选上限保持固定。替换使用已观察的胜负标签，仅用于定位漏选环节。8801–8850 继续预留。

| 发牌 | 八候选内可解坐标 | 原晋级坐标 | 三种替换后的结果 |
|---:|---|---|---|
| 8719 | 25 | 4、12、16 | 坐标 25 三次均获终选并解出 |
| 8729 | 26 | 27、22、31 | 坐标 26 在两档和联合排名中三次均排末位 |
| 8762 | 21 | 21、35、25 | 原终选 21 已解 |
| 8786 | 20、24 | 20、24、8 | 原终选 20 已解 |

304 个定额搜索共识别 5 个可解坐标。8719 和 8729 的唯一胜步都漏在原晋级。六次替换中，8719 赢三次，但该局的现行原队列已经可解。8729 的三个替换依次终选 22、27、27，均未解。8729 在八候选内的胜步已经明确，单独调整晋级无法使现行联合终选选中它。 [定额结果与三种替换](../reports/narrow_window_promotion_slots_8701_8800/comparison.json) · [8729 坐标 26 的定额胜路](../reports/narrow_window_promotion_slots_8701_8800/traces/seed_008729/move_026_nodes_1030.json)

两次报告及五条定额胜路逐字节一致。独立核验重跑 304 个定额搜索和 6 个替换模型分支，精确复放五条胜路。665 项单元测试通过。 [独立核验](../reports/narrow_window_promotion_slots_8701_8800/verification.json)

集中维护复跑全首步回查、候选代表对照和晋级位回查的三个核验入口，校验三份归档中的 19 个不同文件引用，清理三份复跑报告及 10 份逐字节一致的胜路副本，并同步项目文档。

~~~powershell
$proof = 'reports/narrow_window_opening_representatives_8701_8800/verification.json'
$primary = 'reports/narrow_window_promotion_slots_8701_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.analyze_narrow_window_promotion_slots --verification $proof --output-dir $copy
python -B -m benchmarks.analyze_narrow_window_promotion_slots --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 最右空闲格代表的同预算终选标签

根据 8451–8700 的双路线归档，从 73 次首轮暂停生成历史拟合候选。用 8701–8800 的 38 次首轮暂停单独生成观察复核集。两组逐一重建最右空闲格代表的八候选及其 40、60 节点暂停牌面，并续搜到累计 1,030 节点取得真实胜负。同局、同档且均仍暂停的一胜一负才组成监督对。8801–8850 保持预留。

| 数据分区 | 暂停发牌 | 开局候选 | 每档正例 | 每档负例 | 每档同局胜负对 | 贡献胜负对的发牌 |
|---|---:|---:|---:|---:|---:|---:|
| 历史拟合候选 8451–8700 | 73 | 584 | 15 | 569 | 103 | 14 |
| 观察复核 8701–8800 | 38 | 304 | 5 | 299 | 33 | 4 |

现行 40 节点读出、60 节点冻结估值在历史拟合候选上分别正确排序 70/103、66/103 对，在观察复核上分别正确排序 20/33、17/33 对。历史胜负对来自 14 局，单局最多贡献 12 对，可以进行按发牌分组的小规模拟合对照。观察复核只覆盖 4 局有胜步的发牌，结果按局一起查看。

观察复核的五个正例为 8719 的 25、8729 的 26、8762 的 21，以及 8786 的 20 和 24。五条定额胜路均与归档逐步一致，同时核对了原模型分支及晋级位替换中已记录的暂停结果和现行读出。 [配对汇总](../reports/narrow_window_finalist_labels_8451_8800/comparison.json) · [拟合候选标签](../reports/narrow_window_finalist_labels_8451_8800/fit_finalist_pauses.jsonl) · [观察复核标签](../reports/narrow_window_finalist_labels_8451_8800/review_finalist_pauses.jsonl)

两次标签报告、两份数据和 15 条拟合集胜路逐字节一致。独立核验从头重搜 888 个终选定额结果与 1,776 个暂停牌面，重算配对，并按发牌检查隔离。665 项单元测试通过。 [独立核验](../reports/narrow_window_finalist_labels_8451_8800/verification.json)

~~~powershell
$fit = 'reports/joint_rank_route_window_8451_8700/verification.json'
$review = 'reports/narrow_window_promotion_slots_8701_8800/verification.json'
$primary = 'reports/narrow_window_finalist_labels_8451_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.build_narrow_window_finalist_labels --fit-verification $fit --review-verification $review --output-dir $copy
python -B -m benchmarks.build_narrow_window_finalist_labels --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 最右空闲格代表的双档终选读出四折对照

冻结状态编码器，从冻结状态值初始化两个线性读出，分别使用 40、60 节点真实胜负标签拟合。同局胜负对先在局内平均，各含胜负对的发牌再等权。8451–8700 的 73 个历史暂停按发牌分为四折，各折包含 19、18、18、18 局，贡献胜负对的发牌为 4、4、3、3 局。三个试用配置先比较历史折外八候选联合排名的首位命中，遇到并列再比较少丢现行首位胜步及同局胜负顺序。配置和完整历史拟合权重写入文件后才读取 8701–8800 的观察标签。8801–8850 继续预留。

| 联合排序配置 | 历史折外首位命中 | 历史折外胜步排在负步前 | 观察首位命中 | 观察胜步排在负步前 |
|---|---:|---:|---:|---:|
| 现行两档 | 2/14 | 63/103 | 1/4 | 20/33 |
| 仅换 40 节点读出 | 4/14 | 71/103 | 2/4 | 19/33 |
| 仅换 60 节点读出 | 3/14 | 74/103 | 1/4 | 16/33 |
| 两档均换 | 2/14 | 66/103 | 2/4 | 19/33 |

历史折外锁定仅替换 40 节点读出。联合首位新增 8471、8494、8515，失去 8596，保住 8615。单看 40 节点评分，历史折外正确排序从 70 对降到 63 对。上表统计八候选的排序。

按实际三晋级名单重新计算，锁定配置保住 8762 的 21 和 8786 的 20。8729 的坐标 26 在八候选联合排名从第 6 升到第 5，三次强制晋级后依次排第 3、第 2、第 2，均未进入首位。8719 的坐标 25 在三次替换中由首位降到末位。观察结果是对已归档暂停牌面的评分回查，完整分流仍需通过定额实跑核验。 [逐局与各组三晋级排名](../reports/narrow_window_finalist_readouts_8451_8800/comparison.json)

两次报告和权重逐字节一致。独立核验重拟合四折及完整历史权重，在读取观察标签前锁定相同配置，复算 38 局观察排序与 44 组三晋级排序，并核对冻结编码器。665 项单元测试通过。 [核验记录](../reports/narrow_window_finalist_readouts_8451_8800/verification.json)

~~~powershell
$proof = 'reports/narrow_window_finalist_labels_8451_8800/verification.json'
$primary = 'reports/narrow_window_finalist_readouts_8451_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.train_narrow_window_finalist_readouts --verification $proof --output-dir $copy
python -B -m benchmarks.train_narrow_window_finalist_readouts --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 窄窗口批次的三档较晚终选探测

在 8701–8800 的 38 组原晋级名单和 6 组已带标签的晋级位替换上实跑三档模型分支。固定 3,750 节点首轮、5,000 节点总预算、最右空闲格八候选和 20 节点晋级。40 节点使用历史折外锁定的读出，60、100 或 120 节点使用冻结估值，沿用联合排名。8801–8850 继续预留。

| 后档探测 | 终选累计节点上限 | 38 组原晋级的胜局 | 原晋级累计展开 | 强制替换的胜局 |
|---:|---:|---|---:|---|
| 60 | 1,030 | 8762、8786 | 131,672 | 无 |
| 100 | 950 | 8786 | 131,574 | 8729 坐标 26 换入第三位 |
| 120 | 910 | 8762、8786 | 128,597 | 8729 坐标 26 换入第三位 |

100 节点档在 8762 从可解坐标 21 改选未解坐标 35。坐标 21 在 950 节点内仍可解，失利发生在终选。120 档在 8786 改选同样可解的坐标 24，保住两局且累计少展开 3,075 个节点。沿用归档分流时，三档在百局中分别对应 67、66、67 个胜局。

8729 的坐标 26 在三个终选上限内均可解。只有把它放进第三个晋级位并探测到 100 或 120 节点才被选中。原晋级名单均没有坐标 26。8719 的坐标 25 在较短的 950、910 节点上限内均未解，现行原队列仍可解出这局。 [逐局实跑与定额结果](../reports/narrow_window_later_finalist_probes_8701_8800/comparison.json) · [8729 在 120 节点档的胜路](../reports/narrow_window_later_finalist_probes_8701_8800/traces/seed_008729/forced_26_3_probe_120.json)

两次报告和七条胜路逐字节一致。独立核验重跑 132 个模型配置与 15 个已知胜步的定额搜索，并精确复放七条胜路。665 项单元测试通过。 [独立核验](../reports/narrow_window_later_finalist_probes_8701_8800/verification.json)

集中维护复跑终选标签、发牌四折拟合和三档探测的三个核验入口，校验 40 个不同文件引用，清理逐字节一致的三份复跑报告、两份标签副本、一份权重副本和 22 条胜路副本，并同步项目文档。

~~~powershell
$proof = 'reports/narrow_window_finalist_readouts_8451_8800/verification.json'
$primary = 'reports/narrow_window_later_finalist_probes_8701_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_narrow_window_later_finalist_probes --verification $proof --output-dir $copy
python -B -m benchmarks.compare_narrow_window_later_finalist_probes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 910 节点终选上限的第三位晋级标签

从验收过的 73 个历史拟合暂停和 38 个观察暂停重建最右空闲格八候选。保存各队列 20 节点的暂停牌面、冻结估值和现行读出分数，再按 120 节点探测档对应的 910 节点终选上限独立定额取胜负。按现行晋级先选冻结首名，再由 20 节点读出选两个晋级伙伴。第三位的训练范围只含前两位之外的六个候选，继续按同局胜负配对。8801–8850 继续预留。

| 数据分区 | 暂停发牌 | 八候选正例 / 候选 | 八候选胜负对 | 第三位正例 / 候选 | 第三位胜负对 | 贡献第三位胜负对的发牌 |
|---|---:|---:|---:|---:|---:|---:|
| 历史拟合 8451–8700 | 73 | 7 / 584 | 49 | 3 / 438 | 15 | 3 |
| 观察复核 8701–8800 | 38 | 4 / 304 | 26 | 1 / 228 | 5 | 1 |

历史拟合集的 8552 依靠现行第三位的坐标 29 保有胜步。8592 的坐标 27 和 8661 的坐标 25 可通过替换第三位新增覆盖，当前三晋级名单均没有它们。观察复核中，8729 的 26 是唯一可通过第三位新增覆盖的坐标。8762 的坐标 21、8786 的坐标 20 和 24 已由受保护的前两位覆盖。8719 的坐标 25 在较短的 910 上限内未解。第三位历史胜负对只来自三局，每局各五对，四折无法各保留一局带第三位胜负对的发牌。 [逐局配对与第三位覆盖](../reports/narrow_window_promotion_labels_8451_8800/comparison.json)

两次报告、两份分区数据和十一条胜路逐字节一致。独立核验重搜 888 个首档暂停和 888 个定额结果，核对全部 38 局观察晋级顺序，并复算按发牌隔离及局内配对。665 项单元测试通过。 [独立核验](../reports/narrow_window_promotion_labels_8451_8800/verification.json)

~~~powershell
$proof = 'reports/narrow_window_later_finalist_probes_8701_8800/verification.json'
$primary = 'reports/narrow_window_promotion_labels_8451_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.build_narrow_window_promotion_labels --verification $proof --output-dir $copy
python -B -m benchmarks.build_narrow_window_promotion_labels --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 第三位晋级标签的历史扩充与四折分组

从 8101–8450 的 350 局已核验归档取出 126 个首轮暂停，使用现行冻结评分器和最右空闲格八候选，重建 20 节点暂停牌面，并逐坐标定额搜索到 910 节点。新标签与原 8451–8700 的拟合标签并入同一索引，两份数据继续按发牌标识各自的来源。8701–8800 仍作为独立观察复核，8801–8850 继续预留。

| 历史拟合范围 | 暂停发牌 | 八候选中的胜步 / 候选 | 第三位胜负对 | 贡献第三位胜负对的发牌 |
|---|---:|---:|---:|---:|
| 新补入 8101–8450 | 126 | 10 / 1,008 | 29 | 5 |
| 原有 8451–8700 | 73 | 7 / 584 | 15 | 3 |
| 合并 8101–8700 | 199 | 17 / 1,592 | 44 | 8 |

合并后，原晋级名单覆盖 9 局，8246 和 8552 依靠现行第三位才有胜步。固定前两位后，8122、8313、8592、8661 各有尚未晋级的胜步可补进第三位。现行 20 节点读出正确排序第三位范围内 20/44 个同局胜负对。原观察复核的 38 个暂停和 5 个第三位胜负对沿用已核验标签。 [逐局覆盖与折分](../reports/narrow_window_promotion_expansion_8101_8800/comparison.json) · [补入的早期标签](../reports/narrow_window_promotion_expansion_8101_8800/early_fit_promotion_pauses.jsonl)

分折按当前仅靠第三位覆盖、第三位可新增覆盖、其余有胜负对、无胜负对的顺序分层，在各层内按 seed 排序，再轮流分配。四折分别留出 50、50、50、49 局，每折有两局含第三位胜负对，对数为 14、10、10、10；两个当前仅靠第三位覆盖的发牌进入不同折。四折只使用合并的历史拟合集。

独立核验重搜 126 个历史首轮和 1,008 个定额标签，核对 10 条胜路，按原文件复算 888 条继承标签及四折划分。报告、补入标签和胜路均逐字节复现。665 项单元测试通过。 [独立核验](../reports/narrow_window_promotion_expansion_8101_8800/verification.json)

~~~powershell
$early = 'reports/routed_refreshed_opening_heads_8101_8450/verification.json'
$later = 'reports/narrow_window_promotion_labels_8451_8800/verification.json'
$primary = 'reports/narrow_window_promotion_expansion_8101_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.extend_narrow_window_promotion_labels --early-verification $early --later-verification $later --output-dir $copy
python -B -m benchmarks.extend_narrow_window_promotion_labels --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 第三位晋级读出的发牌四折对照

冻结编码器和原晋级前两位。只用每局剩余的六个候选，以 910 节点终选胜负拟合一个 20 节点成对线性读出。同局各胜负对先取平均，再对带胜负对的发牌等权。比较现行第三位、全用新读出和现行与新读出联合排序。联合排序按两者中较差的名次排序，并列先用现行名次再用原候选顺序。历史采用条件是保住现行全部覆盖并新增至少一局，配置和权重锁定后才读取 8701–8800 的观察标签。8801–8850 继续预留。

| 第三位排序 | 历史折外三晋级覆盖 | 历史胜步排在负步前 | 观察三晋级覆盖 | 观察胜步排在负步前 |
|---|---:|---:|---:|---:|
| 现行 | 9 局 | 20/44 | 2 局 | 2/5 |
| 新读出 | 8 局 | 15/44 | 3 局 | 5/5 |
| 联合排序 | 7 局 | 14/44 | 2 局 | 4/5 |

历史折外锁定现行规则。两个试用均无新增覆盖。新读出在 8246 用另一个可解坐标 20 替换当前的 16，保住该局；在 8552 将唯一可解的 29 排到第 6，丢失覆盖。联合排序丢失 8246、8552 两局。观察复核中，新读出把 8729 的可解坐标 26 从第 4 升到第 1，联合排序升到第 2。8762 和 8786 的胜步仍在固定的两个晋级位，所有配置都保有候选覆盖。这里比较的是晋级覆盖和定额标签，候选进入终选后的可解性另需实跑。 [逐局分数、排名与覆盖](../reports/narrow_window_third_promotion_readout_8101_8800/comparison.json)

两次报告和权重逐字节一致。独立核验重拟合四折及完整历史权重，在读取观察标签前锁定相同配置，复算 199 局历史排序和 38 局观察排序，并核对编码器保持冻结。665 项单元测试通过。 [独立核验](../reports/narrow_window_third_promotion_readout_8101_8800/verification.json)

本轮集中维护复跑 910 节点晋级标签、历史扩充和第三位四折对照的三个核验入口，校验 37 个不同文件引用，清理逐字节一致的三份复跑报告、三份标签、一份权重和 21 条胜路副本，并同步项目文档。

~~~powershell
$proof = 'reports/narrow_window_promotion_expansion_8101_8800/verification.json'
$primary = 'reports/narrow_window_third_promotion_readout_8101_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.train_narrow_window_third_promotion --verification $proof --output-dir $copy
python -B -m benchmarks.train_narrow_window_third_promotion --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 120 节点终选的全历史实跑

在 8101–8700 的 199 个历史首轮暂停上强制实跑模型分支。沿用最右空闲格八候选、现行 20 节点晋级、锁定的 40 节点读出与 120 节点冻结估值。联合排名决定续搜哪条队列。首轮上限 3,750，整局上限 5,000，终选队列累计上限 910。对有未晋级胜步且原三晋级均未解的四局，逐局保持前两位并用带标签的胜步替换第三位。8701–8800 保留为观察复核，8801–8850 继续预留。

原三晋级名单覆盖 9 局，实际解出 8246、8409、8623，累计展开 697,771 个节点。8250、8449、8471、8494、8552、8672 的名单内已有胜步，均在终选漏选。现行仅靠第三位覆盖胜步的两局中，8246 选中坐标 16 并解出；8552 的坐标 29 在联合终选排第 2。

| 替换发牌 | 第三位的可解坐标 | 联合终选名次 | 40 节点名次 | 120 节点名次 |
|---:|---:|---:|---:|---:|
| 8122 | 30 | 2 | 2 | 1 |
| 8313 | 27 | 3 | 3 | 2 |
| 8592 | 27 | 3 | 3 | 1 |
| 8661 | 25 | 3 | 3 | 1 |

四次第三位替换都为终选名单补入可解首步，联合排序均未选中这些首步。单档评分提供互补线索。120 节点冻结评分把这四个胜步中的三个排在首位；40 节点读出把原名单中的 8449、8494 的胜步排在首位。下次实跑可在不改变探测预算的前提下直接核对这些排序变化。 [199 局逐局实跑与替换结果](../reports/narrow_window_historical_finalists_8101_8700/comparison.json)

独立核验重跑 199 个原晋级配置与 4 个替换配置，精确复放 3 条胜路。两次报告和胜路逐字节一致。665 项单元测试通过。 [独立核验](../reports/narrow_window_historical_finalists_8101_8700/verification.json)

~~~powershell
$proof = 'reports/narrow_window_third_promotion_readout_8101_8800/verification.json'
$primary = 'reports/narrow_window_historical_finalists_8101_8700'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_historical_third_slot_finalists --verification $proof --output-dir $copy
python -B -m benchmarks.compare_historical_third_slot_finalists --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 固定 120 节点探测的单档终选对照

沿用 8101–8700 已验收的 199 组历史原晋级和四组带标签替换。固定最右空闲格八候选、20 节点首档、三条队列均探测到 120 节点、终选累计上限 910，以及 3,750 节点首轮和 5,000 节点总预算。两组分别只用锁定的 40 节点读出和 120 节点冻结评分选终选队列，联合排序使用已核验的实跑结果。历史原晋级名单须保住全部胜局并新增至少一局，才锁定配置并实跑 8701–8800 的观察复核。

| 终选评分 | 199 组原晋级实际解出 | 相对联合新增 | 相对联合失去 | 累计展开 |
|---|---:|---|---|---:|
| 联合排序 | 3 | 无 | 无 | 697,771 |
| 40 节点读出 | 5 | 8449、8494 | 无 | 696,260 |
| 120 节点冻结 | 4 | 8471、8552、8672 | 8409、8623 | 698,462 |

历史结果锁定 40 节点单档。120 节点单档也解出了第三位替换后的 8122、8592、8661，这三条胜路来自带标签的强制替换。

锁定的 40 节点单档在观察段 38 组原晋级上仍解出 8762 的坐标 21 和 8786 的坐标 24，累计展开 130,073 个节点，较联合排序多 1,476。结合归档原队列结果，按现行分流复算，百局仍各解出 67 局。8729 的坐标 26 替换进第三位后，联合终选可解。40 节点单档选择坐标 22，实跑未解。常规晋级名单的历史增益和观察保留支持启用独立对照，替换结果留作诊断。 [历史和观察实跑](../reports/narrow_window_single_score_finalists_8101_8800/comparison.json) · [历史锁定记录](../reports/narrow_window_single_score_finalists_8101_8800/selection.json)

两次报告、锁定记录和 14 条胜路逐字节一致。独立核验重跑 406 个历史配置，重现相同锁定记录，再重跑 44 个观察配置并精确复放胜路。665 项单元测试通过。8801–8850 在本次对照中继续预留。 [核验记录](../reports/narrow_window_single_score_finalists_8101_8800/verification.json)

~~~powershell
$history = 'reports/narrow_window_historical_finalists_8101_8700/verification.json'
$review = 'reports/narrow_window_later_finalist_probes_8701_8800/verification.json'
$primary = 'reports/narrow_window_single_score_finalists_8101_8800'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_single_score_finalists --history-verification $history --review-verification $review --output-dir $copy
python -B -m benchmarks.compare_single_score_finalists --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 40 节点单档终选的首次独立 50 局

从历史锁定记录核对 40 节点单档与联合排序后，首次启用 8801–8850。两组从初始牌面运行同一 3,750 节点首轮、5,000 节点总预算和 2,500 次展开的分流窗口。模型分支沿用最右空闲格八候选、20 节点三晋级、120 节点探测和 910 节点终选上限。按发牌核对与 5,050 个历史观察发牌、固定检查点及两份实际读出的 73 局和 123 局拟合集隔离。8851–8900 继续预留。

| 终选方式 | 50 局解出 | 累计展开 | 首轮路线 | 原队列续搜 | 模型分支 |
|---|---:|---:|---:|---:|---:|
| 联合排序 | 35 | 78,802 | 33 | 9 | 8 |
| 40 节点单档 | 36 | 78,266 | 33 | 9 | 8 |

两组逐局分流一致。四局改变终选，8826、8835、8843 两组均未解。8830 的两组晋级名单同为 21、35、13，联合排序选中坐标 21 后未解，40 节点单档选中 13，累计生成 837 个节点解出，胜路 98 步。单档保住联合排序的全部胜局，多解一局，累计少展开 536 个节点。固定的两套评分达到启用下一批复测的条件。 [首批逐局对照](../reports/narrow_window_single_score_holdout_8801_8850/comparison.json) · [8830 胜路](../reports/narrow_window_single_score_holdout_8801_8850/traces/seed_008830/score_40.json)

两次报告及 36 条胜路逐字节一致。独立核验重跑 100 个配置和 16 次模型分支，精确复放全部胜路。665 项单元测试通过。 [独立核验](../reports/narrow_window_single_score_holdout_8801_8850/verification.json)

集中维护复跑全历史终选、单档终选和独立 50 局的三个核验入口，校验 67 个不同文件引用，清理逐字节一致的三份复跑报告、一份锁定记录和 53 条胜路副本，并同步项目文档。

~~~powershell
$proof = 'reports/narrow_window_single_score_finalists_8101_8800/verification.json'
$primary = 'reports/narrow_window_single_score_holdout_8801_8850'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_single_score_finalist_holdout --verification $proof --output-dir $copy
python -B -m benchmarks.compare_single_score_finalist_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 40 节点单档终选的第二批独立 50 局与百局配对

沿用首批冻结的 40 节点单档和联合排序，首次启用 8851–8900。固定 3,750 节点首轮、5,000 节点总预算、2,500 次展开分流窗口、最右空闲格八候选、20 节点三晋级、120 节点探测和 910 节点终选上限。搜索前按发牌核对与前 5,100 局历史观察、冻结检查点和读出拟合数据的隔离。8901–8950 继续预留。

| 发牌 | 联合解出 | 单档解出 | 联合累计展开 | 单档累计展开 | 单档独有胜局 | 联合独有胜局 |
|---|---:|---:|---:|---:|---|---|
| 8801–8850 | 35 | 36 | 78,802 | 78,266 | 8830 | 无 |
| 8851–8900 | 40 | 39 | 66,959 | 67,076 | 无 | 8863 |
| 合计 | 75 | 75 | 145,761 | 145,342 | 8830 | 8863 |

第二批逐局分流一致，39 局走首轮路线，6 局续搜原队列，5 局进入模型分支。8863、8877、8898 改变终选。8863 共晋级 24、4、32，联合排序选中坐标 32，在 910 节点上限内生成 829 个节点并走出 101 步胜路。单档选坐标 4，未解。其余两个改终选发牌均未解。 [第二批实跑和百局配对](../reports/narrow_window_single_score_holdout_8851_8900/comparison.json) · [8863 胜路](../reports/narrow_window_single_score_holdout_8851_8900/traces/seed_008863/joint.json)

两批合计 13 局进入模型分支，7 局改变终选。单档合计少展开 419 个节点，因丢失 8863 且胜局数相同，未达到保住基线并新增胜局的采用条件。

第二批两次报告和 40 条胜路逐字节一致。独立核验重跑第二批 100 个配置和 10 次模型分支，并精确复放 40 条胜路。核对首批归档后按发牌重算百局结果。665 项单元测试通过。 [独立核验](../reports/narrow_window_single_score_holdout_8851_8900/verification.json)

~~~powershell
$proof = 'reports/narrow_window_single_score_holdout_8801_8850/verification.json'
$primary = 'reports/narrow_window_single_score_holdout_8851_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_single_score_finalist_replication --verification $proof --output-dir $copy
python -B -m benchmarks.compare_single_score_finalist_replication --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 独立百局的入围坐标定额回查

在 8801–8900 的 13 个已观察模型分支上，从每个实际入围首步独立搜索，共 104 个坐标。910 节点是原终选续搜时的单队列累计上限，包含该队列已执行的探测。1,250 节点只用于诊断，可把整份模型分支预算给一条队列，实际策略还需为其它候选探测付费。扫描覆盖已入围坐标。8901–8950 继续预留。

| 发牌 | 910 内可解坐标及最低上限 | 实际三晋级 | 联合终选 | 40 节点单档终选 |
|---|---|---|---|---|
| 8812 | 27（812）、31（819） | 22、12、26 | 26，未解 | 26，未解 |
| 8830 | 13（838） | 21、35、13 | 21，未解 | 13，解出 |
| 8840 | 20（794）、28（721）、16（570） | 33、12、16 | 12，未解 | 12，未解 |
| 8843 | 19（868）、23（851） | 1、10、5 | 10，未解 | 5，未解 |
| 8863 | 32（830） | 24、4、32 | 32，解出 | 4，未解 |

8812 和 8843 在晋级时漏掉全部胜步。8840 已晋级的坐标 16 只需 570 个节点，两种终选都选择坐标 12。8830 和 8863 在整个入围名单内各有一条 910 节点能解出的队列，且都已晋级。1,250 节点仅在 8863 补出三个未晋级坐标 16、28、20，最低上限分别为 1,030、1,058、1,089。其余 8 个模型分支在两种上限内均无可解的入围坐标。 [逐坐标报告](../reports/narrow_window_single_score_successors_8801_8900/successors.json)

两次独立生成的报告和 12 条胜路逐字节一致。核验重跑 26 个原模型分支配置和 208 个定额搜索，对 12 个胜步同时检查最低上限与少一节点时的失败，并精确复放胜路。665 项单元测试通过。 [独立核验](../reports/narrow_window_single_score_successors_8801_8900/verification.json)

~~~powershell
$proof = 'reports/narrow_window_single_score_holdout_8851_8900/verification.json'
$primary = 'reports/narrow_window_single_score_successors_8801_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.analyze_single_score_holdout_successors --verification $proof --output-dir $copy
python -B -m benchmarks.analyze_single_score_holdout_successors --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 终选分差门槛的历史锁定与观察复核

固定最右空闲格八候选、三晋级、40 和 120 节点读出、910 节点续搜及整局 5,000 节点上限。联合排序与 40 节点评分意见不同时，用各自阶段的待续搜候选分数全距归一化。40 节点取单档首选领先联合首选的分差，120 节点取联合首选领先单档首选的分差，负分差与零全距的支持均计为零。40 节点支持占两档支持总和的比例严格超过门槛才改选。意见相同、总支持为零和恰好等于门槛时均沿用联合排序。

在 8101–8700 的 199 个历史暂停上，复用已独立核验的两个终选实跑结果，由门槛决定采用哪条队列。门槛候选预设为 1/3、1/2、2/3、3/4、4/5。历史采用条件为保住联合排序的所有胜局并至少新增一局。只有 1/3 达标，历史改变 42 局终选，解出 5 局，新增 8449、8494，累计少展开 2,129 个节点。无门槛的 40 节点单档解出相同 5 局，改变 79 局终选。 [逐局对照](../reports/narrow_window_guarded_finalists_8101_8900/comparison.json) · [历史锁定记录](../reports/narrow_window_guarded_finalists_8101_8900/selection.json)

| 发牌范围 | 覆盖范围 | 联合解出 | 门槛解出 | 门槛新增 | 门槛丢失 |
|---|---|---:|---:|---|---|
| 8101–8700 | 199 组历史原晋级 | 3 | 5 | 8449、8494 | 无 |
| 8701–8800 | 38 组观察原晋级 | 2 | 2 | 无 | 无 |
| 8801–8900 | 100 局已观察发牌，按实际分流 | 75 | 75 | 8830 | 8863 |

8701–8800 改变 10 局终选，保住 8762、8786，复用既有原队列结果时两组仍为 67 局。8801–8900 改变 5 局终选，累计少展开 285 个节点。8830 的 40 节点支持占比约为 0.452，8863 约为 0.740。门槛须低于前者才会改选 8830，须达到后者才会保住 8863，单个这类门槛无法同时解出两局。候选未达到启用 8901–8950 的条件。

两次报告和历史锁定记录逐字节一致。独立核验在打开观察结果前复算相同门槛，再使用实时终选回调复跑 199 个历史暂停、38 个观察暂停和 100 个实际分流配置，精确复放 82 条胜路。665 项单元测试通过。 [独立核验](../reports/narrow_window_guarded_finalists_8101_8900/verification.json)

集中维护复跑第二批单档对照与百局配对、入围坐标定额回查和本次门槛对照的三个核验入口，校验 63 个不同文件引用。清理三份复跑报告、一份锁定记录及 52 条胜路副本，逐文件核对与归档字节一致，并同步 README、实验记录和交接文档。

~~~powershell
$history = 'reports/narrow_window_single_score_finalists_8101_8800/verification.json'
$pooled = 'reports/narrow_window_single_score_holdout_8851_8900/verification.json'
$primary = 'reports/narrow_window_guarded_finalists_8101_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_guarded_finalist_scores --history-verification $history --pooled-verification $pooled --output-dir $copy
python -B -m benchmarks.compare_guarded_finalist_scores --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 固定冻结首名后重选两条晋级伙伴

固定八个代表坐标、20 节点探测、冻结评分首名、三晋级、120 节点终选探测和 910 节点队列续搜上限。其余两个晋级位对照四条规则。分别提名时依次由两个读出挑选尚未提名的首位候选。名次融合按两档的较差名次或名次和取前两名，同分先用学习读出名次，再用原入围顺序。历史覆盖要求每个原覆盖发牌至少仍有一步能在 910 节点内解出，并且至少新增一局，达标的规则才实跑固定的联合终选。

| 晋级伙伴规则 | 历史 199 个暂停的覆盖局数 | 新增覆盖 | 失去覆盖 | 改变晋级名单或顺序 |
|---|---:|---|---|---:|
| 两条均由学习读出提名 | 9 | 无 | 无 | 0 |
| 学习提名后冻结提名 | 10 | 8122、8592 | 8552 | 164 |
| 冻结提名后学习提名 | 10 | 8122、8592 | 8552 | 165 |
| 按两档较差名次 | 7 | 无 | 8250、8552 | 159 |
| 按两档名次和 | 8 | 无 | 8552 | 158 |

四种规则均漏掉 8552 的坐标 29。该坐标在 20 节点冻结评分中排第 8，学习读出排第 2，现行规则将其放在第三晋级位。历史阶段锁定现行晋级，合格的新规则数为 0，因此没有新增终选实跑。 [逐局晋级覆盖](../reports/narrow_window_promotion_partners_8101_8900/comparison.json) · [历史锁定](../reports/narrow_window_promotion_partners_8101_8900/selection.json)

8701–8800 的 38 个观察暂停上，五条规则的覆盖均为 8762、8786。8801–8900 的 13 个已观察模型分支上，现行覆盖 8830、8840、8863，四条新规则均失去 8863。8812 的胜步在两个读出各自的完整名单中最高排第 6。8843 的胜步 23 在冻结评分中排第 3，学习读出排第 7。两局的胜步都未进入任一规则的三晋级。8901–8950 继续预留。

两次报告和锁定记录逐字节一致。独立核验重跑 199 个历史暂停和 51 个观察模型分支对应的 2,000 个 20 节点坐标，重算冻结与学习分数并核对提名顺序。终选标签沿用已核验的 910 节点归档。665 项单元测试通过。 [独立核验](../reports/narrow_window_promotion_partners_8101_8900/verification.json)

~~~powershell
$history = 'reports/narrow_window_historical_finalists_8101_8700/verification.json'
$review = 'reports/narrow_window_later_finalist_probes_8701_8800/verification.json'
$fixed = 'reports/narrow_window_single_score_successors_8801_8900/verification.json'
$primary = 'reports/narrow_window_promotion_partners_8101_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_narrow_window_promotion_partners --history-verification $history --review-verification $review --observed-cap-verification $fixed --output-dir $copy
python -B -m benchmarks.compare_narrow_window_promotion_partners --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 扩大 40 节点探测的等续搜上限对照

固定整局 5,000 节点、3,750 节点首轮、八入围和三终选探测。把现行三晋级队列和按 20 节点冻结评分补入的一条或两条队列先推进到 40 节点。保留仍可续搜的第一条提名，其余两个晋级位由 40 节点学习估值选择。三条晋级队列继续到 120 节点，沿用 40 与 120 节点联合排序。被淘汰队列的探测花费计入总预算，四条与五条方案的单队列续搜累计上限分别为 890、870。两个同上限对照保持现行晋级名单，并从模型分支预算扣留相同的 20 或 40 个节点。910 节点的现行整局实跑用于比较实际得失。

| 方案 | 199 历史暂停覆盖 | 199 历史暂停解出 | 38 较早观察暂停解出 | 13 较晚观察模型分支解出 |
|---|---:|---:|---:|---:|
| 现行名单，910 上限 | 9 | 3 | 2 | 1 |
| 现行名单，890 上限 | 6 | 2 | 0 | 1 |
| 四条探测，890 上限 | 7 | 1 | 0 | 1 |
| 现行名单，870 上限 | 5 | 2 | 0 | 1 |
| 五条探测，870 上限 | 6 | 2 | 0 | 1 |

历史上，现行晋级名单仅降低续搜上限就失去实际胜局 8409。四条与五条探测相对同上限对照，都让 8122 的坐标 30 晋级且均未选中它。两种扩展都在 8623 改选未解坐标 26，原胜步 13 在两档上限内都能解出。五条方案另补回 8672。两种方案均未保住现行 910 节点的全部胜局，历史锁定继续使用现行方案。 [逐局与同预算配对](../reports/narrow_window_wider_40_probes_8101_8900/comparison.json) · [历史锁定](../reports/narrow_window_wider_40_probes_8101_8900/selection.json)

8701–8800 的 8762、8786 在现行名单的 890 上限内也没有可解队列。8801–8900 的五组实跑均只解出模型分支中的 8863；两种扩展方案都将 8840 的坐标 16 淘汰。8812 的两个胜步未入围 40 节点探测。8843 两个胜步在五条方案中均探测到 40 节点，均未进入三终选。8901–8950 继续预留。

两次报告、锁定记录及胜路逐字节一致。独立核验重跑 250 个首轮暂停、1,250 个分支配置以及各自选中的定额队列，并精确复放 17 条胜路。667 项单元测试通过，其中新增两项核对中间探测的预算、淘汰和提前解出。 [独立核验](../reports/narrow_window_wider_40_probes_8101_8900/verification.json)

~~~powershell
$proof = 'reports/narrow_window_promotion_partners_8101_8900/verification.json'
$primary = 'reports/narrow_window_wider_40_probes_8101_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_wider_40_node_probes --promotion-verification $proof --output-dir $copy
python -B -m benchmarks.compare_wider_40_node_probes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 独立百局的双路线回查

在 8801–8900 的 28 个首轮暂停上重现实际路线，并逐局补齐另一条路线。两者共用 3,750 节点首轮和 5,000 节点总预算。原队列沿实际搜索继续到 5,000，模型分支沿用最右空闲格八候选、20 节点三晋级、120 节点探测、40 与 120 节点联合终选及 910 节点续搜上限。72 局在首轮已经解出。8901–8950 继续预留。

| 发牌 | 首轮解出 | 首轮暂停 | 原队列独有胜局 | 模型分支独有胜局 | 两路均未解 | 现行分流总胜局 |
|---|---:|---:|---|---|---:|---:|
| 8801–8850 | 33 | 17 | 8808、8811 | 无 | 15 | 35 |
| 8851–8900 | 39 | 11 | 无 | 8863 | 10 | 40 |
| 合计 | 72 | 28 | 8808、8811 | 8863 | 25 | 75 |

三个暂停胜局各只有一条路线可解，现行窗口均选中可解路线。8808、8811 在首轮暂停时刚达到归堆峰值，均续搜原队列。8863 距首次达到峰值已展开 3,348 个节点，走模型分支并解出。两个晋级失利发牌 8812、8843、两个终选失利发牌 8830、8840，以及八个入围名单内无 910 节点胜步的发牌，原队列续至 5,000 节点同样未解。按每局任一可解路线计，百局观察上限仍为 75。 [逐局双路线](../reports/narrow_window_single_score_routes_8801_8900/comparison.json)

两次报告逐字节相同。独立核验重跑 100 个首轮、56 个双路线配置，核对全部实际分流和原归档胜路。667 项单元测试通过。 [独立核验](../reports/narrow_window_single_score_routes_8801_8900/verification.json)

集中维护复跑双伙伴晋级、扩大 40 节点探测及本次双路线回查的三个核验入口，校验 33 个不同文件引用。清理三份复跑报告、两份锁定记录及 17 条胜路的逐字节一致副本，并同步 README、实验记录和交接文档。

~~~powershell
$proof = 'reports/narrow_window_single_score_successors_8801_8900/verification.json'
$primary = 'reports/narrow_window_single_score_routes_8801_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_single_score_holdout_routes --shortlist-verification $proof --output-dir $copy
python -B -m benchmarks.compare_single_score_holdout_routes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 独立百局双路线未解局的全首步回查

从 8801–8900 的双路线归档取两路均未解的 25 局，逐个实跑 858 个合法首步坐标。同一对称类内的坐标各自起搜，按真实坐标统计入围、代表、晋级和终选。910 节点是现行终选上限，1,250 节点将全部模型分支额度用于一条队列，作为诊断上限。逐局核对原模型终选结果，并将此前已扫描的入围坐标逐个对齐。8901–8950 继续预留。

| 单队列累计上限 | 含胜步发牌 | 获胜坐标 | 获胜对称类 | 本档的首次失利位置 |
|---|---:|---:|---:|---|
| 910 | 4 | 29 | 8 | 21 局无胜步、2 局晋级、2 局终选 |
| 1,250 | 9 | 49 | 18 | 16 局无胜步、1 局同类代表、2 局晋级、6 局终选 |

两档的获胜对称类均已在现行八候选内有代表。910 节点下，8812、8843 的胜步漏在晋级，8830、8840 的胜步漏在终选。仅提高上限时，25 局现行终选坐标仍全部未解。

1,250 节点新增可解发牌为 8803、8818、8825、8838、8871。8803 的入围坐标 18 将同一张牌放到最右空闲格，只有改放到最左空闲格的坐标 15 解出。8871 有四个入围代表可用同类胜步替换，同时已有坐标 8 入围并晋级，终选取了未解的 32。两个上限下都没有胜步来自未入围的对称类。 [逐坐标定额结果](../reports/narrow_window_failed_openings_8801_8900/successors.json)

两次报告和 49 条不同胜路逐字节一致。独立核验重跑 25 个模型分支及 1,716 个定额配置，并精确复放全部胜路。858 个坐标归入 258 个对称类，扫描与此前已核验的 96 个入围坐标在两档结果和胜路字节上相同。667 项单元测试通过。 [独立核验](../reports/narrow_window_failed_openings_8801_8900/verification.json)

~~~powershell
$proof = 'reports/narrow_window_single_score_routes_8801_8900/verification.json'
$primary = 'reports/narrow_window_failed_openings_8801_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.analyze_single_score_failed_openings --verification $proof --output-dir $copy
python -B -m benchmarks.analyze_single_score_failed_openings --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 较短终选探测与空闲格代表

对 1,250 节点诊断才有胜步的五局，逐坐标实测最低累计上限和少一节点时的失败。整局 5,000 节点扣除首轮和其它七个 20 节点首档后，任一队列的累计预算至多为 1,110。最低上限如下。

| 发牌 | 最低累计上限 | 达到最低的首步示例 |
|---|---:|---:|
| 8803 | 1,007 | 15 |
| 8818 | 1,203 | 31 |
| 8825 | 1,225 | 15 |
| 8838 | 1,243 | 6 |
| 8871 | 1,139 | 17 |

固定 3,750 节点首轮、八个入围对称类、20 节点首档、现行三晋级规则和 5,000 节点整局预算。四个对照组合将最左或最右空闲格作为同类代表，分别做 40 或 60 节点终选探测。40 节点组合由锁定的 40 节点学习读出选队列，60 节点组合由 40 节点学习读出与 60 节点冻结评分联合选择。终选队列的累计上限分别为 1,070 和 1,030。基线沿用最右代表与 120 节点联合终选，累计上限为 910。只用 8101–8700 的 199 个历史暂停选择方案，再复核 8701–8800 的 38 个观察暂停和 8801–8900 的 28 个观察暂停。8901–8950 继续预留。

| 空闲格代表与终选探测 | 199 个历史暂停的模型胜局 | 38 个较早观察暂停的模型胜局 | 28 个较晚观察暂停的模型胜局 | 较晚观察百局按现行分流 |
|---|---:|---:|---:|---:|
| 最右，120 | 3 | 2 | 1 | 75 |
| 最右，40 | 15 | 2 | 1 | 75 |
| 最左，40 | 18 | 2 | 1 | 75 |
| 最右，60 | 13 | 2 | 1 | 75 |
| 最左，60 | 13 | 2 | 2 | 75 |

最左 40 节点方案保住历史基线三局并新增十五局，按历史结果锁定。四个短探测组合在较早观察组均保住 8762、8786，在较晚观察组均补回 8830、丢掉 8863。最右短探测保留了 8863 的胜步坐标 32，但两档都选了 4；最左方案换掉了坐标 32。锁定方案未达到保持较晚观察胜局并至少新增一局的条件。 [逐局对照](../reports/narrow_window_short_probe_representatives_8101_8900/comparison.json) · [历史锁定](../reports/narrow_window_short_probe_representatives_8101_8900/selection.json)

8803 的坐标 15 是 20 个新增胜步中唯一能落在 1,110 节点边界内的坐标。最左 40 和 60 两档都让 15 入围并晋级。40 节点方案改选未解坐标 32，60 节点方案选中 15 并在实际 1,030 节点上限内解出。8803 在现行窗口走原队列，所以这个模型分支胜局未计入按实际分流汇总的百局结果。 [8803 的等整局预算胜路](../reports/narrow_window_short_probe_representatives_8101_8900/traces/seed_008803/left_60.json)

两次报告、历史锁定记录和 78 条胜路逐字节一致。独立核验重跑 265 个首轮暂停、1,325 个分支配置，重新验证 20 个最低上限及各自少一节点时的失败，并精确复放胜路。667 项单元测试通过。 [独立核验](../reports/narrow_window_short_probe_representatives_8101_8900/verification.json)

~~~powershell
$promotion = 'reports/narrow_window_promotion_partners_8101_8900/verification.json'
$scan = 'reports/narrow_window_failed_openings_8801_8900/verification.json'
$primary = 'reports/narrow_window_short_probe_representatives_8101_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_short_probe_representatives --promotion-verification $promotion --scan-verification $scan --output-dir $copy
python -B -m benchmarks.compare_short_probe_representatives --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 同一 40 节点暂停的冻结与学习终选评分

固定最右空闲格代表、八个入围坐标、20 节点首档、现行三晋级和整局 5,000 节点。三种对照都把晋级队列推进到 40 节点，在同一组暂停牌面上同时计算冻结状态价值和锁定的 40 节点学习读出。分别用学习单档、冻结单档和两档联合名次选终选队列。联合名次按较差名次排序，并列先看学习名次，再按原入围顺序。三组的续搜累计上限同为 1,070 节点，归档的现行 120 节点方案为基线。用 8101–8700 的 199 个历史暂停锁定达到胜局门槛的方案，8701–8900 保留为观察复核，8901–8950 预留。

| 终选方法 | 历史 199 个模型分支解出 | 较早观察 38 个模型分支解出 | 较晚观察百局按现行分流解出 |
|---|---:|---:|---:|
| 现行 120 节点联合排序 | 3 | 2 | 75 |
| 40 节点学习单档 | 15 | 2 | 75 |
| 40 节点冻结单档 | 11 | 3 | 76 |
| 40 节点联合名次 | 16 | 3 | 76 |

三个 40 节点方案都保住历史基线胜局。联合排名新增 13 局，在历史比较中锁定。8701–8800 复核中，冻结单档和联合排名都保住 8762、8786，并在强制模型分支时补回 8735。8735 按实际分流续搜原队列，观察汇总的胜局集合与基线相同。 [逐局结果](../reports/narrow_window_same_pause_scores_8101_8900/comparison.json) · [历史锁定](../reports/narrow_window_same_pause_scores_8101_8900/selection.json)

8801–8900 的联合排名由坐标 13 解出 8830，由坐标 32 保住 8863。8830 的两个读出均把坐标 13 排首位；8863 的学习读出首选未解坐标 4，冻结读出将可解坐标 32 排首位，联合排名也选 32。按原分流新增 8830，并保住全部原胜局。冻结单档在观察百局取得相同的胜局集合，候选仍按历史锁定记录采用联合排名。 [8830 胜路](../reports/narrow_window_same_pause_scores_8101_8900/traces/seed_008830/joint_40.json) · [8863 胜路](../reports/narrow_window_same_pause_scores_8101_8900/traces/seed_008863/joint_40.json)

两次报告、锁定记录和 55 条胜路逐字节一致。独立核验复跑 265 个首轮暂停和 795 个 40 节点配置，验证对照的入围名单、晋级队列和原始分数一致，并精确复放胜路。667 项单元测试通过。 [独立核验](../reports/narrow_window_same_pause_scores_8101_8900/verification.json)

集中维护复跑全首步双预算回查、短探测代表组合和同档双评分的三个核验入口，校验 195 个不同文件引用。清理三份复跑报告、两份锁定记录和 182 条与归档逐字节一致的胜路副本，并同步 README、实验记录及交接文档。

~~~powershell
$proof = 'reports/narrow_window_short_probe_representatives_8101_8900/verification.json'
$primary = 'reports/narrow_window_same_pause_scores_8101_8900'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_same_pause_finalist_scores --verification $proof --output-dir $copy
python -B -m benchmarks.compare_same_pause_finalist_scores --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 同档 40 节点联合排名的首次独立 50 局

首次启用 8901–8950，固定历史锁定的同档 40 节点联合排名与现行 120 节点联合排序。搜索前核对发牌与 5,150 个历史发牌、冻结模型训练集和两份固定读出的拟合发牌隔离。两组都按现行 2,500 次展开窗口分流，使用 3,750 节点首轮、整局 5,000 节点、最右空闲格八候选及 20 节点三晋级。候选在同一批 40 节点暂停牌面上合并冻结和学习名次，终选上限为 1,070 节点；现行 120 节点方案的上限为 910。继续验证的条件为保住基线的全部胜局并至少多解一局。8951–9000 预留。

| 终选方法 | 解出局数 | 累计实际展开 | 独有胜局 |
|---|---:|---:|---|
| 现行 120 节点联合排序 | 36 | 83,292 | 8932 |
| 40 节点联合排名 | 35 | 84,348 | 无 |

两组逐局分流相同，首轮结束 33 局、续搜原队列 6 局、走模型分支 11 局。六局改变终选，其中只有 8932 的胜负不同。8932 的三条晋级队列都是 13、18、4。两个 40 节点评分都将坐标 18 排首位，1,070 节点内未解。120 节点冻结估值将坐标 4 排首位，现行联合排序选中它，在 910 节点上限内生成 743 个节点并走完 84 步胜路。候选未补回其他发牌，未达到启用第二批的条件。 [逐局对照](../reports/narrow_window_same_pause_score_holdout_8901_8950/comparison.json) · [8932 胜路](../reports/narrow_window_same_pause_score_holdout_8901_8950/traces/seed_008932/joint.json)

两次报告和 36 条胜路逐字节一致。独立核验复跑 100 个路线配置、22 次模型分支，逐条复放全部胜路。独立对照复用的候选评分入口也重现了此前 28 个观察模型分支的原始分数、探测记录和结果。667 项单元测试通过。 [独立核验](../reports/narrow_window_same_pause_score_holdout_8901_8950/verification.json)

~~~powershell
$proof = 'reports/narrow_window_same_pause_scores_8101_8900/verification.json'
$primary = 'reports/narrow_window_same_pause_score_holdout_8901_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_same_pause_score_holdout --verification $proof --output-dir $copy
python -B -m benchmarks.compare_same_pause_score_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 首次独立 50 局的入围首步定额回查

对 8901–8950 的 11 个模型分支，逐一实跑当时入围的 88 个首步坐标，分别给出 910 和 1,070 节点累计上限。两档对应独立对照两种终选方案的实际续搜预算。按归档首步逐局重现终选结果，并核对两个上限下是否有已入围胜步漏在晋级或终选。对每个解出的坐标核实最低胜步预算和少一个节点时的失败。8951–9000 继续预留。

两档都只在 8932 找到可解入围首步。坐标 35、26、31、4 的最低预算分别为 712、759、744、744 个节点。原晋级名单为 13、18、4，其中只有坐标 4 在两档内均可解。其余 10 局在两档内均无可解入围首步。把上限从 910 提至 1,070 没有新增任何可解坐标。 [逐坐标回查](../reports/narrow_window_same_pause_score_successors_8901_8950/successors.json) · [坐标 4 的定额胜路](../reports/narrow_window_same_pause_score_successors_8901_8950/traces/seed_008932/move_004_nodes_910.json)

| 8932 的终选评分 | 从高到低的坐标顺序 |
|---|---|
| 40 节点学习读出 | 18、4、13 |
| 40 节点冻结读出 | 18、4、13 |
| 120 节点冻结读出 | 4、13、18 |

两种 40 节点读出均将坐标 18 排到首位，40 节点候选选中它后在 1,070 节点内未解。现行方案利用 120 节点估值的排序变化选中坐标 4，910 节点预算足以解出。独立核验重跑 22 次模型分支、176 个定额配置，重新检查四个最低预算及其少一节点时的失败，并精确复放八条按预算存档的胜路。667 项单元测试通过。 [独立核验](../reports/narrow_window_same_pause_score_successors_8901_8950/verification.json)

~~~powershell
$proof = 'reports/narrow_window_same_pause_score_holdout_8901_8950/verification.json'
$primary = 'reports/narrow_window_same_pause_score_successors_8901_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.analyze_same_pause_score_holdout_successors --verification $proof --output-dir $copy
python -B -m benchmarks.analyze_same_pause_score_holdout_successors --compare-to "$copy/successors.json" --output-dir $primary
~~~

### 40 节点三进二的分段终选

固定最右空闲格代表、八候选、20 节点首档、现行三晋级和整局 5,000 节点。三条队列均探测到 40 节点，沿用冻结与学习读出的同档联合名次，续探排名前两条。分别把这两条队列推进到 80 或 120 节点，再由该节点的冻结状态价值决定续搜哪条，终选累计上限分别为 1,030 和 990。被淘汰队列的探测全部计入预算。先用 8101–8700 的 199 个历史暂停与现行 120 节点联合排序配对，再复核 8701–8950 已观察发牌。8951–9000 继续预留。

| 终选方法 | 历史 199 个模型分支解出 | 较早 38 个观察模型分支解出 | 8801–8900 实际分流解出 | 8901–8950 实际分流解出 |
|---|---:|---:|---:|---:|
| 现行 120 节点联合排序 | 3 | 2 | 75 | 36 |
| 三进二，80 节点冻结终选 | 11 | 1 | 74 | 36 |
| 三进二，120 节点冻结终选 | 7 | 2 | 75 | 36 |

两组分段终选分别新增 9 个和 5 个历史模型胜局，却都丢掉 8623。8623 的胜步 13 在 40 节点联合排名中居首，两组都让它进入后续探测，再由稍后的冻结评分选中未解坐标 22。历史锁定保留现行方案。 [逐局分段终选对照](../reports/narrow_window_staged_finalist_scores_8101_8950/comparison.json) · [历史锁定](../reports/narrow_window_staged_finalist_scores_8101_8950/selection.json)

两组在 8932 都续探 18、4，后档冻结评分改选坐标 4 并解出。8830 的坐标 13 也进入后续探测，两组都改选未解坐标 21。8863 则在 80 节点选中未解坐标 4，在 120 节点选中胜步坐标 32。 [8932 的 80 节点分段胜路](../reports/narrow_window_staged_finalist_scores_8101_8950/traces/seed_008932/staged_80.json)

两次报告、历史锁定记录和 24 条胜路逐字节一致。独立核验重跑 276 个首轮暂停和 552 个分段终选配置，确认两组中间探测与已核验的 40 节点联合排名一致，并精确复放胜路。668 项单元测试通过，其中新增一项核对第二次晋级可以淘汰首档领跑者、后档重新评分及两档预算。 [独立核验](../reports/narrow_window_staged_finalist_scores_8101_8950/verification.json)

集中维护复跑独立 50 局、入围首步预算回查与分段终选的三个核验入口，校验 77 个不同文件引用。清理三份复跑报告、一份锁定记录和 68 条逐字节一致的胜路副本，并同步 README、实验记录及交接文档。

~~~powershell
$proof = 'reports/narrow_window_same_pause_score_successors_8901_8950/verification.json'
$primary = 'reports/narrow_window_staged_finalist_scores_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_staged_finalist_scores --verification $proof --output-dir $copy
python -B -m benchmarks.compare_staged_finalist_scores --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 实际终选预算的分阶段胜负标签

沿用 8101–8700 的 199 个历史暂停与 8701–8950 的三组观察暂停。每局记录原来晋级的三条队列，包括后来在 40 节点筛选中淘汰的队列。归档 40、80、120 节点的暂停牌面、冻结估值和现有学习读出，并实跑 990、1,030、1,070 节点的定额胜负。每个预算和探测深度分别按同一发牌生成有暂停牌面的胜负对。历史四折按发牌隔离，优先均衡有监督对的发牌。观察组分别保存，8951–9000 继续预留。

| 续搜累计上限 | 历史含胜步发牌 | 历史获胜坐标 | 历史同局胜负对 | 三组观察的同局胜负对合计 |
|---|---:|---:|---:|---:|
| 990 | 15 | 15 | 30 | 14 |
| 1,030 | 20 | 22 | 40 | 14 |
| 1,070 | 27 | 29 | 54 | 16 |

历史共 597 个晋级坐标，观察合计 231 个，均保存三个暂停深度。四折各验证 49 至 50 局。三个预算下，每折验证集分别有 6–8、10、12–14 对同局胜负。历史发牌各进入一次验证集，三个观察组均在拟合和验证折之外。

1,070 节点标签下，历史学习读出在 40、80、120 节点分别排对 36、34、28 对，分母均为 54。三个观察组合计 16 对，学习读出分别排对 9、13、10 对。8623 的坐标 13 三档均可解，80 节点冻结评分排末位、学习读出排首位。8830 的坐标 13 也在 80 节点学习读出排首位，在冻结评分排第二。8863 的胜步 32 在 80 节点学习读出排首位、冻结评分排末位。8932 的胜步 4 在 40 节点两档评分中均排第二，80 节点学习读出将它提到首位，120 节点两档都把它排到首位。 [配对统计与四折清单](../reports/narrow_window_staged_finalist_budget_labels_8101_8950/comparison.json) · [历史标签](../reports/narrow_window_staged_finalist_budget_labels_8101_8950/historical_finalist_labels.jsonl)

两次报告、四份标签和 38 条不同胜路逐字节一致。独立核验对 828 个候选分别从首步后牌面重跑三个暂停和三个续搜上限，核对 2,484 个暂停、2,484 个定额结果、每条胜路及四折隔离。668 项单元测试通过。 [独立核验](../reports/narrow_window_staged_finalist_budget_labels_8101_8950/verification.json)

~~~powershell
$proof = 'reports/narrow_window_staged_finalist_scores_8101_8950/verification.json'
$primary = 'reports/narrow_window_staged_finalist_budget_labels_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.build_staged_finalist_budget_labels --verification $proof --output-dir $copy
python -B -m benchmarks.build_staged_finalist_budget_labels --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 按实际续搜预算拟合终选价值

在同一冻结状态编码器上，从原始价值头分别拟合 40、80、120 节点的线性读出，监督来自 1,070、1,030、990 节点的实际终选结果。损失先在同一发牌内平均胜负对，再按发牌等权平均。历史 199 局各只用对应训练折拟合的读出评分。现有学习读出的 73 个训练发牌与历史组重叠，因此它的历史结果作为固定参考。观察 77 局与两个学习读出的训练发牌均隔离。

| 探测 → 续搜节点 | 历史冻结评分排对 | 历史现有学习评分排对 | 历史新读出排对 | 历史冻结评分命中 | 历史现有学习评分命中 | 历史新读出命中 |
|---|---:|---:|---:|---:|---:|---:|
| 40 → 1,070 | 32/54 | 36/54 | 40/54 | 11 | 15 | 16 |
| 80 → 1,030 | 22/40 | 27/40 | 15/40 | 11 | 12 | 7 |
| 120 → 990 | 15/30 | 16/30 | 6/30 | 7 | 7 | 3 |

配对排序比较三条晋级队列。计算终选命中时，80 和 120 节点档沿用现有 40 节点联合评分实际推进的两条队列。40 节点新读出和现有联合评分均命中 16 局，前者丢掉现行方案的 8623。80 节点新读出选回 8623，但丢掉 8246 和 8409。120 节点新读出丢掉 8246 和 8623。三档均未满足保住全部历史模型胜局且至少新增一局的门槛，在观察标签读取前锁定保留现行 120 节点联合终选。 [比较报告](../reports/narrow_window_staged_finalist_readouts_8101_8950/comparison.json) · [历史锁定及全量拟合权重](../reports/narrow_window_staged_finalist_readouts_8101_8950/readouts.json)

三档观察结果用于诊断。8801–8900 中，40、80 节点新读出都补回 8830、丢掉 8863，120 节点档保住 8863，三档按现行分流均解出 75 局。8901–8950 中，仅 80 节点新读出保住 8932，三档分别解出 35、36、35 局。较早观察组中，80 节点档还丢掉 8762。8951–9000 继续预留。

两次拟合的报告与权重逐字节一致。核验另行拟合 12 个折内读出和三个全历史读出，复算 597 个历史折外终选与 231 个观察终选，再通过实际开局分支入口重跑全部 828 个配置，核对晋级、终选坐标、共享预算、搜索计数和完整续搜走法。668 项单元测试通过。 [训练与实跑核验](../reports/narrow_window_staged_finalist_readouts_8101_8950/verification.json)

~~~powershell
$proof = 'reports/narrow_window_staged_finalist_budget_labels_8101_8950/verification.json'
$encoder = 'reports/initial_opening_value_frozen_4401_4450/manifest.json'
$primary = 'reports/narrow_window_staged_finalist_readouts_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.train_staged_finalist_budget_values --verification $proof --encoder-manifest $encoder --output-dir $primary
python -B -m benchmarks.train_staged_finalist_budget_values --verification $proof --encoder-manifest $encoder --output-dir $copy
python -B -m benchmarks.train_staged_finalist_budget_values --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 现行 910 节点的终选回查

固定现行最右空闲格代表、八入围、三晋级、40 与 120 节点的牌面采样及整局 5,000 节点。对 199 个历史暂停和 77 个观察暂停中的 828 个晋级坐标实跑现行的 910 节点上限，复用已核验的暂停牌面训练新的 40、120 节点读出。历史 9 局提供 18 对监督，四折验证各含 6、4、4、4 对。两个头均从冻结估值出发，每局的折外评分都由该局以外的训练发牌拟合。

| 终选方法 | 历史胜负对排对 | 历史终选命中 | 三组观察终选命中合计 |
|---|---:|---:|---:|
| 现行 40 与 120 节点联合排名 | 11/18 | 3 | 4 |
| 120 节点冻结评分 | 11/18 | 4 | 3 |
| 新 40 节点评分与 120 节点冻结评分联合 | 13/18 | 4 | 4 |
| 两个新读出同意时改选 | 11/18 | 3 | 4 |

新 40 节点联合排名补回 8250、8471，丢掉 8246。两个新读出同意才改选的规则改变了 21 局历史终选，胜局集合与现行相同。历史锁定保留现行方案；77 局观察只作复核。观察组有 7 局的晋级名单含胜步，现行命中 4 局。未命中的 8808 由现行分流中的原队列解出，8830、8840 仍是可改进的模型分支。两种候选均保住 8863 与 8932，也均未解出 8830、8840；8951–9000 继续预留。 [比较报告](../reports/narrow_window_current_budget_readouts_8101_8950/comparison.json) · [固定上限逐候选胜负](../reports/narrow_window_current_budget_readouts_8101_8950/outcomes.json)

两次固定搜索与独立续搜核验的定额标签、历史锁定权重、报告和 17 条胜路逐字节一致。核验另通过开局搜索入口重跑现行方案和两种新组合共 828 个分支，核对晋级、终选、预算和续搜结果。668 项测试通过。 [独立核验](../reports/narrow_window_current_budget_readouts_8101_8950/verification.json)

第三个交付后，集中复跑分阶段标签、三档成对读出与本轮核验，校验 71 个不同的文件引用。清理 65 份与正式归档逐字节一致的副本，其中包含 55 条胜路。同步 README、实验记录和项目交接。

~~~powershell
$proof = 'reports/narrow_window_staged_finalist_budget_labels_8101_8950/verification.json'
$encoder = 'reports/initial_opening_value_frozen_4401_4450/manifest.json'
$primary = 'reports/narrow_window_current_budget_readouts_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_current_budget_finalist_readouts --verification $proof --encoder-manifest $encoder --output-dir $primary
python -B -m benchmarks.compare_current_budget_finalist_readouts --verification $proof --encoder-manifest $encoder --output-dir $copy
python -B -m benchmarks.compare_current_budget_finalist_readouts --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 八个入围候选训练的等预算对照

历史组仍为 8101–8700 的 199 个暂停，复用两份已核验归档中的 1,592 条 910 节点定额结果和 597 组晋级队列暂停。补采其余 995 个候选的 40、120 节点牌面。两组训练使用相同冻结编码器、原始价值头、按发牌等权的同局成对损失和相同四个历史折；实际评分范围始终为原三条晋级队列，单队列续搜上限仍为 910。 [补采后的历史训练数据](../reports/narrow_window_expanded_finalist_readouts_8101_8950/additional_pauses.jsonl)

| 历史训练范围 | 具备两档暂停的候选 | 含同局胜负对的发牌 | 同局胜负对 | 联合评分历史折外命中 | 两个新头同意才改选的历史命中 |
|---|---:|---:|---:|---:|---:|
| 三个晋级候选 | 597 | 9 | 18 | 4 | 3 |
| 八个原入围候选 | 1,592 | 13 | 109 | 4 | 2 |

八候选训练的四折分别有 29、26、21、33 对。双方的联合评分在同一历史三候选验证名单上都排对 13/18 对。扩围训练的联合方案保住 8246，并补回 8471、8552；它失去现行的 8623，也未复现三候选训练补回的 8250。两种新组合均未通过保住历史基线胜局且至少新增一局的门槛。 [历史锁定与拟合权重](../reports/narrow_window_expanded_finalist_readouts_8101_8950/readouts.json)

在 77 个观察暂停中，两组训练和两种组合的胜局集合与现行一致。8830 的胜步是坐标 13，扩围联合方案仍选 35。8840 的胜步是坐标 16，两种扩围组合都选 12。8863、8932 均保住；8951–9000 继续预留。 [逐局对照](../reports/narrow_window_expanded_finalist_readouts_8101_8950/comparison.json)

两个完整运行的暂停数据、锁定权重和报告逐字节一致。独立核验从首步后牌面重跑了 995 个定额结果及其 1,990 个探测上限，复算四个历史折，并通过实际开局分支重跑两个扩围组合的 552 个配置。三候选控制组的折外评分和全历史权重也完全复现前版。668 项测试通过。 [核验记录](../reports/narrow_window_expanded_finalist_readouts_8101_8950/verification.json)

~~~powershell
$current = 'reports/narrow_window_current_budget_readouts_8101_8950/verification.json'
$expanded = 'reports/narrow_window_promotion_expansion_8101_8800/verification.json'
$primary = 'reports/narrow_window_expanded_finalist_readouts_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_expanded_finalist_readouts --current-verification $current --expanded-verification $expanded --output-dir $primary
python -B -m benchmarks.compare_expanded_finalist_readouts --current-verification $current --expanded-verification $expanded --output-dir $copy
python -B -m benchmarks.compare_expanded_finalist_readouts --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 两档暂停变化的成对评分

以同一队列 120 节点的冻结估值为起点，用 120 节点编码减去 40 节点编码，学习一个从零初始化、无偏置的线性校正。成对损失按发牌等权。对照为现行 40 与 120 节点联合评分、冻结 120 节点评分，以及从同一冻结价值头起训的单档 120 节点评分。沿用三候选与八候选训练范围及四个历史折，终选只评原三条晋级队列。整局 5,000 节点和单队列累计上限 910 均固定。

| 终选方法 | 三候选训练历史命中 | 八候选训练历史命中 | 八候选训练观察命中 |
|---|---:|---:|---:|
| 现行联合评分 | 3 | 3 | 4 |
| 120 节点冻结估值 | 4 | 4 | 3 |
| 120 节点单档拟合 | 1 | 1 | 3 |
| 校正 120 节点估值 | 1 | 4 | 3 |
| 现行 40 节点评分与校正 120 节点评分联合 | 3 | 4 | 2 |

八候选训练的校正联合排名在历史折外排对 12/18 对，现行为 11/18。它保住 8246、8409、8623，补回 8449 的坐标 5，是唯一通过历史门槛的候选。历史配置和全量权重在观察数据读取前锁定。观察中补回 8830 的坐标 13，仍漏掉 8840，并丢掉 8762、8863、8932。它在 8801–8900 按现行分流仍解出 75 局，在 8901–8950 只解出 35 局，现行解出 36 局。单独使用八候选校正的 120 节点评分可同时补回 8830、8840，但也丢掉了历史 8623。继续采用现行终选，8951–9000 继续预留。 [逐局比较](../reports/narrow_window_finalist_pause_changes_8101_8950/comparison.json) · [历史锁定与权重](../reports/narrow_window_finalist_pause_changes_8101_8950/readouts.json)

两次拟合的报告与权重逐字节一致。独立复拟合两种训练范围的历史折外评分，再通过开局分支入口重跑两个训练范围、两种校正方法共 1,104 个配置，核对实时评分、晋级、终选、预算、搜索计数与续搜路径。668 项测试通过。 [独立核验](../reports/narrow_window_finalist_pause_changes_8101_8950/verification.json)

~~~powershell
$proof = 'reports/narrow_window_expanded_finalist_readouts_8101_8950/verification.json'
$primary = 'reports/narrow_window_finalist_pause_changes_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_finalist_pause_changes --verification $proof --output-dir $primary
python -B -m benchmarks.compare_finalist_pause_changes --verification $proof --output-dir $copy
python -B -m benchmarks.compare_finalist_pause_changes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 评分分歧时的两队列续搜

保持整局 5,000 节点和首轮 3,750 节点。八个队列先探测到 20，其中三个探测到 120，总探测额度为 460，终选剩 790。现行评分与八候选训练的校正评分一致时，首选仍续搜到累计 910。分歧时先运行现行首选，失败才运行校正评分的备选。若为备选预留 `r` 个新增节点，两队列累计上限为 `910 - r` 与 `120 + r`。同时比较校正单档和校正联合两种备选来源。

| 发牌 | 可解队列 | 最小累计上限 | 为保住该胜局对备选新增额度的要求 |
|---|---|---:|---:|
| 8449 | 校正联合备选 5 | 893 | 至少 773 |
| 8762 | 现行首选 21 | 891 | 至多 19 |
| 8830 | 校正备选 13 | 838 | 至少 718 |
| 8840 | 校正单档备选 16 | 570 | 至少 450 |
| 8863 | 现行首选 32 | 830 | 至多 80 |
| 8932 | 现行首选 4 | 744 | 至多 166 |

在 199 个历史和 77 个观察暂停中，对 17 个可解终选坐标核对了最低累计上限和少一节点的失败。固定档比较为备选预留 100、200、350、500、650、750 个新增节点，并在历史穷举全部 789 个整数拆分。唯一实跑通过历史门槛的配置是校正联合评分为备选，预留 773 个新增节点，即首选累计 137、备选累计 893；它保住现行三局并补回 8449。历史锁定只使用历史结果。 [预算、最低上限和选定配置](../reports/narrow_window_finalist_continuation_splits_8101_8950/comparison.json) · [历史锁定](../reports/narrow_window_finalist_continuation_splits_8101_8950/selection.json)

锁定配置在观察中补回 8830，但丢掉 8762、8863、8932。8801–8900 的分流结果仍为 75 局，8901–8950 从 36 局降至 35 局。备选改用单档校正且预留 750 个新增节点时，可补回 8830 和 8840，但丢掉历史 8623 和观察 8863。现行终选继续使用，8951–9000 继续预留。

两次从首步后牌面独立求解的报告和锁定记录逐字节一致。核验经开局搜索入口保留并复用 276 组真实终选队列，核对 2,878 个不同定额结果和 3,864 个逐局配置；对锁定方案的 108 个分歧局再按首选、备选顺序实跑。669 项测试通过，其中新增一项核对暂停时的排名、已用预算和两条队列的独立续搜。 [独立核验](../reports/narrow_window_finalist_continuation_splits_8101_8950/verification.json)

集中维护期间复跑八候选训练、两档暂停变化和本轮两队列续搜的核验，校验 36 个文件引用，清理 7 份与正式归档逐字节一致的复跑副本，并同步 README、实验记录与项目交接。

~~~powershell
$proof = 'reports/narrow_window_finalist_pause_changes_8101_8950/verification.json'
$primary = 'reports/narrow_window_finalist_continuation_splits_8101_8950'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_finalist_continuation_splits --verification $proof --output-dir $primary
python -B -m benchmarks.compare_finalist_continuation_splits --verification $proof --output-dir $copy
python -B -m benchmarks.compare_finalist_continuation_splits --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新增发牌的训练与晋级覆盖

新增 9001–9200 共 200 局作为训练数据，继续预留 8951–9000。现行 3,750 节点首轮解出 138 局，另外 62 局保有续搜队列，分流为 38 局原队列续搜和 24 局模型分支；现行整批共解出 144 局。对所有 62 个暂停都重建原八个入围候选，保存 496 组 40 与 120 节点牌面及 910 节点定额结果。八候选覆盖 8 局、10 个可解坐标，提供 66 个同局胜负对；实际三晋级名单只覆盖 9047、9120 两局，提供 4 个同局胜负对。未晋级的六局为 9004、9029、9050、9141、9148、9180。 [采集报告](../reports/new_finalist_training_labels_9001_9200/comparison.json) · [入围候选标签](../reports/new_finalist_training_labels_9001_9200/shortlist_labels.jsonl)

保持原有四个历史折，把新增暂停的发牌按八候选的胜负对数量分入对应折。两组都用八候选训练，每次拟合都排除两组验证折的发牌。在相同三晋级队列和 910 节点上限下，比较仅用原历史的评分与加入新发牌的评分。训练范围合计从 13 个有配对样本的发牌和 109 对，增至 21 个发牌和 175 对。

| 校正评分 | 原历史折外命中，仅旧训练 | 原历史折外命中，加入新样本 | 新组折外命中，仅旧训练 | 新组折外命中，加入新样本 |
|---|---:|---:|---:|---:|
| 现行 40 节点评分与校正 120 节点评分联合 | 4 | 3 | 0 | 0 |
| 校正 120 节点评分 | 4 | 3 | 1 | 1 |

新训练的校正联合评分在原历史组从排对 12/18 对降至 11/18 对，补回 8552、丢掉 8623，并未复现旧训练补回的 8449。它未通过历史门槛。新组两种训练范围的单档校正都选中 9120 的坐标 8，也都漏掉 9047 的坐标 35。锁定现行方案后，再复核 8701–8950。新训练的联合评分恢复了观察局 8762，仍丢掉 8863 与 8932。 [折外和观察逐局对照](../reports/augmented_finalist_readouts_8101_9200/comparison.json)

采集核验独立重跑 200 个首轮分流、496 个定额标签和 992 次暂停探测，精确复放 10 条胜路。训练核验复拟合四折，重放 800 个开局分支，同时核对旧训练复现上一轮的评分。报告、训练标签及权重的复跑字节一致。669 项测试通过。 [采集核验](../reports/new_finalist_training_labels_9001_9200/verification.json) · [训练核验](../reports/augmented_finalist_readouts_8101_9200/verification.json)

~~~powershell
$proof = 'reports/narrow_window_finalist_continuation_splits_8101_8950/verification.json'
$labels = 'reports/new_finalist_training_labels_9001_9200'
$labelsCopy = "${labels}_reproduction"
$fit = 'reports/augmented_finalist_readouts_8101_9200'
$fitCopy = "${fit}_reproduction"
python -B -m benchmarks.build_new_finalist_training_labels --verification $proof --output-dir $labels
python -B -m benchmarks.build_new_finalist_training_labels --verification $proof --output-dir $labelsCopy
python -B -m benchmarks.build_new_finalist_training_labels --compare-to "$labelsCopy/comparison.json" --output-dir $labels
python -B -m benchmarks.compare_augmented_finalist_readouts --verification "$labels/verification.json" --output-dir $fit
python -B -m benchmarks.compare_augmented_finalist_readouts --verification "$labels/verification.json" --output-dir $fitCopy
python -B -m benchmarks.compare_augmented_finalist_readouts --compare-to "$fitCopy/comparison.json" --output-dir $fit
~~~

### 新增发牌的晋级搭档对照

补采新组 62 个首轮暂停中所有 496 个入围候选的 20 节点牌面、冻结估值和现有学习估值，复用已核验的 910 节点定额结果。原历史 199 个暂停使用已有 20 节点牌面。训练时从每局的成对损失排除受保护的冻结首名，原历史有 11 局、80 对搭档胜负样本，新组有 8 局、56 对。沿用前轮的四个按发牌隔离的验证折。晋级时保留冻结首名，比较现行两个学习搭档、按新成对评分选两个搭档、以及按现有与新评分的联合名次选两个搭档。其余搜索设置相同，仍在三条队列的 40 和 120 节点处联合评分，只续搜最终选中的一条队列，累计上限 910。 [补采牌面](../reports/augmented_promotion_partners_8101_9200/new_promotion_pauses.jsonl)

| 晋级方法 | 原历史含胜步的晋级名单 | 原历史模型分支胜局 | 新组含胜步的晋级名单 | 新组模型分支胜局 |
|---|---:|---:|---:|---:|
| 现行搭档 | 9 | 3 | 2 | 0 |
| 成对评分搭档 | 4 | 3 | 4 | 1 |
| 联合评分搭档 | 7 | 3 | 3 | 1 |

新组六局漏晋级的七个可解坐标，在原学习搭档顺序中排第 3 至第 7。两种新晋级方案都选入并解出 9004 的坐标 35；该局的现行分流走原队列，原队列在 5,000 节点内未解。成对评分还将 9050 的坐标 4 送进终选，终选仍选坐标 12。联合评分在原历史组补回 8672，丢掉 8409，成对评分还丢掉了 8246。两种新方案都未达到历史门槛。 [逐局晋级与终选对照](../reports/augmented_promotion_partners_8101_9200/comparison.json)

锁定现行晋级后复核 77 个观察暂停。两种新方案都在晋级时排除了 8863 的胜步。联合评分保住 8932，成对评分丢掉 8932。8830、8840 的现行晋级胜步仍在两种新名单中，终选依然未解。8951–9000 继续完全预留。 [历史锁定和全量拟合权重](../reports/augmented_promotion_partners_8101_9200/readouts.json)

独立重跑捕获了相同的 496 个 20 节点牌面和四折权重，在开局搜索入口复现 1,014 次晋级与终选，核对晋级队列、固定续搜上限、完整胜负和展开计数。两次运行和独立核验的补采数据、权重记录与比较报告逐字节一致。669 项测试通过。 [核验记录](../reports/augmented_promotion_partners_8101_9200/verification.json)

~~~powershell
$proof = 'reports/augmented_finalist_readouts_8101_9200/verification.json'
$primary = 'reports/augmented_promotion_partners_8101_9200'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_augmented_promotion_partners --verification $proof --output-dir $primary
python -B -m benchmarks.compare_augmented_promotion_partners --verification $proof --output-dir $copy
python -B -m benchmarks.compare_augmented_promotion_partners --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新训练发牌的双路线对照

对 9001–9200 的 62 个首轮暂停补齐实际两条搜索路线。沿用 3,750 节点首轮和 5,000 节点整局上限，复用原有 38 次原队列续搜、现行晋级及两种新搭档的模型分支。原先走模型分支的 24 局从相同首轮暂停继续原队列至 5,000，补回 9005、9154。结合此前结果，原队列共有 8 局可解，现行模型分支没有独有胜局，两种新搭档的折外模型分支均额外解出 9004。逐局选择可解路线的上限为 9 局，现行分流在这 62 局中解出 6 局。 [双路线逐局结果](../reports/new_training_dual_routes_9001_9200/comparison.json)

分流仍按首轮暂停距首次达到归堆峰值的展开次数决定。每折只用该折的训练发牌重拟搭档评分，再以新组训练发牌选择窗口和模型分支策略。四折只用各自训练折的结果保护现行胜局并寻找新增胜局，验证折全程隔离。折外共解出 5 局，现行为 6 局；没有新增胜局，丢掉了 9127。完整新组拟合的 3,027 次窗口在训练数据中补回 9005、9154，放到 8701–8950 的 77 个已观察暂停中没有新增胜局，还丢掉 8786。最终保留现行的 2,500 次窗口和晋级规则，8951–9000 继续预留。 [四折和最终选择](../reports/new_training_dual_routes_9001_9200/selection.json)

9004 距峰值 1,971 次展开，9127 距峰值 2,006 次。按现行窗口定义，窗口至多为 1,971 时，9004 才会改走模型分支；窗口大于 2,006 时，9127 才会留在可解的原队列。单一窗口无法同时作出这两项选择。

独立核验从初始牌面复跑新组 62 局、观察组 77 局的原队列定额结果，并重跑 124 个验证折模型分支。复拟合的四折结果、锁定配置、两条新增原队列胜路均逐字节一致。669 项测试通过。 [核验记录](../reports/new_training_dual_routes_9001_9200/verification.json)

集中维护复跑最近三个交付的四个核验入口，核对 36 个文件引用，清理 21 份与正式归档逐字节一致的复跑副本，其中包括 12 条胜路。同步 README、实验记录和项目交接。

~~~powershell
$proof = 'reports/augmented_promotion_partners_8101_9200/verification.json'
$primary = 'reports/new_training_dual_routes_9001_9200'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_new_training_deal_routes --verification $proof --output-dir $primary
python -B -m benchmarks.compare_new_training_deal_routes --verification $proof --output-dir $copy
python -B -m benchmarks.compare_new_training_deal_routes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 历史与新组两种分流条件

8101–8700 的 199 个首轮暂停复用五个核验归档中的 180 条原队列结果，补跑 19 条原队列至 5,000 节点，补得 8346。50 个旧条目原本记录的是强制模型分支；本轮根据 3,750 节点暂停时的归堆峰值和距峰值展开次数重建现行分流。结合 9001–9200 的 62 个暂停，形成固定预算下的 261 局双路线证据。 [双路线结果与归档出处](../reports/peak_routed_training_deals_8101_9200/comparison.json)

每折只在训练发牌上重拟晋级搭档和分流规则，用同一组验证发牌评估。单窗口统一使用距峰值展开次数，双窗口按峰值归堆张数分组。两族规则都先要求保住训练中的现行胜局，再选新增胜局最多的配置，平局优先选改变路线更少的配置。分流和晋级的训练均排除该折全部验证发牌。

| 折外分流 | 历史 199 局胜数 | 新组 62 局胜数 | 新增胜局 | 丢掉现行胜局 |
|---|---:|---:|---|---|
| 现行 2,500 次窗口 | 26 | 6 | 无 | 无 |
| 单窗口 | 31 | 7 | 8176、8210、8346、8528、8657、9005 | 无 |
| 按归堆峰值分组的双窗口 | 31 | 6 | 8176、8210、8346、8528、8672、9005 | 9127 |

只用距峰值展开次数的方案通过折外历史门槛，全量训练后锁定 3,027 次。双窗口的全量配置是峰值低于 7 张时 2,500 次，达到 7 张时 3,027 次。在 8701–8950 的 77 个观察暂停中，两种全量配置均无新增胜局，并丢掉 8786。8786 峰值 13 张、距峰值 2,938 次，只能走模型分支解出。现行 2,500 次窗口继续使用，8951–9000 保持预留。 [历史配置锁定](../reports/peak_routed_training_deals_8101_9200/selection.json)

在 261 局中，使用现行模型晋级时，有 38 局仅原队列可解、2 局仅模型分支可解。改用折外联合晋级时，这两个数为 39 和 4。按路线胜负监督的下一轮，需要在每个训练折保留这两个方向的证据。

两次报告与锁定记录逐字节一致。独立核验重跑 199 个历史原队列和 783 个折外模型分支，核对复用结果和新胜路的完整走法。669 项测试通过。 [核验记录](../reports/peak_routed_training_deals_8101_9200/verification.json)

~~~powershell
$proof = 'reports/new_training_dual_routes_9001_9200/verification.json'
$primary = 'reports/peak_routed_training_deals_8101_9200'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_peak_routed_training_deals --verification $proof --output-dir $primary
python -B -m benchmarks.compare_peak_routed_training_deals --verification $proof --output-dir $copy
python -B -m benchmarks.compare_peak_routed_training_deals --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 首轮待展开牌面的分流评分

固定现行晋级、3,750 节点首轮和 5,000 节点整局上限，复用实际的原队列及模型分支胜负。对 261 个训练暂停和 77 个观察暂停各采集首轮暂停时队列中最靠前的四个待展开位置。两种线性读出使用相同按发牌隔离的四折，一种只用距归堆峰值展开次数与峰值归堆张数，另一种还使用四个待展开牌面的平均冻结编码。只在两路线胜负不同的发牌上拟合，以路线类别等权的二元损失和 L2 正则训练。各折的改选门槛仅用本折训练数据校准，以保住训练中的现行胜局并争取新增胜局。 [待展开牌面](../reports/queue_state_routes_8101_9200/queue_snapshots.jsonl)

| 相同 261 局的折外分流 | 胜局 | 相对现行新增 | 相对现行丢失 |
|---|---:|---|---|
| 现行窗口 | 32 | 无 | 无 |
| 距峰值单窗口 | 38 | 6 局 | 无 |
| 按峰值分组的双窗口 | 38 | 6 局 | 无 |
| 只用峰值统计的线性读出 | 31 | 无 | 9127 |
| 加待展开牌面的线性读出 | 32 | 8246、8346、9154 | 8256、8574、9127 |

固定现行模型分支后，261 局中有 38 局只有原队列可解，2 局只有模型分支可解。加牌面的原始读出识别出 32/38 局原队列独有胜局及 1/2 局模型独有胜局。只用统计的原始读出分别识别 29/38 和 2/2 局。两种读出都未通过历史改选门槛，观察前锁定现行分流。观察中全量拟合的覆盖规则保住了 8786；牌面原始评分仍偏向原队列，是它的分值未达改选门槛而保留了现行路线。两种只用峰值统计的窗口在观察均丢掉 8786。8951–9000 继续预留。 [折外与观察对照](../reports/queue_state_routes_8101_9200/comparison.json) · [权重和锁定配置](../reports/queue_state_routes_8101_9200/readouts.json)

独立核验使用完整队列的前缀重采 338 个首轮暂停中的 1,352 个待展开位置，再复拟合四折，并实跑 208 个改走另一条路线的配置。同局同路线只重跑一次。权重、暂停牌面和报告逐字节一致。669 项测试通过。 [核验记录](../reports/queue_state_routes_8101_9200/verification.json)

~~~powershell
$proof = 'reports/peak_routed_training_deals_8101_9200/verification.json'
$primary = 'reports/queue_state_routes_8101_9200'
$copy = "${primary}_reproduction"
python -B -m benchmarks.compare_queue_state_routes --verification $proof --output-dir $primary
python -B -m benchmarks.compare_queue_state_routes --verification $proof --output-dir $copy
python -B -m benchmarks.compare_queue_state_routes --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 增补分流训练的发牌对照

将 9201–9500 的 300 局用于分流训练，保持 8951–9000 预留。冻结首轮 3,750 节点上限、总上限 5,000 节点和现行三晋级模型分支。首轮解出 211 局，89 局暂停。对每个暂停保存队首四个待展开牌面，并实跑原队列续搜和模型分支。原队列独有 11 个胜局，模型分支独有 9383 和 9461。现行窗口选中 10 个胜局，两条路线合计覆盖 13 个。 [双路线标签](../reports/additional_route_training_9201_9500/comparison.json) · [待展开牌面](../reports/additional_route_training_9201_9500/queue_snapshots.jsonl)

沿用原来 261 个暂停的四折，将新增暂停按独赢路线分组，组内按 seed 轮流排入四个验证折。每折比较只用原训练组与同时加入新训练组的读出，两种读出预测同一组留出发牌。统计输入为距峰值的展开次数和峰值归堆张数，队列输入再加入四个待展开牌面的平均冻结编码。分类正则及改选门槛的拟合方式沿用上轮。历史锁定后复核 8701–8950 中 77 个已观察的首轮暂停。 [训练前后对照](../reports/augmented_queue_routes_8101_9500/comparison.json) · [权重和锁定配置](../reports/augmented_queue_routes_8101_9500/readouts.json)

| 折外分流 | 历史 199 个暂停 | 9001–9200 的 62 个暂停 | 9201–9500 的 89 个暂停 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 现行窗口 | 26 | 6 | 10 | 42 |
| 统计评分，增补前 | 26 | 5 | 10 | 41 |
| 统计评分，增补后 | 26 | 5 | 10 | 41 |
| 队列评分，增补前 | 26 | 6 | 10 | 42 |
| 队列评分，增补后 | 27 | 6 | 10 | 43 |

增补后的队列评分补回 8246、8346、9005，丢掉现行的 8574、9127。新增批次中，两种评分均未补回模型独赢的 9383、9461。队列原始评分在 9461 已偏向模型，分值未达到折内拟合的改选门槛。两种读出均未通过历史门槛，复核观察组前锁定现行窗口。两个读出在观察的 77 个暂停中都保留现行 9 局胜局。8786 的队列原始评分由 +0.555 变为 −0.711，增补后偏向可解的模型路线。8951–9000 继续预留。

采集核验独立重跑 300 个首轮、178 个定额路线，重采 356 个待展开牌面，并复放 13 条胜路。拟合核验重算四折的 700 份增补前后预测，逐局实跑核对 71 项改选，同局同路线只重跑一次。669 项测试通过。 [采集核验](../reports/additional_route_training_9201_9500/verification.json) · [拟合核验](../reports/augmented_queue_routes_8101_9500/verification.json)

集中维护复跑最近三个交付的四个核验入口。峰值分流报告中复用的 9004、9005、9154 胜路引用已改为相对各自引用报告的路径，并更新后续归档的文件摘要。校验 75 个不同的文件引用，清理 24 份与正式归档逐字节一致的复跑副本，其中包括 14 条胜路。同步 README、实验记录和项目交接。

~~~powershell
$queueProof = 'reports/queue_state_routes_8101_9200/verification.json'
$labels = 'reports/additional_route_training_9201_9500'
$labelCopy = 'reports/additional_route_training_9201_9500_reproduction'
$study = 'reports/augmented_queue_routes_8101_9500'
$studyCopy = 'reports/augmented_queue_routes_8101_9500_reproduction'
python -B -m benchmarks.build_additional_route_training --verification $queueProof --output-dir $labelCopy
python -B -m benchmarks.build_additional_route_training --compare-to "$labelCopy/comparison.json" --output-dir $labels
python -B -m benchmarks.compare_augmented_queue_routes --verification "$labels/verification.json" --output-dir $studyCopy
python -B -m benchmarks.compare_augmented_queue_routes --compare-to "$studyCopy/comparison.json" --output-dir $study
~~~

### 分流独赢局的临界节点上限

从训练组 350 个首轮暂停中选取两条路线只有一条能解的 53 局。49 局由原队列解出，4 局由现行模型分支解出。固定 3,750 节点首轮与现行三晋级模型，原队列从首轮暂停续搜，模型分支从终选队列累计 120 节点处续搜。每次只提高一个保留节点，直至第一次解出。模型分支额外计入其他探测队列的 340 节点，并实跑临界上限及其前一档的完整三晋级流程。观察组仅核对 seed 隔离，8951–9000 继续预留。 [逐局上限、分配区间与胜路](../reports/augmented_route_limits_8101_9500/comparison.json)

| seed | 唯一可解路线 | 所选队列最小累计上限 | 首轮后该路线至少需要 | 另一条路线最多可用 |
| --- | --- | ---: | ---: | ---: |
| 8574 | 原队列 | 4,916 | 1,166 | 84 |
| 9376 | 原队列 | 4,998 | 1,248 | 2 |
| 8246 | 模型分支 | 863 | 1,203 | 47 |
| 8623 | 模型分支 | 855 | 1,195 | 55 |
| 9383 | 模型分支 | 778 | 1,118 | 132 |
| 9461 | 模型分支 | 849 | 1,189 | 61 |

统一分配要保住现行的 41 个独赢局，原队列至少须留 1,166 节点。即使只补回模型成本最低的 9383，模型也至少需要 1,118 节点，整局上限须达 6,034。覆盖全部 53 条已测胜路须达 6,201，比现行多 1,201 节点。若按发牌决定后续预算，先对原队列追加至多 47 节点可保留全部四条模型胜路所需的节点；选回原队列时可直接继续使用同一队列。

两次测量的对照和 53 条胜路逐字节一致。独立核验重新扫描每条路线，核对 28,222 个未解上限、212 个独立定额结果和 8 个完整模型临界配置，并复放 53 条胜路。669 项测试通过。 [独立核验](../reports/augmented_route_limits_8101_9500/verification.json)

~~~powershell
$source = 'reports/augmented_queue_routes_8101_9500/verification.json'
$primary = 'reports/augmented_route_limits_8101_9500'
$copy = 'reports/augmented_route_limits_8101_9500_reproduction'
python -B -m benchmarks.measure_augmented_route_limits --verification $source --output-dir $copy
python -B -m benchmarks.measure_augmented_route_limits --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 原队列短试探的分流对照

固定现行三晋级模型和整局 5,000 节点上限，沿用 350 个训练暂停及原来的按发牌隔离四折。从 3,750 节点暂停继续同一条原队列，分别追加 20、40 个保留节点，并采集两次暂停时四个待展开牌面。每档分别用该档牌面和首轮特征加变化量拟合评分。复用未试探时的统计评分和队列评分作对照。 [逐局试探与定额结果](../reports/short_queue_route_previews_8101_9500/preview_trials.jsonl)

试探阶段解出的发牌直接计作原队列胜局。选择原队列时继续复用现有队列，选择模型时从原有 1,250 节点中扣除已分配的试探上限，实跑 1,230 或 1,210 节点的模型分支。评分拟合和改选门槛使用各自训练折内的可用预算与胜负。每种评分未找到可保护现行胜局且有新增胜局的改选门槛时，该折直接使用现行分流。训练后先锁定配置，再采集和复核 8701–8950 的 77 个已观察暂停。8951–9000 继续预留。 [对照结果](../reports/short_queue_route_previews_8101_9500/comparison.json) · [权重和锁定配置](../reports/short_queue_route_previews_8101_9500/readouts.json)

| 评分方案 | 350 个训练暂停的折外胜局 | 相对现行新增 | 相对现行丢失 | 77 个观察暂停的胜局 |
| --- | ---: | --- | --- | ---: |
| 现行窗口 | 42 | — | — | 9 |
| 未试探的统计评分 | 41 | — | 9127 | 9 |
| 未试探的队列评分 | 43 | 8246、8346、9005 | 8574、9127 | 9 |
| 20 节点队列评分 | 42 | 8246 | 9127 | 7 |
| 20 节点变化量评分 | 42 | 8346、9376 | 8256、9165 | 7 |
| 40 节点队列评分 | 41 | 8246 | 8574、9127 | 9 |
| 40 节点变化量评分 | 39 | 8346、9376 | 8256、9127、9165、9372、9389 | 6 |

两档试探均保留了四条训练模型胜路达到所需上限的空间。观察中的 8762、8786 仍选中同一首步，模型终选上限从 910 降至 890 后两局均未解。40 节点队列评分在全训练数据上未找到改选门槛，观察组直接用现行分流，因此保有 9 个胜局。四种试探评分均未通过折外门槛，继续采用现行窗口。

独立核验重拟合四折，逐局对照 854 个原队列续搜与新建队列的暂停结果，并重跑 851 个缩减预算的模型分支。9269 在两档都由原队列先解出，8478 在 40 节点档先解出，这三项直接采用原队列结果。对照、采集记录及锁定权重均逐字节复现，669 项测试通过。 [独立核验](../reports/short_queue_route_previews_8101_9500/verification.json)

~~~powershell
$source = 'reports/augmented_route_limits_8101_9500/verification.json'
$primary = 'reports/short_queue_route_previews_8101_9500'
$copy = 'reports/short_queue_route_previews_8101_9500_reproduction'
python -B -m benchmarks.compare_short_queue_route_previews --verification $source --output-dir $copy
python -B -m benchmarks.compare_short_queue_route_previews --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 原队列与开局候选的成对分流评分

在首轮 3,750 节点暂停时，比较原队列四个待展开牌面与现行模型八个开局候选。开局候选沿用实际短名单和右侧空闲格代表。保留上轮 350 个训练暂停、四个按发牌隔离的折、现行晋级流程及 5,000 节点上限。成对估值读出在原队列编码上加入两条路线的最高估值差和平均估值差。成对编码读出再加入两组牌面平均冻结编码之差。两种读出各自用训练折的胜负拟合评分及改选门槛，保持现行窗口和未试探的统计、队列读出作为对照。 [逐局估值及编码差](../reports/paired_opening_route_signals_8101_9500/paired_states.jsonl)

按训练折外是否保住现行胜局并新增胜局锁定方案，再计算 8701–8950 内 77 个已观察暂停的开局候选。预先生成候选和估值不使用搜索预算。独立核验重新捕获原队列暂停，按实际首步重建候选，并实跑各读出改走的原队列或模型分支。8951–9000 继续预留。 [对照结果](../reports/paired_opening_route_signals_8101_9500/comparison.json) · [权重和锁定配置](../reports/paired_opening_route_signals_8101_9500/readouts.json)

| 分流评分 | 350 个训练暂停的折外胜局 | 相对现行新增 | 相对现行丢失 | 77 个观察暂停的胜局 |
| --- | ---: | --- | --- | ---: |
| 现行窗口 | 42 | — | — | 9 |
| 统计评分 | 41 | — | 9127 | 9 |
| 原队列评分 | 43 | 8246、8346、9005 | 8574、9127 | 9 |
| 加入成对估值 | 43 | 8246、8346、9005、9376 | 8574、9127、9372 | 9 |
| 再加入成对编码 | 43 | 8346、8657、9005 | 8574、9389 | 9 |

两种成对评分丢掉的现行胜局均从原队列改走模型。加入成对编码后新增的三局均从模型改回原队列。成对估值另补回原队列无法解出的 8246。所有评分均未达到折外门槛，观察前锁定现行窗口。两种成对评分在观察中保住了短试探曾丢掉的 8762、8786。

独立核验重建 427 个首轮暂停和 3,416 个开局候选，复拟合四折，实跑 125 个不同的改选发牌与路线组合。报告、估值采集与锁定权重逐字节一致。669 项测试通过。 [独立核验](../reports/paired_opening_route_signals_8101_9500/verification.json)

427 个暂停共对 14,774 个合法后继计算动作分和状态值，再对按右侧空闲格代表规则选出的 3,416 个候选和 1,708 个待展开位置联合估值。模型预热后进行三轮 CPU 计时，每轮覆盖全部暂停，中位数折合每个暂停 17.05 毫秒。计时只包括候选生成和成对特征计算。 [CPU 计时](../reports/paired_opening_route_signals_8101_9500/timing.json)

维护复跑临界预算、短试探和成对评分三个核验入口。校验 114 个不同的文件引用，清理 60 份与正式归档逐字节一致的复跑副本，其中有 53 条胜路。README、实验记录和项目交接已同步。

~~~powershell
$source = 'reports/short_queue_route_previews_8101_9500/verification.json'
$primary = 'reports/paired_opening_route_signals_8101_9500'
$copy = 'reports/paired_opening_route_signals_8101_9500_reproduction'
python -B -m benchmarks.compare_paired_opening_route_signals --verification $source --output-dir $copy
python -B -m benchmarks.compare_paired_opening_route_signals --compare-to "$copy/comparison.json" --output-dir $primary
python -B -m benchmarks.compare_paired_opening_route_signals --time "$primary/verification.json" --output-dir $primary
~~~

### 两个改选方向的分流门槛

固定现行 3,750 节点首轮和 5,000 节点总上限，沿用 350 个训练暂停的四折及已核验的首轮牌面、开局估值与编码差。分别对统计、原队列、成对估值和成对编码四种评分比较三个配置，只允许模型改走原队列、只允许原队列改走模型、两个方向各用自己的门槛。评分和门槛都在折内拟合。每个方向先保住训练中的现行胜局，再按新增胜局数、改选次数及门槛高低选择。对称门槛的逐局评分和胜负复现上轮结果。 [逐局结果](../reports/directional_route_gates_8101_9500/comparison.json) · [锁定权重和门槛](../reports/directional_route_gates_8101_9500/directional_readouts.json)

| 通过训练折外门槛的配置 | 折外胜局 | 相对现行新增 | 观察胜局 | 相对现行丢失 |
| --- | ---: | --- | ---: | --- |
| 现行窗口 | 42 | — | 9 | — |
| 统计评分，仅改走原队列 | 43 | 8528 | 9 | — |
| 原队列评分，仅改走原队列 | 45 | 8346、8528、9005 | 8 | 8932 |
| 成对估值，仅改走原队列 | 45 | 8346、9005、9376 | 8 | 8932 |
| 成对编码，仅改走原队列 | 45 | 8346、8657、9005 | 6 | 8762、8786、8932 |
| 成对编码，两方向分别校准 | 45 | 8346、8657、9005 | 6 | 8762、8786、8932 |

训练折外有五种配置保住全部 42 局且新增胜局。其中四种新增三局，按输入计算量和改选次数择定原队列单向评分。全量拟合的改选门槛为 0.37024。锁定后在观察组改走原队列 9 局，没有新增胜局，丢掉模型分支能解出的 8932。单向改走模型的四种评分在训练折外均无新增胜局。

77 个观察暂停中，5 局仅原队列可解、4 局仅现行模型分支可解、68 局两条固定路线都未解。现行窗口已解出两条路线合计覆盖的全部 9 局。这个观察组的新增胜局需要来自不同的搜索路线或模型首步。8951–9000 继续预留。 [观察组双路线归档](../reports/new_training_dual_routes_9001_9200/comparison.json)

独立核验复拟合四折，实跑 130 个训练发牌和 28 个观察发牌的改选路线。同一发牌的同一路线只实跑一次。两次对照及冻结权重逐字节一致，669 项测试通过。 [独立核验](../reports/directional_route_gates_8101_9500/verification.json)

~~~powershell
$source = 'reports/paired_opening_route_signals_8101_9500/verification.json'
$primary = 'reports/directional_route_gates_8101_9500'
$copy = 'reports/directional_route_gates_8101_9500_reproduction'
python -B -m benchmarks.compare_directional_route_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_directional_route_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新增发牌的八候选首步标签

从已核验的 9201–9500 双路线记录取 89 个首轮暂停。复现现行八候选、右侧空闲格代表、三晋级和终选，在每个候选首步后保存累计 20、40、120 节点的暂停牌面，并独立标注累计 910 节点的胜负。40、120 节点牌面和定额标签沿用 9001–9200 批次的字段与评分口径。20 节点牌面增加冻结评分和现行晋级读出所需的分值。 [八候选牌面和胜负](../reports/additional_finalist_training_labels_9201_9500/shortlist_labels.jsonl)

对八候选均未解的发牌，用同一个 910 节点上限检查名单外对称类的代表坐标。空闲格使用右侧代表，其余同类首步选首个合法坐标。按胜步最远到达的环节区分入围、晋级和终选漏失。8951–9000 继续预留。 [阶段覆盖和逐局结果](../reports/additional_finalist_training_labels_9201_9500/comparison.json)

| 训练批次 | 八候选标签 | 八候选可解发牌 | 八候选胜负对 | 三晋级可解发牌 | 三晋级胜负对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9001–9200 | 496 | 8 | 66 | 2 | 4 |
| 9201–9500 | 712 | 5 | 45 | 2 | 4 |
| 两批合计 | 1,208 | 13 | 111 | 4 | 8 |

新增批次的八候选共有 7 个可解坐标。9260 的 11、9298 的 30、9401 的 18 和 22 均漏在晋级。9383、9461 的可解首步进入三晋级名单并由现行终选命中。对其余 84 个八候选均未解的暂停补查 221 个名单外代表，找到 9317 的坐标 22。这四个漏局的原队列和现行模型分支均未解。现行分流会把 9260、9298 送入模型分支，把 9317、9401 送入原队列。

独立核验重跑 89 个首轮暂停和 89 个现行模型分支，以独立上限核对 2,136 个候选暂停、712 个名单内胜负和 221 个名单外胜负，精确复放 8 条胜路。另从旧批次重建 3 个暂停的 24 个候选，结果和既有归档一致。669 项测试通过。 [独立核验](../reports/additional_finalist_training_labels_9201_9500/verification.json)

~~~powershell
$source = 'reports/additional_route_training_9201_9500/verification.json'
$primary = 'reports/additional_finalist_training_labels_9201_9500'
$copy = 'reports/additional_finalist_training_labels_9201_9500_reproduction'
python -B -m benchmarks.build_additional_finalist_training_labels --verification $source --output-dir $copy
python -B -m benchmarks.build_additional_finalist_training_labels --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新标签对晋级搭档的影响

保留首个 20 节点冻结估值最高的首步，用剩余七候选的 20 节点编码拟合两个晋级搭档。对照原 261 个训练暂停和加入 89 个新暂停后的训练范围。四折沿用原组发牌划分，新增发牌按有效同局胜负对的数量分入四折，两个训练范围预测相同的留出发牌。比较成对评分以及成对评分与现行评分的联合名次。两种方案都保留 40、120 节点联合终选、终选队列累计 910 节点上限和整局 5,000 节点上限。 [训练前后逐局对照](../reports/additional_promotion_partners_8101_9500/comparison.json)

按发牌核对两种训练范围的实际晋级名单、模型胜局以及使用现行分流时的整局胜局。用训练折外结果选择配置，优先保护现行的晋级覆盖、模型和整局胜局，然后复核 8701–8950 的 77 个已观察暂停。8951–9000 继续预留。 [权重和锁定记录](../reports/additional_promotion_partners_8101_9500/readouts.json)

排除受保护的冻结首名后，历史 199 个暂停提供 80 个同局胜负对，9001–9200 提供 56 个，9201–9500 再提供 38 个。合计由 136 对增至 174 对。

| 350 个训练暂停的折外对照 | 晋级覆盖，增补前 → 后 | 模型胜局，增补前 → 后 | 实际分流补回，增补前 → 后 |
| --- | --- | --- | --- |
| 现行晋级 | 13 → 13 | 5 → 5 | 0 → 0 |
| 成对评分 | 12 → 16 | 6 → 7 | 3 → 2 |
| 成对评分与现行名次联合 | 13 → 13 | 7 → 6 | 2 → 2 |

增补后的成对方案让 9298 的胜步 30 晋级，终选选中未解的 9。9260 的 11 在增补前后都晋级且解出，9401 的两条胜步在两种方案中均未晋级。9383 的胜步由两种增补方案保住。9461 的 31 在增补后的成对方案中晋级并解出，联合方案保留 31 却终选 26。历史组中，两种增补方案均失去 8409 的模型胜局和 8552 的晋级覆盖。观察中两种方案都淘汰了 8863 的胜步 32，成对方案还淘汰 8932 的胜步 4，均无新增整局胜局。继续采用现行晋级。

独立核验复拟合四折和全量权重，复现 700 个增补前后的折外发牌结果，实跑 1,064 个训练发牌与晋级名单组合及 231 个观察开局搜索。训练组同一发牌和晋级顺序只实跑一次。669 项测试通过。 [独立核验](../reports/additional_promotion_partners_8101_9500/verification.json)

集中维护复跑分方向门槛、新批八候选采集和增补晋级搭档的三个核验入口。校验 25 个不同的文件引用，清理 14 份与正式归档逐字节一致的复跑副本，其中有 8 条胜路。已同步 README、实验记录和项目交接。

~~~powershell
$source = 'reports/additional_finalist_training_labels_9201_9500/verification.json'
$primary = 'reports/additional_promotion_partners_8101_9500'
$copy = 'reports/additional_promotion_partners_8101_9500_reproduction'
python -B -m benchmarks.compare_additional_promotion_partners --verification $source --output-dir $copy
python -B -m benchmarks.compare_additional_promotion_partners --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 只替换一个晋级搭档

沿用 350 个训练暂停和前次锁定的按发牌隔离四折。保留冻结首名，从现行三晋级名单之外取成对评分最高的候选。分别比较保留现行第二个晋级首步和保留现行第三个晋级首步，每次最多换掉一个搭档。对照直接替换与按分差触发的替换。后一种只接受挑战者分数更高的替换，门槛仅用本折训练发牌校准。 [逐局评分、晋级和终选](../reports/single_partner_replacement_8101_9500/comparison.json)

训练内优先保住现行晋级覆盖和模型胜局，再按整局新增胜局、模型新增胜局和改选次数选择门槛。八候选、40 与 120 节点联合终选、910 节点终选队列上限和 5,000 节点整局上限相同。先锁定方案和门槛，再复核 8701–8950 的 77 个已观察暂停。8951–9000 继续预留。 [锁定门槛和权重](../reports/single_partner_replacement_8101_9500/single_partner_lock.json)

| 方案 | 训练折外晋级覆盖 | 训练折外模型胜局 | 观察模型胜局 | 观察整局胜局 |
| --- | ---: | ---: | ---: | ---: |
| 现行晋级 | 13 | 5 | 4 | 9 |
| 保留第二个，直接替换第三个 | 14 | 6 | 2 | 7 |
| 保留第三个，直接替换第二个 | 9 | 3 | 4 | 9 |
| 保留第二个，分差达到门槛才替换第三个 | 12 | 5 | 4 | 9 |
| 保留第三个，分差达到门槛才替换第二个 | 14 | 5 | 4 | 9 |

两种直接替换都能让 9260 的坐标 11 晋级并解出。它所属的验证折中，替换第三个晋级首步的分差为 0.155，门槛为 0.269，替换第二个的分差为 0.381，门槛为 0.397。两个门槛均保留了现行名单。保留第三个且按门槛替换的方案保住了现有 13 局的晋级覆盖和 5 局模型胜局，并让 9050 的胜步 4 晋级，终选仍选了未解的 12。保留第二个且按门槛替换的方案失去 8552 的覆盖。

观察组中直接替换第三个晋级首步会丢失 8863 和 8932 的胜步。全量训练出的门槛保住两局，两个门槛方案都没有新增整局胜局。训练折外锁定现行晋级。 [逐局对照](../reports/single_partner_replacement_8101_9500/comparison.json)

独立核验复拟合四折，实跑 1,050 个训练开局搜索和 231 个观察开局搜索。模型搜索核对八个候选、替换后的晋级顺序、终选、定额搜索计数和胜负。对照与锁定记录逐字节一致，669 项测试通过。 [独立核验](../reports/single_partner_replacement_8101_9500/verification.json)

~~~powershell
$source = 'reports/additional_promotion_partners_8101_9500/verification.json'
$primary = 'reports/single_partner_replacement_8101_9500'
$copy = 'reports/single_partner_replacement_8101_9500_reproduction'
python -B -m benchmarks.compare_single_partner_replacement --verification $source --output-dir $copy
python -B -m benchmarks.compare_single_partner_replacement --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 用整套晋级名单的胜负训练单搭档替换

保持冻结首名，从五个名单外首步中为两个现行搭档位置各试一次替换。用现行 40 与 120 节点联合终选在新名单中选首步，再以累计 910 节点的真实胜负标注该替换。标签区分新增模型胜局、损失模型胜局或晋级覆盖、其余替换三类。沿用 350 个训练暂停的四折，训练与验证仍按发牌隔离。 [全部训练替换标签](../reports/finalist_panel_supervision_8101_9500/panel_labels.jsonl)

比较两种只使用 20 节点信息的评分。一种取现行估值和读出的分差等标量，另一种增加挑战者与被替换、被保留搭档的冻结牌面编码差。分类损失先给各类相同权重，再对同类内的发牌等权。每折按模型胜局增益与回退风险之差排序，只用训练发牌校准保住现有胜局和晋级覆盖的门槛。锁定后才实跑 77 个已观察暂停的所有替换。晋级数量和整局 5,000 节点上限保持一致，8951–9000 继续预留。 [逐局对照](../reports/finalist_panel_supervision_8101_9500/comparison.json) · [训练锁定](../reports/finalist_panel_supervision_8101_9500/panel_readouts.json)

训练组的 3,500 个替换名单中，27 个新增模型胜局，来自 9 个不同发牌。57 个丢掉现有胜局或晋级覆盖，另外 3,416 个未新增模型胜局且保住了现有胜局与覆盖。

在每个具体三晋级名单内重算 40、120 节点评分，使用与实际搜索一致的三候选批次。与先在八候选上批量估值后抽取三项相比，六个名单的浮点近并列发生了次序变化，模型胜负标签一致。

| 方案 | 训练折外晋级覆盖 | 训练折外模型胜局 | 观察组模型胜局 | 观察组整局胜局 |
| --- | ---: | ---: | ---: | ---: |
| 现行晋级 | 13 | 5 | 4 | 9 |
| 标量评分，直接替换 | 11 | 5 | 2 | 7 |
| 牌面编码评分，直接替换 | 11 | 5 | 2 | 7 |
| 标量评分，按门槛替换 | 12 | 5 | 3 | 8 |
| 牌面编码评分，按门槛替换 | 13 | 6 | 2 | 7 |

编码门槛在折外补回 8672，同时丢掉 8494、8552 的晋级覆盖，两种门槛均未通过训练折外验收。观察组的 770 个替换中只有 3 个新增模型胜局。8830 用坐标 5 或 9 替代第二个搭档时，原已晋级的胜步 13 在新名单中被终选选中。8729 用 26 替代第三个搭档时由模型解出，现行分流会选原队列。两种拟合方案都未新增整局胜局，继续采用现行晋级。

独立核验用实际搜索重跑 3,500 个训练替换名单和 847 个观察搜索，包括 77 个现行开局和 770 个替换。重新拟合四折及全量权重后，训练标签、对照报告和锁定记录逐字节一致。669 项测试通过。 [独立核验](../reports/finalist_panel_supervision_8101_9500/verification.json)

~~~powershell
$source = 'reports/single_partner_replacement_8101_9500/verification.json'
$primary = 'reports/finalist_panel_supervision_8101_9500'
$copy = 'reports/finalist_panel_supervision_8101_9500_reproduction'
python -B -m benchmarks.compare_finalist_panel_supervision --verification $source --output-dir $copy
python -B -m benchmarks.compare_finalist_panel_supervision --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 候选独立估值的终选评分

八个开局候选与现行三晋级名单固定。每个候选独立计算 40 节点读出和 120 节点冻结估值，按各训练折得到的尺度及权重组合成一个分值。固定同一读出后，两条候选的分值及其差值与第三条候选无关。四折分别用三晋级和八候选的 910 节点胜负拟合权重，每个发牌在同局胜负对损失中等权。 [逐局终选、分流及胜负](../reports/independent_finalist_scores_8101_9500/comparison.json)

对照直接使用组合分值与带改选门槛两种方式。门槛只用本折训练发牌校准，先保住已有模型胜局，再争取新增胜局。观察前冻结配置，使用 8701–8950 的 77 个已观察暂停复核，8951–9000 继续预留。实际开局继续使用原八候选、三晋级和原终选累计 910 节点上限。 [权重和锁定记录](../reports/independent_finalist_scores_8101_9500/terminal_readouts.json)

| 方案 | 350 个训练暂停的折外模型胜局 | 折外新增模型胜局 | 77 个观察暂停的模型胜局 | 观察整局胜局 |
| --- | ---: | --- | ---: | ---: |
| 现行联合名次 | 5 | — | 4 | 9 |
| 三晋级标签拟合，直接改选 | 6 | 8449 | 3 | 8 |
| 三晋级标签拟合，按门槛改选 | 5 | — | 3 | 8 |
| 八候选标签拟合，直接改选 | 6 | 8552 | 3 | 8 |
| 八候选标签拟合，按门槛改选 | 6 | 8552 | 3 | 8 |

只有八候选门槛方案满足训练折外验收。其全量拟合使用 26 个发牌的 220 对胜负，40、120 节点权重为 0.85 和 0.15，改选门槛为 0.03443。锁定后从原三晋级名单中选出 8830 的胜步 13。8840 仍选坐标 12，8863 和 8932 分别改选到未解的 4 和 18。四个对照配置在观察中均新增 8830 并丢失 8863、8932，现行终选保留。

单独复跑 8830 的两个名单时，现行联合名次在 `[21, 35, 13]` 选 21，在 `[21, 5, 13]` 选 13。锁定读出为共同候选 13 和 21 算出的分差在两个名单上均为 0.26166。独立核验复拟合四折，实跑 1,750 个训练开局和 385 个观察开局，对照与权重逐字节一致。669 项测试通过。 [核验记录](../reports/independent_finalist_scores_8101_9500/verification.json)

集中维护复跑单搭档替换、整套名单胜负监督和候选独立终选三个核验入口。校验 11 个文件引用，清理 7 份逐字节一致的复跑副本，并同步 README、实验记录和项目交接。

~~~powershell
$source = 'reports/finalist_panel_supervision_8101_9500/verification.json'
$primary = 'reports/independent_finalist_scores_8101_9500'
$copy = 'reports/independent_finalist_scores_8101_9500_reproduction'
python -B -m benchmarks.compare_independent_finalist_scores --verification $source --output-dir $copy
python -B -m benchmarks.compare_independent_finalist_scores --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 增补训练发牌后的终选牌面校正

固定现行八候选、三晋级、终选累计 910 节点及整局 5,000 节点。评分以每折已核验的八候选独立组合分值为共同起点，再用 120 与 40 节点的牌面编码差学习无偏置的线性校正。两个校正头分别使用历史发牌及加入 9001–9500 的发牌拟合。同局胜负对按发牌等权。两种校正的改选门槛在相同的完整训练折上校准，以便比较增加校正训练数据的影响。 [逐局终选与分流](../reports/augmented_terminal_corrections_8101_9500/comparison.json)

两种训练范围预测相同的 350 个折外暂停，对照现行联合名次和单独使用起始分值的门槛方案。先根据折外是否保住现有胜局并新增胜局锁定配置，再实跑 77 个已观察暂停。8951–9000 继续预留。 [校正权重和锁定记录](../reports/augmented_terminal_corrections_8101_9500/terminal_corrections.json)

| 方案 | 350 个训练暂停的折外模型胜局 | 77 个观察暂停的模型胜局 | 观察整局胜局 |
| --- | ---: | ---: | ---: |
| 现行联合名次 | 5 | 4 | 9 |
| 独立起始分值，按门槛改选 | 6 | 3 | 8 |
| 历史校正，直接终选 | 5 | 3 | 8 |
| 历史校正，按门槛改选 | 4 | 4 | 9 |
| 增补校正，直接终选 | 6 | 5 | 9 |
| 增补校正，按门槛改选 | 4 | 5 | 9 |

增补校正直接终选时，折外补回 8250、8552、9120，丢掉 8623、9383。加上门槛后仍丢掉原模型分支能解出的 9383。两种校正均未通过折外验收，观察前锁定现行终选。

观察中，增补校正分别选中 8830 的 13 和 8840 的 16，并保住历史校正直接改选时丢掉的 8762。增补方案仍丢掉 8863、8932，因此整局胜局合计和现行相同。它新增的另一个模型胜局 8808 已由现行分流的原队列解出。现行终选继续使用。

独立核验复拟合四折并实跑 2,100 个训练开局和 462 个观察开局，对照和锁定权重逐字节一致。669 项测试通过。 [独立核验](../reports/augmented_terminal_corrections_8101_9500/verification.json)

~~~powershell
$source = 'reports/independent_finalist_scores_8101_9500/verification.json'
$primary = 'reports/augmented_terminal_corrections_8101_9500'
$copy = 'reports/augmented_terminal_corrections_8101_9500_reproduction'
python -B -m benchmarks.compare_augmented_terminal_corrections --verification $source --output-dir $copy
python -B -m benchmarks.compare_augmented_terminal_corrections --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 校正终选分歧时的双队列预算

对齐 350 个训练暂停的折外终选和 77 个已观察暂停，固定现行八候选、三晋级与分流。模型分支先用 460 个节点完成探测，此时每条晋级队列已累计 120 个节点。现行首选和校正首选相同就续搜至累计 910 个节点。两者分歧时，从共同剩余的 790 个节点中预留 `r` 给校正首选，先续搜现行首选至 `910 - r`，未解再续搜校正首选至 `120 + r`。整局上限为 5,000 个节点。 [逐局最小上限和分配区间](../reports/corrected_finalist_budget_intervals_8101_9500/comparison.json)

沿用 17 条历史及观察胜路的已核验上限。9001–9500 新测的四条晋级胜路分别是 9047 的 35（883 节点）、9120 的 8（864 节点）、9383 的 17（778 节点）和 9461 的 31（849 节点）。重点分歧如下，校正列取增补校正直接终选。 [新测胜路及独立核验](../reports/corrected_finalist_budget_intervals_8101_9500/verification.json)

| 范围 | 发牌 | 现行首选 | 校正首选 | 获胜所需的校正预留节点 |
| --- | ---: | ---: | ---: | --- |
| 训练折外 | 8250 | 8 | 4 | 至少 682 |
| 训练折外 | 9120 | 34 | 8 | 至少 744 |
| 训练折外 | 9383 | 17 | 25 | 至多 132 |
| 观察 | 8830 | 21 | 13 | 至少 718 |
| 观察 | 8840 | 12 | 16 | 至少 450 |
| 观察 | 8863 | 32 | 4 | 至多 80 |
| 观察 | 8932 | 4 | 18 | 至多 166 |

扫过 0–790 的整数预留额度后，两个校正配置在观察组均无固定额度能保住现行全部胜局并补回一局。直接终选在训练折外的现行模型分流上，用预留 744 个节点可补回 8250 和 9120。折外损失的 8623 和 9383 在现行分流中走原队列。若单独评估模型分支，预留 744 个节点会失去这两条模型胜路。固定额度扫查仅用于诊断。现行终选继续使用。 [固定额度扫查](../reports/corrected_finalist_budget_intervals_8101_9500/comparison.json)

独立核验用新起的单队列搜索与真实暂停队列续搜分别复核四个新上限，并依次实跑 32 个双队列临界额度。两份对照、四条新胜路和独立重建逐字节一致。669 项测试通过。8951–9000 继续预留。 [独立核验](../reports/corrected_finalist_budget_intervals_8101_9500/verification.json)

~~~powershell
$source = 'reports/augmented_terminal_corrections_8101_9500/verification.json'
$prior = 'reports/narrow_window_finalist_continuation_splits_8101_8950/verification.json'
$primary = 'reports/corrected_finalist_budget_intervals_8101_9500'
$copy = 'reports/corrected_finalist_budget_intervals_8101_9500_reproduction'
python -B -m benchmarks.measure_corrected_finalist_budget_intervals --verification $source --historical-verification $prior --output-dir $copy
python -B -m benchmarks.measure_corrected_finalist_budget_intervals --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新增训练发牌的终选预算标签

9501–10000 共 500 个发牌用于补充训练。现行分流、八候选、三晋级和 5,000 节点整局额度沿用原配置。使用上轮已归档的全量增补校正权重打分。实际模型分支保存三条队列的 40、120 节点暂停牌面、独立分值、校正分值和累计 910 节点的胜负。可解队列从实际暂停状态逐节点续搜至最小可解上限。 [训练采集及逐局标签](../reports/finalist_budget_training_9501_10000/comparison.json)

335 局在首轮结束、100 局续搜原队列、65 局实际走模型分支。现行共解出 359 局。实际模型分支保存了 195 对两档读出和 5 条可解队列的临界上限。两种首选在 29 局分歧，28 局的两个首选均未解。另一局 9502 由现行首选坐标 4 解出，最小上限为 887，校正首选坐标 8 在 910 节点未解。要保住 9502，从剩余 790 节点中最多可预留 23 给校正队列。

9670 的两种首选均是 16，同一晋级名单内的 12 和 29 也可解。9887 的两种首选均是 12，名单内可解的坐标 27 需要 906 节点。只在两种首选分歧时分配预算，仍无法触及 9887 的胜步。新训练批只有一个保护现行胜局的分歧样本，加入后现有训练证据为两个改选增胜样本和一个保护样本。8951–9000 继续预留。

独立核验复跑 500 次首轮和 130 次完整终选，对五条胜路分别验证留存队列续搜和独立定额搜索。两份采集与独立重建逐字节一致，669 项测试通过。集中维护复跑牌面校正、双队列预算和本轮采集三个核验入口。正式归档与复跑副本逐字节比对后，清理 13 份可重建副本，其中 9 份为胜路。 [新增训练预算核验](../reports/finalist_budget_training_9501_10000/verification.json)

~~~powershell
$source = 'reports/corrected_finalist_budget_intervals_8101_9500/verification.json'
$primary = 'reports/finalist_budget_training_9501_10000'
$copy = 'reports/finalist_budget_training_9501_10000_reproduction'
python -B -m benchmarks.collect_finalist_budget_training --verification $source --output-dir $copy
python -B -m benchmarks.collect_finalist_budget_training --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 终选预算标签的三段训练增补

使用 9501–10000 核验记录中的同一分流、同一校正权重和同一模型文件，预先把 10001–11500 分成三个连续的 500 局训练段。仍只给实际模型分支的三条晋级队列做 40、120 节点读出和累计 910 节点胜负标注，整局上限保持 5,000 个节点。新增发牌与已有训练段、观察组和 8951–9000 的独立验证范围按发牌隔离。 [三段汇总及逐局标签](../reports/finalist_budget_training_10001_11500/comparison.json)

| 发牌范围 | 实际模型分支 | 两种首选分歧 | 可解晋级队列 | 校正可补回 | 现行胜局需保护 |
| --- | ---: | ---: | ---: | --- | --- |
| 10001–10500 | 48 | 21 | 4 | 10424 | 无 |
| 10501–11000 | 58 | 27 | 3 | 无 | 无 |
| 11001–11500 | 68 | 41 | 3 | 无 | 11181 |
| 合计 | 174 | 89 | 10 | 1 局 | 1 局 |

10424 的校正首选坐标 16 需累计 780 节点，至少要在剩余 790 节点中预留 660。11181 的现行首选坐标 24 需累计 848 节点，最多可预留 62 节点。两个改变胜负的分歧在不同训练段中，直接改选的整局胜数和现行的 1,116 局持平。另有 10035、10373、10734、10971 四局，两种首选一致且都未解，同一晋级名单中另有队列能解出。合计 9501–11500 的两次锁定采集，239 个实际模型分支有 6 局现行首选未解但其他晋级队列可解，其中只有 10424 由校正直接选中。该计数使用了逐局胜负标签，仍需验证可在续搜前判断的选队规则。

独立核验复跑 1,500 次首轮和 348 次完整终选，验证 10 条胜路的留存队列续搜和独立定额搜索，三份对照与对应胜路逐字节一致。另从暂停队列实跑两个临界点的相邻额度，10424 预留 659 未解、660 解出，11181 预留 62 解出、63 未解。原 9501–10000 入口仍可逐字节复现对照及五条胜路，669 项测试通过。 [三段采集核验](../reports/finalist_budget_training_10001_11500/verification.json)

~~~powershell
$source = 'reports/finalist_budget_training_9501_10000/verification.json'
$primary = 'reports/finalist_budget_training_10001_11500'
$copy = 'reports/finalist_budget_training_10001_11500_reproduction'
python -B -m benchmarks.collect_finalist_budget_training --extend-from $source --output-dir $copy
python -B -m benchmarks.collect_finalist_budget_training --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 固定三晋级的备选队列评分

对齐 9501–11500 的四个 500 局训练段，保持现行分流、八候选、三晋级、40 和 120 节点评分以及 5,000 节点整局上限。对照原校正首选，再分别用现行联合名次、40 节点独立读出、120 节点冻结值和校正分值，从现行首选以外的两条队列中选出备选。分数相同按八候选的原始顺序决定。 [逐局备选、临界节点与四折结果](../reports/finalist_backup_scores_9501_11500/comparison.json)

| 评分 | 可在充分续搜时补回的发牌 | 部分预留额度下会失去现行胜局的发牌数 |
| --- | --- | ---: |
| 原校正首选 | 10424 | 2 |
| 联合评分次名 | 9887、10373、10424、10734 | 6 |
| 40 节点独立读出 | 9887、10373、10424、10734 | 6 |
| 120 节点冻结估值 | 9887、10035、10424、10734 | 6 |
| 校正分值选备选 | 9887、10373、10424、10734 | 6 |

固定晋级名单的可补回局共 6 局。四种备选评分合计命中 5 局。120 节点冻结估值独自命中 10035，其他三种命中 10373。10971 的胜步 12 需预留 654 个节点，五个方案均未选到。

每次完整留出一个 500 局发牌段，只在其余三段扫查 0–790 个预留节点。先保住训练段的全部现行胜局，再按新增胜局最多、预留额度最小选定方案。五种评分在四折均锁定 0 节点，留出合计保有现行 1,475 局。能补回的备选至少需要预留 660 节点。四种备选评分在 10588 预留 22 节点时便会失去现行胜局，该局的备选在累计 910 节点内仍未解。

独立核验重建 239 个实际终选面板的三条队列读出，实跑 279 个去重后的留出或临界续搜计划，并核查已保存的 15 条胜路引用。两份对照与独立重建逐字节一致，669 项测试通过。8951–9000 继续预留。 [独立核验](../reports/finalist_backup_scores_9501_11500/verification.json)

~~~powershell
$source = 'reports/finalist_budget_training_10001_11500/verification.json'
$primary = 'reports/finalist_backup_scores_9501_11500'
$copy = 'reports/finalist_backup_scores_9501_11500_reproduction'
python -B -m benchmarks.compare_finalist_backup_scores --verification $source --output-dir $copy
python -B -m benchmarks.compare_finalist_backup_scores --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 按终选分差触发备选续搜

沿用 9501–11500 的四个训练段，在现行联合评分次名和 120 节点冻结估值最高的非首选中选择备选。每种备选分别检验备选减现行的 40 节点分差、120 节点分差，以及按已冻结尺度归一后从 40 到 120 节点的分差变化。各信号分别检验大于或等于门槛和小于或等于门槛，共 12 种规则。每次留出整段 500 局，只用其余三段选择规则、门槛和额度。训练内先保住全部现行胜局，再比较新增胜局数、触发局数和预留节点数。 [分差门槛、训练选择及留出结果](../reports/finalist_backup_gates_9501_11500/comparison.json)

四折在训练内独立选中同一规则，备选取联合评分次名，按较高的 120 节点分差触发。用各折锁定的门槛和额度，留出合计触发 38 局，补回 10424，保住现行全部 1,475 个胜局。四折合计解出 1,476 局。其他固定信号规则未通过无损增胜门槛。

四段重拟合后，锁定条件为「备选冻结值减现行冻结值」大于或等于 `-0.016260892152786255`。触发时预留 786 节点，先将现行队列续搜至累计 124 节点，未解再将备选队列续搜至累计 906 节点。该配置在全量训练段触发 44 次并补回 9887、10424、10734，保住现行胜局。 [按局备选续搜的独立 50 局对照](#按局备选续搜的独立-50-局对照)

独立核验重建 239 个终选面板，复跑 364 个实际续搜计划，其中 125 个使用按局预留。另用全部整数额度和训练分数门槛独立扫查 48 个折内配置，核对四折和全量重拟合。两份对照与独立重建逐字节一致，669 项测试通过。 [独立核验](../reports/finalist_backup_gates_9501_11500/verification.json)

集中维护复跑三段预算采集、备选队列评分和按局门槛三个核验入口。核验 31 个不同的归档文件引用，清理与正式归档逐字节一致的 13 份复跑副本，其中含 10 条胜路。

~~~powershell
$source = 'reports/finalist_backup_scores_9501_11500/verification.json'
$primary = 'reports/finalist_backup_gates_9501_11500'
$copy = 'reports/finalist_backup_gates_9501_11500_reproduction'
python -B -m benchmarks.compare_finalist_backup_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_finalist_backup_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 按局备选续搜的独立 50 局对照

从已核验报告读取锁定规则后，在 8951–9000 的 50 个独立发牌上对照现行单队列和按局预留。两组共享 3,750 节点首轮、现行分流、八候选、三晋级与 5,000 节点整局上限。进入模型分支时，触发组先将现行首选续搜至累计 124 节点，未解再将联合评分次名续搜至累计 906 节点。触发与否由冻结的 120 节点分差门槛决定。独立发牌与拟合发牌按 seed 隔离。 [逐局分流、实际预算与胜路](../reports/finalist_backup_holdout_8951_9000/comparison.json)

| 方案 | 首轮胜局 | 原队列续搜胜局 | 模型分支胜局 | 总胜局 | 展开节点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 现行单队列 | 29 | 1 | 0 | 30 | 88,904 |
| 按局备选续搜 | 29 | 1 | 0 | 30 | 89,139 |

共有 13 局续搜原队列、8 局进入模型分支。8964、8978、8997 触发并执行了两条队列续搜，两组都未解出这三局。新增与损失胜局均为零，按局预留多展开 235 个节点，未达到保住现行胜局并新增一局的试用门槛。

独立核验复跑 50 局、8 个模型分支和 3 个触发计划，逐条对照固定额度搜索和实际暂停队列续搜。两份对照、独立重建和 30 条可复放胜路逐字节一致。669 项测试通过。8951–9000 已用作独立验收。 [独立复验记录](../reports/finalist_backup_holdout_8951_9000/verification.json)

~~~powershell
$source = 'reports/finalist_backup_gates_9501_11500/verification.json'
$primary = 'reports/finalist_backup_holdout_8951_9000'
$copy = 'reports/finalist_backup_holdout_8951_9000_reproduction'
python -B -m benchmarks.compare_finalist_backup_holdout --verification $source --output-dir $copy
python -B -m benchmarks.compare_finalist_backup_holdout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 实际模型分支的分流与晋级回查

在 9501–11500 的四个训练段中，回查实际走模型分支的 239 局。原队列从现行 3,750 节点的首轮暂停续至累计 5,000。保持原八候选和三晋级记录，每个候选从自己的首步后牌面独立搜索至累计 910 节点。五个未晋级候选从复现的 20 节点暂停续搜，三条晋级队列从真实 120 节点暂停续搜。独立运行每个首步得到的是可补回范围的上限。8951–9000 的独立验收发牌未参与。 [逐局八候选、原队列与胜路](../reports/routed_opening_opportunities_9501_11500/comparison.json)

| 训练发牌段 | 实际模型分支 | 现行模型胜局 | 原队列可补回 | 仅未晋级候选可解 | 晋级队列可解但终选漏掉 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9501–10000 | 65 | 2 | 3 | 5 | 1 |
| 10001–10500 | 48 | 1 | 1 | 3 | 3 |
| 10501–11000 | 58 | 1 | 2 | 3 | 2 |
| 11001–11500 | 68 | 2 | 1 | 1 | 0 |
| 合计 | 239 | 6 | 7 | 12 | 6 |

现行胜局与原队列胜局没有重叠。所有模型分支改走原队列时会新增 7 局、失去原有 6 局。9790 同时属于原队列可补回和仅未晋级候选可解，其余 11 局晋级漏选的原队列均未解。三晋级和五个未晋级候选中分别有 15、24 条胜路。八候选覆盖 24 局，加上原队列后共覆盖 30 局。下一步优先检验晋级能否识别新增胜路并保住现行胜局。

独立核验重放 239 条原队列、717 条晋级队列和 1,195 条未晋级队列，分别核对暂停续搜及独立定额搜索。两份对照、独立重建和新归档的 31 条胜路逐字节一致，并核对复用的 15 条晋级胜路。669 项测试通过。 [独立核验](../reports/routed_opening_opportunities_9501_11500/verification.json)

~~~powershell
$source = 'reports/finalist_backup_scores_9501_11500/verification.json'
$primary = 'reports/routed_opening_opportunities_9501_11500'
$copy = 'reports/routed_opening_opportunities_9501_11500_reproduction'
python -B -m benchmarks.measure_routed_opening_opportunities --verification $source --output-dir $copy
python -B -m benchmarks.measure_routed_opening_opportunities --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 用八候选胜负训练晋级评分

沿用 9501–11500 的四个训练段和 239 个实际模型分支。逐局复现八候选的 20 节点暂停牌面，使用已核验的累计 910 节点胜负标注。配对训练保留冻结首名，其余候选按同局胜负配对，有胜负对的发牌等权。共有 1,912 个暂停和 152 对胜负。每折只用其余三个发牌段拟合线性评分，在留出段实跑三晋级、现行 40 和 120 节点联合终选与 910 节点续搜；整局上限为 5,000 节点。联合方法用现行与新评分的名次合并选择两个搭档。 [折外实跑和训练配置](../reports/routed_promotion_readouts_9501_11500/comparison.json)

| 晋级评分 | 有可解首步晋级 | 整局解出 | 新增胜局 | 损失胜局 |
| --- | ---: | ---: | --- | --- |
| 现行搭档评分 | 12 | 6 | 无 | 无 |
| 20 节点配对评分 | 12 | 6 | 10035、10424 | 9502、11181 |
| 现行与配对名次联合 | 15 | 5 | 11112 | 11164、11181 |

配对评分让 10035 的可解坐标 31 晋级并解出。10424 的胜步 16 原已晋级，更换搭档后被终选选中。联合评分让 11112 的胜步 31 晋级并解出，也让 11164 在可解坐标 18 仍晋级时改选到未解的 6。11181 的两种训练方案都保留了可解坐标 19，却选中未解的 32。两项训练都未达到保住现行全部胜局并增加整局胜数的门槛，后续评估需同时核对晋级名单及随之改变的终选。

独立核验用定额搜索复现 1,912 个候选暂停和四折训练，实跑 717 个晋级与终选方案，核对定额终选与已核验胜路。两份产物及独立重建逐字节一致，669 项测试通过。8951–9000 按发牌与本批训练隔离。 [独立核验](../reports/routed_promotion_readouts_9501_11500/verification.json)

集中维护复跑独立 50 局、分流与晋级回查、20 节点晋级评分三个核验入口。校验 90 个不同的归档文件引用，清理与正式归档逐字节一致的 66 份复跑副本，其中含 61 条胜路。

~~~powershell
$source = 'reports/routed_opening_opportunities_9501_11500/verification.json'
$primary = 'reports/routed_promotion_readouts_9501_11500'
$copy = 'reports/routed_promotion_readouts_9501_11500_reproduction'
python -B -m benchmarks.compare_routed_promotion_readouts --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_promotion_readouts --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 单搭档替换的整局胜负标签

在 9501–11500 四个训练段的 239 个实际模型分支中保留冻结首名。分别在第二、第三个晋级位用五个未晋级候选替换现行搭档，每个发牌实跑 10 套名单。每套名单都从相同的八候选 20 节点探测开始，使用实际 40 与 120 节点联合终选，选好首步后将暂停队列续搜至累计 910 节点。整局预算为 5,000 节点。每个方案都和该发牌的现行三晋级名单比较，生成整局胜负、晋级覆盖和原胜步是否仍在名单内的标签。8951–9000 与本批采集按发牌隔离。 [逐局名单与替换标签](../reports/routed_partner_replacements_9501_11500/comparison.json)

| 训练发牌段 | 替换方案数 | 新增胜局的方案数 | 损失现行胜局的方案数 | 损失原胜局且原胜步仍晋级 |
| --- | ---: | ---: | ---: | ---: |
| 9501–10000 | 650 | 0 | 8 | 2 |
| 10001–10500 | 480 | 7 | 5 | 0 |
| 10501–11000 | 580 | 7 | 2 | 2 |
| 11001–11500 | 680 | 2 | 8 | 3 |
| 合计 | 2,390 | 16 | 23 | 7 |

16 个可增胜方案集中在 10424、10734、10971、11112 四局。其中 14 个方案的现行名单已经包含可解首步。11112 原名单的三条首步均未解，坐标 31 替掉任一个搭档都能晋级并解出。28 个方案补上了晋级覆盖，其中只有这两个 11112 的方案最终解出。23 个损失方案涉及现行的全部 6 个模型胜局，其中 13 个仍有可解首步晋级，7 个仍包含原终选胜步。11164 的三个替换仍保留原胜步 18，终选分别改选了 31、6、1。

独立核验重跑 239 个现行名单和 2,390 个替换名单，逐局以独立定额搜索核对最终暂停队列，并复用 12 条已核验的胜路。两份对照和独立重建逐字节一致，669 项测试通过。增胜与损失计数来自枚举标签，后续需按发牌隔离验证实际选名单规则。 [独立核验](../reports/routed_partner_replacements_9501_11500/verification.json)

~~~powershell
$source = 'reports/routed_promotion_readouts_9501_11500/verification.json'
$primary = 'reports/routed_partner_replacements_9501_11500'
$copy = 'reports/routed_partner_replacements_9501_11500_reproduction'
python -B -m benchmarks.measure_routed_partner_replacements --verification $source --output-dir $copy
python -B -m benchmarks.measure_routed_partner_replacements --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 用整局胜负训练单搭档替换门槛

用 9501–11500 实跑的 2,390 个替换方案拟合评分。标签分为新增整局胜局、损失现行整局胜局和整局胜负相同三类。输入一组使用 20 节点时的冻结分数、现行搭档分数及分差，另一组添加替入首步与替出及保留搭档的冻结编码差。每次完整留出一个发牌段，只用另外三段做特征标准化、拟合和校准。用增胜分减损失分选出每局一个替换，门槛在训练段保住已有胜局的前提下优先新增胜局，再选触发次数较少的方案。 [折外实跑及校准参数](../reports/routed_partner_gate_fits_9501_11500/comparison.json)

| 方案 | 改换搭档 | 有可解首步晋级 | 整局解出 | 新增胜局 | 损失胜局 |
| --- | ---: | ---: | ---: | --- | --- |
| 现行 | 0 | 12 | 6 | 无 | 无 |
| 仅用 20 节点分差直接改选 | 239 | 14 | 3 | 10424、10734 | 9502、9670、10405、11164、11181 |
| 加入冻结编码差直接改选 | 239 | 10 | 3 | 10424 | 9670、10405、11164、11181 |
| 20 节点分差加门槛 | 111 | 14 | 4 | 10424 | 9670、11164、11181 |
| 冻结编码差加门槛 | 55 | 14 | 6 | 无 | 无 |

冻结编码差门槛在四个留出段都保住了现行胜局。两种门槛方案的晋级覆盖均为 14 局，均未通过保住全部现行胜局并新增一局的整局门槛。独立核验复拟合四折并重跑 239 局的 642 个不同名单，核对实际终选、累计 910 节点续搜及胜路。对照报告与拟合参数在两次生成和独立重建中逐字节一致。669 项测试通过。8951–9000 与本轮拟合隔离。 [独立核验](../reports/routed_partner_gate_fits_9501_11500/verification.json)

~~~powershell
$source = 'reports/routed_partner_replacements_9501_11500/verification.json'
$primary = 'reports/routed_partner_gate_fits_9501_11500'
$copy = 'reports/routed_partner_gate_fits_9501_11500_reproduction'
python -B -m benchmarks.compare_routed_partner_gate_fits --verification $source --output-dir $copy
python -B -m benchmarks.compare_routed_partner_gate_fits --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 模型分支切回原队列的留段对照

在 9501–11500 的 239 个已核验模型分支复现 3,750 节点的原队列暂停。对比两组特征，一组只用最高基础牌数量和峰值距暂停的展开步数，另一组再加入最多四个待展开牌面的冻结编码均值。用 7 个原队列独赢局和 6 个模型独赢局训练平衡逻辑回归。每次完整留出一段发牌，另外三段用于拟合和门槛校准。门槛只允许模型分支切回原队列，训练时先保住现行胜局，再增加胜局并尽量少切换。留出段触发后真实续搜原队列至累计 5,000 节点。 [逐局分流、拟合及实际续搜](../reports/model_to_root_gate_fits_9501_11500/comparison.json)

| 方案 | 切回原队列 | 整局解出 | 新增胜局 | 损失胜局 |
| --- | ---: | ---: | --- | --- |
| 现行分流 | 0 | 6 | 无 | 无 |
| 仅用搜索统计 | 137 | 9 | 9773、9790、10289、11206 | 10405 |
| 搜索统计加待展开牌面 | 134 | 5 | 10289、11206 | 10405、10588、11181 |

两种门槛均在训练段保住了现行胜局，但在 10001–10500 留出段都把 10405 切回了原队列。该局只有现行模型分支在同一预算内解出。两种门槛均未通过留出段的无损增胜验收，现行分流继续使用。

独立核验复现 239 个首轮暂停、四折拟合和 165 个不同的实际切回，并逐局核对固定上限与从真实暂停恢复的续搜。对照、暂停牌面和拟合参数三份产物在两次生成与独立重建中逐字节一致。669 项测试通过。8951–9000 与本批训练按发牌隔离。 [独立核验](../reports/model_to_root_gate_fits_9501_11500/verification.json)

集中维护复跑单搭档整局标签、单搭档替换门槛和切回原队列三个核验入口。校验 28 个不同的正式归档文件引用，清理与正式归档逐字节一致的 6 份复跑副本。

~~~powershell
$source = 'reports/routed_opening_opportunities_9501_11500/verification.json'
$primary = 'reports/model_to_root_gate_fits_9501_11500'
$copy = 'reports/model_to_root_gate_fits_9501_11500_reproduction'
python -B -m benchmarks.compare_model_to_root_gate_fits --verification $source --output-dir $copy
python -B -m benchmarks.compare_model_to_root_gate_fits --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 原队列先试的双路临界额度

沿用 9501–11500 中已核验的 7 个原队列独赢局和 6 个模型独赢局。原队列从累计 3,750 节点的实际暂停开始，在剩余 1,250 节点中先用固定额度 `r`。未解时再用 `1250 - r` 节点运行现行模型分支。八候选、三晋级的探测耗费 460 节点，现行入口要求至少再留一个节点做终选续搜，因此双路分配逐个检查 `r = 0–789`。维持相同晋级和终选时，模型终选的累计上限是 `910 - r`。 [逐局临界点及续搜实跑](../reports/model_to_root_split_limits_9501_11500/comparison.json)

| 原队列独赢发牌 | 原队列最小累计上限 | 首轮暂停后至少追加 |
| --- | ---: | ---: |
| 9681 | 4,425 | 675 |
| 9773 | 4,666 | 916 |
| 9790 | 4,766 | 1,016 |
| 10289 | 4,714 | 964 |
| 10587 | 4,528 | 778 |
| 10953 | 4,658 | 908 |
| 11206 | 4,671 | 921 |

| 模型独赢发牌 | 终选队列最小累计上限 | 最多可给原队列追加 |
| --- | ---: | ---: |
| 9502 | 887 | 23 |
| 9670 | 827 | 83 |
| 10405 | 869 | 41 |
| 10588 | 889 | 21 |
| 11164 | 766 | 144 |
| 11181 | 848 | 62 |

固定分配要保住现行全部 6 个模型胜局，最多可预留 21 节点。要补回任一原队列胜局，至少需要 675 个节点。兼顾两者的整局额度至少为 5,654 节点。保留完整模型探测和续搜时，只有 9681、10587 的原队列最小额度落在 `0–789`。上轮统计分流补回的 9773、9790、10289、11206 均需至少追加 916 节点。现行 5,000 节点上限内，固定分配的诊断最高胜局仍是预留 0 时的 6 局。

独立核验以实际暂停续搜和独立定额搜索确认 13 个临界点，实跑 42 个原队列先试方案，逐一核对可到达临界点的相邻额度、模型预算和实际胜负。两份对照与独立重建逐字节一致，复现 7 条新归档原队列胜路并对齐 6 条已核验模型胜路。669 项测试通过。8951–9000 与本批测量保持隔离。 [独立核验](../reports/model_to_root_split_limits_9501_11500/verification.json)

~~~powershell
$source = 'reports/model_to_root_gate_fits_9501_11500/verification.json'
$primary = 'reports/model_to_root_split_limits_9501_11500'
$copy = 'reports/model_to_root_split_limits_9501_11500_reproduction'
python -B -m benchmarks.measure_model_to_root_split_limits --verification $source --output-dir $copy
python -B -m benchmarks.measure_model_to_root_split_limits --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 首轮搜索进展的分流对照

在 9501–11500 的 239 个实际模型分支中，从同一真实原队列依次运行至累计 2,500、3,000、3,750 节点。每档保存基础牌峰值、峰值距暂停的展开步数和最多四个待展开牌面。最后一档与已核验的直接 3,750 节点暂停逐项匹配。比较仅用末档统计或队列信号，以及加入前两段相邻变化的对应评分。拟合和门槛校准只在其余三个训练段进行。模型分支切回原队列时，从分段恢复所得的队列直接续搜至累计 5,000 节点。 [三档快照、拟合和留出实跑](../reports/model_to_root_progress_9501_11500/comparison.json)

| 方案 | 切回原队列 | 整局解出 | 新增胜局 | 损失胜局 |
| --- | ---: | ---: | --- | --- |
| 现行分流 | 0 | 6 | 无 | 无 |
| 仅末档统计 | 137 | 9 | 9773、9790、10289、11206 | 10405 |
| 末档统计加阶段变化 | 145 | 8 | 9681、9773、10289、11206 | 9670、10405 |
| 仅末档队列评分 | 134 | 5 | 10289、11206 | 10405、10588、11181 |
| 末档队列评分加阶段变化 | 85 | 6 | 10289、11206 | 10405、11181 |

末档的两组对照逐局复现前次分流评分和决策。加入阶段变化后，队列评分减少 49 次切回并保住 10588，仍丢掉 10405 和 11181。统计变化补回了 9681，同时失去 9670，10405 仍被切回。7 个原队列独赢局和 10405 的基础牌峰值在这三档中都相同。两种进展评分均未通过保住全部现行胜局并新增一局的验收。

独立核验将 717 个分段暂停的完整待展开前沿、活动位置、峰值和搜索计数与各档独立定额运行逐项对照，并实跑 184 个不同的切回计划。对照、暂停数据和拟合参数逐字节复现。669 项测试通过。8951–9000 与本批训练按发牌隔离。 [独立核验](../reports/model_to_root_progress_9501_11500/verification.json)

~~~powershell
$source = 'reports/model_to_root_split_limits_9501_11500/verification.json'
$primary = 'reports/model_to_root_progress_9501_11500'
$copy = 'reports/model_to_root_progress_9501_11500_reproduction'
python -B -m benchmarks.compare_model_to_root_progress --verification $source --output-dir $copy
python -B -m benchmarks.compare_model_to_root_progress --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 模型首档后的分流决策点

在现行首轮 3,750 节点暂停保留原队列。八个模型候选各探测 20 节点并完成首档评分后，入口允许在晋级前作决定。继续走模型时，使用同一次调用保留的八条队列进行原三晋级、终选和续搜，模型分支仍共用 1,250 节点。选择原队列时，模型调用在晋级前结束，已用的 160 节点计入整局额度，原队列续至累计 4,840 节点。该实验分别实跑两个选择，提供后续拟合所需的首档信号。 [逐局路径、预算及首档信号](../reports/first_probe_route_choice_9501_11500/comparison.json)

| 9501–11500 训练段 | 实际模型分支 | 继续模型解出 | 扣除首档探测后切回原队列解出 |
| --- | ---: | ---: | ---: |
| 9501–10000 | 65 | 2 | 3 |
| 10001–10500 | 48 | 1 | 1 |
| 10501–11000 | 58 | 1 | 2 |
| 11001–11500 | 68 | 2 | 1 |
| 合计 | 239 | 6 | 7 |

继续模型的晋级、终选、队列结果及预算和现行入口逐局一致。切回原队列保住此前 7 个独赢局的胜路。最接近 4,840 节点上限的 9790 最少需要 4,766 节点，留有 74 节点。两条路径各自的独赢发牌与原 5,000 节点双路独立试跑相同，给后续分流拟合提供 7 个可切回、6 个应继续模型的独赢标签。8951–9000 与本批训练资料隔离。

独立核验重跑 239 个模型续搜和 239 个扣费后的原队列续搜，并用独立定额搜索核对 1,912 个首档探测。两份对照、信号文件、独立重建和 7 条新归档原队列胜路逐字节一致。671 项测试通过，其中新增两项分别覆盖决定停止和继续时不重新开队列。 [独立核验](../reports/first_probe_route_choice_9501_11500/verification.json)

~~~powershell
$source = 'reports/model_to_root_progress_9501_11500/verification.json'
$primary = 'reports/first_probe_route_choice_9501_11500'
$copy = 'reports/first_probe_route_choice_9501_11500_reproduction'
python -B -m benchmarks.verify_first_probe_route_choice --verification $source --output-dir $copy
python -B -m benchmarks.verify_first_probe_route_choice --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付后的集中维护复跑了原队列先试的临界额度、首轮搜索进展和模型首档分流的三个核验入口。校验 39 个不同的正式归档文件引用，清理 20 份与正式归档逐字节一致的复跑副本，其中含 14 条胜路。同步 README 和项目交接，维护计数归零。

### 模型首档后的分流门槛

沿用 9501–11500 的四个发牌段和 239 个实际模型分支。每折使用其余三个段的原队列与模型独赢局拟合评分，按训练段的整局胜负选择门槛。候选门槛须保住全部训练段模型胜局，再按新增胜局数和改选次数排序。根队列统计为末档峰值归堆数和距首次到峰的展开步数。首档分差加入冻结评分、现行首档读出各自的前两名分差。状态编码组再加入八个候选待展开牌面的冻结编码均值。8951–9000 与四折完全隔离。 [折外逐局决策及预算](../reports/first_probe_route_gates_9501_11500/comparison.json)

| 发牌段 | 实际模型分支 | 现行 | 原队列统计 | 加首档分差 | 再加状态编码 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9501–10000 | 65 | 2 | 4 | 4 | 2 |
| 10001–10500 | 48 | 1 | 1 | 0 | 0 |
| 10501–11000 | 58 | 1 | 1 | 2 | 1 |
| 11001–11500 | 68 | 2 | 3 | 3 | 1 |
| 合计 | 239 | 6 | 9 | 9 | 4 |

原队列统计复现此前的四段决策，新增 9773、9790、10289、11206，失去 10405。加首档分差补回 9773、9790、10953、11206，仍失去 10405。两组切回分别为 137、97 局。再加状态编码切回 67 局，仅补回 11206，并失去 10405、11164、11181。三个门槛均未通过保住全部现行模型胜局并至少新增一局的验收，继续采用现行分流。

折外实跑在分流回调中重新计算实时首档信号和各折评分。每个发牌的相同路线合并核验，共 395 个实际续搜计划，其中继续模型 239 个、切回原队列 156 个。逐局核对 5,000 节点上限、预算及胜路。独立复拟四折及独立定额搜索核对同一批计划，报告与读出参数逐字节一致。671 项测试通过。 [独立复验结果](../reports/first_probe_route_gates_9501_11500/verification.json)

~~~powershell
$source = 'reports/first_probe_route_choice_9501_11500/verification.json'
$primary = 'reports/first_probe_route_gates_9501_11500'
$copy = 'reports/first_probe_route_gates_9501_11500_reproduction'
python -B -m benchmarks.compare_first_probe_route_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_first_probe_route_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 晋级后的分流决策点

沿用模型首档的八条 20 节点队列和现行三晋级名单。三条晋级队列各续到 40 节点，在任何一条继续向 120 节点探测前给出分流选择。继续模型时，用原先三条活队列及已保存的 40 节点样本完成现行联合评分与终选。切回原队列时计入 160 + 3 × 20 = 220 个已分配节点，保留的原队列续到累计 4,780，整局额度仍为 5,000。 [两条路线与逐局预算](../reports/finalist_probe_route_choice_9501_11500/comparison.json)

| 发牌段 | 模型分支 | 继续模型解出 | 切回原队列解出 |
| --- | ---: | ---: | ---: |
| 9501–10000 | 65 | 2 | 3 |
| 10001–10500 | 48 | 1 | 1 |
| 10501–11000 | 58 | 1 | 2 |
| 11001–11500 | 68 | 2 | 1 |
| 合计 | 239 | 6 | 7 |

继续模型的晋级顺序、终选、终选续搜上限、实际展开量及六条胜路与现行搜索逐局一致。切回原队列保住 9681、9773、9790、10289、10587、10953、11206。9790 的最低胜路上限为 4,766，距新上限还余 14 节点。归档了 717 个晋级队列的暂停牌面、冻结和现行 40 节点评分，以及从 20 节点以来新增的展开和生成数。8951–9000 与本批隔离。 [40 节点信号](../reports/finalist_probe_route_choice_9501_11500/finalist_probe_signals.jsonl)

独立核验用定额搜索查验 717 条 40 节点队列的暂停牌面、239 条模型终选续搜和 239 条原队列续搜。两份报告、信号数据和 7 条新上限胜路与独立重建逐字节一致。674 项测试通过。 [独立复验](../reports/finalist_probe_route_choice_9501_11500/verification.json)

~~~powershell
$source = 'reports/first_probe_route_choice_9501_11500/verification.json'
$primary = 'reports/finalist_probe_route_choice_9501_11500'
$copy = 'reports/finalist_probe_route_choice_9501_11500_reproduction'
python -B -m benchmarks.verify_finalist_probe_route_choice --verification $source --output-dir $copy
python -B -m benchmarks.verify_finalist_probe_route_choice --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 晋级后的分流门槛

沿用 9501–11500 的四段留出和 239 个实际模型分支。20 节点分差组复现上一轮的评分及决策。40 节点分差组加入三个晋级候选的冻结评分与现行 40 节点读出各自的前两名分差。进展组继续加入同一批候选从 20 到 40 节点的平均冻结评分变化，以及新增展开数占追加额度的平均比例。每折只用另外三段的独赢标签拟合评分并选择门槛，8951–9000 保持隔离。 [逐局对照](../reports/finalist_probe_route_gates_9501_11500/comparison.json)

| 发牌段 | 实际模型分支 | 现行 | 20 节点分差 | 加 40 节点分差 | 再加搜索进展 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9501–10000 | 65 | 2 | 4 | 2 | 2 |
| 10001–10500 | 48 | 1 | 0 | 0 | 1 |
| 10501–11000 | 58 | 1 | 2 | 2 | 2 |
| 11001–11500 | 68 | 2 | 3 | 3 | 2 |
| 合计 | 239 | 6 | 9 | 7 | 7 |

20 节点分差切回 97 局，新增 9773、9790、10953、11206，失去 10405。加 40 节点分差切回 89 局，新增 9773、10953、11206。加入搜索进展后切回 113 局，新增 9773、10289、10953。两组 40 节点方案均失去 9670 和 10405，未通过保住全部现行胜局并至少新增一局的验收，继续采用现行分流。10405 的实时模型路线可解，按 4,780 节点切回原队列未解。

各组均在真实的 40 节点暂停位置复算评分并实跑，每局仍分配 5,000 节点。共核对 391 个不同路线计划，包含 239 个模型续搜、152 个原队列续搜。独立复拟四折并以独立定额搜索核对全部路线，报告与参数逐字节一致。674 项测试通过。 [独立复验](../reports/finalist_probe_route_gates_9501_11500/verification.json)

~~~powershell
$source = 'reports/finalist_probe_route_choice_9501_11500/verification.json'
$control = 'reports/first_probe_route_gates_9501_11500/verification.json'
$primary = 'reports/finalist_probe_route_gates_9501_11500'
$copy = 'reports/finalist_probe_route_gates_9501_11500_reproduction'
python -B -m benchmarks.compare_finalist_probe_route_gates --verification $source --first-probe-gates $control --output-dir $copy
python -B -m benchmarks.compare_finalist_probe_route_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付后集中复跑首档分流门槛、晋级后分流入口和晋级后分流门槛三个核验入口。校验 35 个不同的正式归档引用，清理 13 份与正式归档逐字节一致的复跑副本，其中含 7 条胜路。同步 README、实验记录和项目交接，维护计数归零。

### 扩充晋级后分流训练标签

新训练段固定为 11501–12000。先校验既有四段、冻结模型训练与验证划分、既有拟合数据和 8951–9000 的隔离，随后按现行策略扫描 500 局。355 局在首轮解出，83 局按现行规则继续原队列并解出 10 局，62 局进入模型分支并解出 1 局。现行整段共解出 366 局。 [逐局路线与预算](../reports/finalist_route_training_11501_12000/comparison.json)

62 个模型分支均到达原三条晋级队列的 40 节点决策点。逐局保留 3,750 节点的原队列，分别沿用晋级队列继续现行模型，以及计入 220 个探测节点后切回原队列。两条路线的整局额度均为 5,000，切回原队列续至累计 4,780。继续模型逐局复现现行终选与搜索。 [原队列暂停、首档和晋级后信号](../reports/finalist_route_training_11501_12000/paired_route_signals.jsonl)

| 成对结果 | 局数 | 发牌 |
| --- | ---: | --- |
| 仅模型路线解出 | 1 | 11511 |
| 仅原队列路线解出 | 2 | 11570、11660 |
| 两条路线都解出 | 0 |  |
| 两条路线都未解 | 59 |  |

与此前四段合并后可用的成对记录有 301 局，其中 7 局仅模型解出，9 局仅原队列解出。独立复跑 500 个首轮、83 个现行原队列续搜、124 个成对续搜、496 个首档探测结果及 186 个晋级后暂停牌面，三条胜路全部回放。两份采集和独立重建逐字节一致，674 项测试通过。 [独立复验](../reports/finalist_route_training_11501_12000/verification.json)

~~~powershell
$source = 'reports/finalist_probe_route_gates_9501_11500/verification.json'
$primary = 'reports/finalist_route_training_11501_12000'
$copy = 'reports/finalist_route_training_11501_12000_reproduction'
python -B -m benchmarks.collect_finalist_route_training --verification $source --output-dir $copy
python -B -m benchmarks.collect_finalist_route_training --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 晋级后分流门槛的五段留出

把 11501–12000 的 62 个新模型分支并入 9501–11500 的 239 个旧模型分支。先重拟原四折对照，逐折确认参数、归一化、门槛、逐局决策和实际续搜结果复现。扩充后按五个 500 局发牌段轮流留出，每折只在其余段拟合评分、选择门槛。原四段各自留出时可以使用新段，新段留出时只使用原四段。8951–9000 与所有拟合和评分隔离。 [逐局结果与拟合选项](../reports/expanded_finalist_route_gates_9501_12000/comparison.json)

| 方案 | 原四段拟合的折外胜局 | 扩充拟合后原四段胜局 | 新段折外胜局 | 五段合计 |
| --- | ---: | ---: | ---: | ---: |
| 现行策略 | 6 | 6 | 1 | 7 |
| 20 节点分差 | 9 | 7 | 1 | 8 |
| 加 40 节点分差 | 7 | 6 | 0 | 6 |
| 再加两档搜索进展 | 7 | 6 | 1 | 7 |

20 节点分差组新增 9773、10289、11660，失去 10405、11511。40 节点分差组新增 9773、10289、10953。搜索进展组另新增 11660，两组均失去 9670、10405、10588、11511。各组均误切 10405 与新段的 11511，未达到保住全部现行胜局并至少新增一局的启用条件。

在实时分流点复算原四段和扩充后的评分，合并同一发牌的相同路线，共实跑 519 个计划，其中继续模型 301 个、切回原队列 218 个。两条路线的整局额度均为 5,000 节点。独立复拟原四折和扩充五折，用定额搜索核对这些计划，报告与参数逐字节一致。674 项测试通过。 [独立复验](../reports/expanded_finalist_route_gates_9501_12000/verification.json)

~~~powershell
$source = 'reports/finalist_route_training_11501_12000/verification.json'
$primary = 'reports/expanded_finalist_route_gates_9501_12000'
$copy = 'reports/expanded_finalist_route_gates_9501_12000_reproduction'
python -B -m benchmarks.compare_expanded_finalist_route_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_expanded_finalist_route_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新段入围首步的定额回查

在 11501–12000 的 62 个实际模型分支中，逐局复现八个首档候选、三条晋级队列在 40 节点的牌面、120 节点终选及原有模型选步。把八个候选从首步落子后的牌面各自独立搜到 910 节点，给 496 个候选标注定额胜负。使用已归档的原队列累计 4,780 节点结果，与每个发牌的候选胜负配对。8951–9000 与训练隔离。 [逐局定额标签与数据来源](../reports/extended_opening_opportunities_11501_12000/comparison.json)

| 含可解候选的发牌 | 910 节点内可解的首步坐标 | 现行结果 |
| --- | --- | --- |
| 11511 | 30 | 晋级并解出 |
| 11538 | 13 | 漏在晋级前 |
| 11593 | 30、25 | 漏在晋级前 |
| 11744 | 36 | 漏在晋级前 |
| 11792 | 36 | 漏在晋级前 |

共六个可解候选，分布在五局。现行晋级覆盖其中一局，终选也解出这局。另四局的原队列也未解。11570、11660 仍为原队列独赢，两局在八个候选中均无 910 节点胜路。其余 55 局的原队列和八个候选均未解。合并原四段后共有 2,408 个候选标签、45 个可解候选，覆盖 301 个模型分支中的 29 局。现行解出其中 7 局，16 局有可解候选但均未晋级，6 局的可解候选已晋级但未终选。

独立复验用 186 条留存晋级队列和 310 条重新起搜的未晋级队列对照各自的定额结果，并重搜 62 条原队列。复用原有的 11511 模型胜路，新增五条胜路逐步回放。报告和胜路与独立重建逐字节一致，674 项测试通过。 [独立复验](../reports/extended_opening_opportunities_11501_12000/verification.json)

~~~powershell
$source = 'reports/expanded_finalist_route_gates_9501_12000/verification.json'
$primary = 'reports/extended_opening_opportunities_11501_12000'
$copy = 'reports/extended_opening_opportunities_11501_12000_reproduction'
python -B -m benchmarks.measure_extended_opening_opportunities --verification $source --output-dir $copy
python -B -m benchmarks.measure_extended_opening_opportunities --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付后集中复跑新段成对训练标签、五段分流留出对照和新段八候选定额回查三个核验入口。校验 46 个不同的正式归档引用，清理 13 份与正式归档逐字节一致的复跑副本，其中含 8 条胜路。同步 README、实验记录和项目交接，维护计数归零。

### 扩充后的晋级动作评分

用五个 500 局发牌段轮流留出。逐局对齐 2,408 个 20 节点候选牌面与 910 节点独立定额标签。保护冻结首选，搭档读出按同一发牌内可解与未解候选的成对差训练。新段补充 28 个训练对，合计 180 个。四个原训练折重新拟合，各折参数与原报告一致，原 717 个实跑计划逐局复现。扩充对照沿用三个晋级位置、现行 120 节点终选与 910 节点终选续搜额度。8951–9000 与拟合及留出评估隔离。 [逐局晋级及终选结果](../reports/expanded_promotion_readouts_9501_12000/comparison.json)

| 五段留出方案 | 晋级覆盖 | 整局解出 | 新段晋级覆盖 | 新段解出 |
| --- | ---: | ---: | ---: | ---: |
| 现行搭档 | 13 | 7 | 1 | 1 |
| 成对读出 | 18 | 8 | 4 | 2 |
| 联合评分 | 18 | 4 | 2 | 0 |

成对读出补回 10424、10734、11593，失去 9502、11181。9502 的胜步 4 未晋级。11181 仍覆盖胜步 19，终选改为未解的 32。联合评分失去 11164、11181、11511，三局仍有可解候选晋级。两种评分均未通过保住全部现行胜局并至少新增一局的启用条件，采用现行晋级。

| 新段原晋级漏选局 | 成对读出 | 联合评分 |
| --- | --- | --- |
| 11538 | 胜步 13 晋级，终选 5 未解 | 无可解候选晋级 |
| 11593 | 胜步 30 晋级并解出 | 无可解候选晋级 |
| 11744 | 无可解候选晋级 | 无可解候选晋级 |
| 11792 | 胜步 36 晋级，终选 13 未解 | 胜步 36 晋级，终选 13 未解 |

独立复验重拟四个原折和五个扩充折，核对全部 301 个模型分支的 1,381 个实际晋级与终选计划。每局额度为 5,000 节点，报告和读出参数逐字节一致，674 项测试通过。 [独立复验](../reports/expanded_promotion_readouts_9501_12000/verification.json)

~~~powershell
$source = 'reports/extended_opening_opportunities_11501_12000/verification.json'
$control = 'reports/routed_promotion_readouts_9501_11500/verification.json'
$primary = 'reports/expanded_promotion_readouts_9501_12000'
$copy = 'reports/expanded_promotion_readouts_9501_12000_reproduction'
python -B -m benchmarks.compare_expanded_promotion_readouts --verification $source --original-verification $control --output-dir $copy
python -B -m benchmarks.compare_expanded_promotion_readouts --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 新段单搭档替换的整局标签

11501–12000 的 62 个模型分支逐局复现现行名单。保留冻结首选和另一个现行搭档，分别把第二、第三位换成五个未晋级候选。620 种替换全部走现行 40 与 120 节点联合终选，终选队列仍续至 910，整局额度保持 5,000 节点。每次核对终选结果和定额胜路。 [替换名单、终选与胜负](../reports/extended_partner_replacements_11501_12000/comparison.json)

| 新段原晋级漏选局 | 新增晋级覆盖的替换数 | 整局可解的替换 |
| --- | ---: | --- |
| 11538 | 2 | 第 2 位由 9 换成 13，终选 13 |
| 11593 | 4 | 0 |
| 11744 | 2 | 第 2 位由 23 换成 36，或第 3 位由 27 换成 36，均终选 36 |
| 11792 | 2 | 0 |

11511 的现行名单为 30、35、17，终选胜步 30。两种丢胜替换都把第 2 位 35 换掉，分别换成 26 和 5。胜步 30 保留在名单中，两种名单均终选 17，整局未解。

合并旧段后，301 个模型分支共有 3,010 种已实跑的替换，其中 19 种可为六个发牌新增胜局，25 种会丢掉现行胜局。25 种丢胜中有 9 种仍保留原终选胜步。新段两种丢胜均属这种情况。8951–9000 与所有训练标签隔离。

独立复验重跑了 62 个现行名单、620 种替换，并用定额搜索核对各实际终选，共复用三条定额胜路，报告逐字节一致。674 项测试通过。 [独立复验](../reports/extended_partner_replacements_11501_12000/verification.json)

~~~powershell
$source = 'reports/expanded_promotion_readouts_9501_12000/verification.json'
$history = 'reports/routed_partner_replacements_9501_11500/verification.json'
$primary = 'reports/extended_partner_replacements_11501_12000'
$copy = 'reports/extended_partner_replacements_11501_12000_reproduction'
python -B -m benchmarks.measure_extended_partner_replacements --verification $source --historical-verification $history --output-dir $copy
python -B -m benchmarks.measure_extended_partner_replacements --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 扩充后的单搭档替换门槛

从五段的 3,010 种实跑替换学习整局增胜、丢胜和持平。逐段留出，只用其余段拟合 20 节点分差与冻结编码评分并选择门槛。原四段拟合参数、门槛、逐局实跑以及 642 个不同名单全部复现。两种新拟合都在真实晋级名单上执行，维持冻结首选、单搭档替换、现行终选和 5,000 节点整局额度。8951–9000 与拟合及评分隔离。 [逐局结果与折外决策](../reports/extended_partner_gate_fits_9501_12000/comparison.json)

| 五段留出方案 | 改选局数 | 晋级覆盖 | 解出整局 | 新增胜局 | 丢失现行胜局 |
| --- | ---: | ---: | ---: | --- | --- |
| 现行搭档 | 0 | 13 | 7 |  |  |
| 分差直接改选 | 301 | 14 | 6 | 10424、10734、11112 | 9502、10405、11164、11181 |
| 冻结编码直接改选 | 301 | 12 | 6 | 10424、11744 | 10405、11164、11181 |
| 分差门槛 | 179 | 14 | 5 | 10424、11112 | 9502、10405、11164、11181 |
| 冻结编码门槛 | 121 | 12 | 7 | 10424 | 11181 |

两种门槛均保住新段唯一的现行模型胜局 11511。11538 的首选替换均引入 18，整局未解。冻结编码组在 11744 提议以 36 替换 27，直接改选解出。门槛组保持现行名单，终选 23 未解。两种门槛均未通过保住全部现行胜局并至少新增一局的启用条件，继续使用现行晋级和终选。

独立复拟原四折和扩充五折，合并相同发牌和名单后，用独立定额搜索核对 1,004 个实跑计划的终选和胜路。报告与拟合参数逐字节一致，674 项测试通过。 [独立复验](../reports/extended_partner_gate_fits_9501_12000/verification.json)

~~~powershell
$source = 'reports/extended_partner_replacements_11501_12000/verification.json'
$control = 'reports/routed_partner_gate_fits_9501_11500/verification.json'
$primary = 'reports/extended_partner_gate_fits_9501_12000'
$copy = 'reports/extended_partner_gate_fits_9501_12000_reproduction'
python -B -m benchmarks.compare_extended_partner_gate_fits --verification $source --original-verification $control --output-dir $copy
python -B -m benchmarks.compare_extended_partner_gate_fits --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付后集中复跑扩充晋级评分、新段单搭档整局标签和扩充单搭档替换门槛三个核验入口。校验 35 个不同的正式归档引用，清理 5 份与正式归档逐字节一致的复跑副本。同步 README、实验记录和项目交接，维护计数归零。

### 两档终选训练牌面

在 9501–12000 的五个发牌段中，绑定 301 局的八个入围动作，共 2,408 个候选。对齐同一首步的坐标、走法和对称类，复用 903 个已晋级候选的两档归档，从同一队列连续测得其余 1,505 个候选的两档暂停。逐候选记录 40 和 120 节点的牌面、冻结评分、两档之间的展开和生成数，并关联已验收的 910 节点胜负与胜路。40 节点同时保存供现行终选使用的读出。8951–9000 与训练隔离。 [候选暂停与标签数据](../reports/terminal_candidate_snapshots_9501_12000/terminal_candidates.jsonl)

共有 29 局至少有一个 910 节点可解候选，实际晋级名单覆盖其中 13 局，现行终选解出 7 局。全部 301 个现行终选都从归档的两档牌面复算出相同选择。下列六局已有可解候选晋级，实际终选为另一首步。

| 发牌 | 现行终选 | 已晋级的可解首步 |
| --- | ---: | ---: |
| 9887 | 12 | 27 |
| 10035 | 18 | 32 |
| 10373 | 20 | 24 |
| 10424 | 33 | 16 |
| 10734 | 12 | 21 |
| 10971 | 16 | 12 |

独立复验从各首步分别定额搜索 40、120、910 节点，对比连续续搜及已复用的归档。核对 4,816 个暂停牌面、2,408 个定额结果和 45 条胜路。两份采集及独立重建逐字节一致，674 项测试通过。 [独立复验](../reports/terminal_candidate_snapshots_9501_12000/verification.json)

~~~powershell
$source = 'reports/extended_partner_gate_fits_9501_12000/verification.json'
$primary = 'reports/terminal_candidate_snapshots_9501_12000'
$copy = 'reports/terminal_candidate_snapshots_9501_12000_reproduction'
python -B -m benchmarks.collect_terminal_candidate_snapshots --verification $source --output-dir $copy
python -B -m benchmarks.collect_terminal_candidate_snapshots --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 固定三晋级名单的终选评分

轮流留出 9501–12000 中的五个发牌段，每段各含 500 局。对实际进入模型分支的 301 局固定现行三晋级名单，在 40、120 节点各拟合同结构的独立评分。分别以训练发牌内的三晋级候选和全部八入围候选建立胜负对，监督信号是首步分支能否在 910 节点内求解。每组读出分别验证两档联合排序，以及两档首选一致时接替现行终选。两档首选分歧时沿用现行联合评分。各折训练排除整段留出发牌，8951–9000 继续与训练隔离。 [五折参数与锁定候选](../reports/fixed_panel_terminal_readouts_9501_12000/fold_readouts.json)

从真实终选暂停处续搜各方案选中的分支，每局合计额度为 5,000 节点。同局同首步共享一次实跑，各段分别实跑 105、84、87、115、105 条分支，共 496 条。以保住全部 7 个现行模型胜局且新增至少 1 局为独立验证的入围条件。 [逐局对照](../reports/fixed_panel_terminal_readouts_9501_12000/comparison.json)

| 训练范围和终选规则 | 模型胜局数 | 新增 | 丢失 | 改选局数 |
| --- | ---: | --- | --- | ---: |
| 现行联合评分 | 7 | 无 | 无 | 0 |
| 三晋级候选，两档联合 | 5 | 10734 | 9502、10405、10588 | 115 |
| 三晋级候选，两档一致 | 7 | 无 | 无 | 24 |
| 八入围候选，两档联合 | 7 | 10424、10734 | 9502、10588 | 141 |
| 八入围候选，两档一致 | 8 | 10424 | 无 | 42 |

现行漏选的六局中，10424 的两档八候选读出均选中可解首步 16，现行终选选了 33。10734 仅两种联合方案选中可解首步 21。9887、10035、10373、10971 的五种方案选择相同。八候选档位一致是唯一达到入围条件的方案，已用全部 301 个训练发牌重新拟合两档参数并锁定。留出的前瞻独立对照使用 12001–12050，本轮搜索与拟合数据止于 12000。 [独立复验](../reports/fixed_panel_terminal_readouts_9501_12000/verification.json)

两次正常实跑的报告和参数逐字节一致。独立重建进一步逐条复算 496 次终选续搜及其定额结果。674 项测试通过。

~~~powershell
$source = 'reports/terminal_candidate_snapshots_9501_12000/verification.json'
$primary = 'reports/fixed_panel_terminal_readouts_9501_12000'
$copy = 'reports/fixed_panel_terminal_readouts_9501_12000_reproduction'
python -B -m benchmarks.compare_fixed_panel_terminal_readouts --verification $source --output-dir $copy
python -B -m benchmarks.compare_fixed_panel_terminal_readouts --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 锁定终选评分的 50 局独立对照

用五段留出对照预先锁定的八候选评分，在 12001–12050 运行两套整局搜索。先核对新段与五个训练发牌段、冻结模型训练及校准划分、已归档实验发牌和 8951–9000 保留段的隔离。两套方案各自从初始牌面运行，整局上限为 5,000 节点。保持现行路由、首步探测和三晋级规则。锁定方案只在 40 和 120 节点的首选一致时改用该首步，候选参数直接从锁定归档载入。 [对照与输入引用](../reports/locked_terminal_readout_12001_12050/comparison.json)

| 终选规则 | 解出 | 新增 | 丢失 | 展开节点 |
| --- | ---: | ---: | ---: | ---: |
| 现行联合评分 | 37 | 0 | 0 | 64,239 |
| 八候选两档一致 | 37 | 0 | 0 | 64,353 |

初段解出 37 局，原队列续搜的 6 局和进入模型终选的 7 局均未解。两档首选一致的两局均发生改选。12036 由首步 12 改为 34，多展开 113 节点。12039 由首步 22 改为 9，多展开 1 节点。两套方案逐局胜负相同，锁定候选未达到独立增胜条件。 [逐局记录](../reports/locked_terminal_readout_12001_12050/comparison.json)

常规终选暂停返回已采集的 40 节点样本，使对照可在既有探测顺序内计算两档得分。回归测试核对原晋级顺序、选择及续搜结果，675 项测试通过。独立重建复算 100 次整局搜索、14 次终选决策和 37 条胜路。两次实跑与独立重建的报告及胜路逐字节一致。 [独立复验](../reports/locked_terminal_readout_12001_12050/verification.json)

~~~powershell
$source = 'reports/fixed_panel_terminal_readouts_9501_12000/verification.json'
$primary = 'reports/locked_terminal_readout_12001_12050'
$copy = 'reports/locked_terminal_readout_12001_12050_reproduction'
python -B -m benchmarks.compare_locked_terminal_readout --verification $source --output-dir $copy
python -B -m benchmarks.compare_locked_terminal_readout --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付后集中复跑两档终选牌面采集、固定三晋级名单评分和 50 局独立对照的核验入口，校验 107 个不同的正式归档引用。清理与正式归档逐字节一致的 3 个复跑目录，共 42 个文件。同步 README、实验记录和项目交接，维护计数归零。

### 独立对照未解局诊断

从 12001–12050 的核验归档取出全部 13 个现行未解局。为每局复算 5,000 节点原队列上限、现行八候选和三晋级名单，并在同一深度及对称归并设置下分别实跑八个候选到 910 节点。七个模型分支复现上一轮两套方案的首步和终选结果，六个原队列分支均复现未解结果。共得到 104 个首步标签和 2 个可解首步，另外 1 局原队列可解。其余 11 局的原队列与八候选均在测试额度内未解。 [逐局诊断](../reports/locked_terminal_misses_12001_12050/comparison.json)

| 发牌 | 现行路由 | 5,000 节点内实跑的可解路径 |
| --- | --- | --- |
| 12003 | 模型分支 | 原队列的最低节点额度为 4,619。先做八个 20 节点探测，或再将三晋级候选探测到 40 节点，返回原队列后分别以 4,840 和 4,780 的上限解出。探测继续至 120 节点，总共预留给探测的额度为 460，原队列仅剩 4,540，复算未解。 |
| 12025 | 原队列 | 模型的现行名单为 `[16, 27, 12]`，联合评分选 27 未解，若选择已晋级的 12 则可解。首步 31 也可解但原名单未晋级。保留领跑首步 16，将 27 换成 31 后，现行联合评分选中 12，整局展开 3,585 节点并解出。将 12 换成 31 时，联合评分仍选 27，整局未解。 |

替换名单和指定终选都使用真实探测与续搜，整局上限各自为 5,000 节点；预算包括已经执行的其他候选探测。诊断使用了已知胜负来选择要复算的计划，结果只用于定位路由和终选机会。下一批拟合及独立验收继续使用新发牌。 [独立复验](../reports/locked_terminal_misses_12001_12050/verification.json)

独立重建核对 13 个原队列、104 个首步、3 个计费后返回原队列的计划、3 个含可解首步的晋级名单和 5 条胜路。两次实跑与独立重建的报告和胜路逐字节一致。

~~~powershell
$source = 'reports/locked_terminal_readout_12001_12050/verification.json'
$primary = 'reports/locked_terminal_misses_12001_12050'
$copy = 'reports/locked_terminal_misses_12001_12050_reproduction'
python -B -m benchmarks.measure_locked_terminal_misses --verification $source --output-dir $copy
python -B -m benchmarks.measure_locked_terminal_misses --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 双向路由训练标签

在新发牌 12051–12550 中实跑 500 局，354 局在首阶段解出。其余 146 局全部从 3,750 节点暂停配对实跑，含现行原队列续搜 90 局和现行模型路由 56 局。为每局采集原队列直接续搜、支付八个 20 节点探测后续搜、支付三晋级候选的 40 节点探测后续搜，以及对应的模型续搜结果。两次探测的整局配额分别占用 160 和 220 节点，留下 4,840 和 4,780 节点给原队列。保存首阶段四个待展开牌面、20 节点八候选信号、40 节点晋级信号和常规终选的两档牌面。 [逐局报告](../reports/bidirectional_route_training_12051_12550/comparison.json) [决策点信号](../reports/bidirectional_route_training_12051_12550/route_signals.jsonl)

| 决策点 | 仅原队列解出 | 仅现行模型终选解出 | 均解出 | 均未解 |
| --- | ---: | ---: | ---: | ---: |
| 首阶段暂停 | 19 | 2 | 1 | 124 |
| 20 节点探测后 | 16 | 2 | 1 | 127 |
| 40 节点探测后 | 16 | 2 | 1 | 127 |

在现行模型路由的 56 局中，直接改走原队列可补回 12435、12511，也会丢掉 12242、12270。支付任一探测开销后切回只补回 12511，仍丢掉这两个模型胜局。在现行原队列路由的 90 局中，一律改走普通模型终选没有增胜，会丢掉 17 个现行胜局。12317、12471 的原队列需要保留直接续搜的预算，两档探测后的剩余额度都不足以解出。 [逐局得失](../reports/bidirectional_route_training_12051_12550/comparison.json)

固定每局现行领跑首步，实跑其余两个晋级位的 1,460 种单搭档替换，全部采用现行联合终选和原整局预算。48 个方案解出，相对每局的未替换模型方案有 24 个增胜方案和 6 个丢胜方案。相对实际路由，替换方案在 8 个未解局找到胜路，其中 6 局原走模型，12250、12307 原走原队列。12250 有 3 个成功的替换方案，12307 有 1 个。这里只记录逐方案胜负，未来选择规则须在隔离的发牌段评价。 [替换名单和开销](../reports/bidirectional_route_training_12051_12550/comparison.json)

独立重建复验 500 次首阶段搜索、146 局成对标签、292 次计费原队列续搜、1,460 次替换和 71 条胜路。报告、决策点信号和胜路逐字节一致，675 项测试通过。12001–12050 和 8951–9000 保持隔离，12551–12600 继续留作独立验收。 [独立复验](../reports/bidirectional_route_training_12051_12550/verification.json)

~~~powershell
$source = 'reports/locked_terminal_misses_12001_12050/verification.json'
$primary = 'reports/bidirectional_route_training_12051_12550'
$copy = 'reports/bidirectional_route_training_12051_12550_reproduction'
python -B -m benchmarks.collect_bidirectional_route_training --verification $source --output-dir $copy
python -B -m benchmarks.collect_bidirectional_route_training --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 历史原队列路由补采

从 9501–12000 五段的三个验收归档取出所有现行原队列路由，逐局核对首阶段、5,000 节点整局额度、展开数和胜负。沿用新发牌段的双向路由采集格式，保存原队列直接续搜与计费续搜、现行模型终选、20 和 40 节点决策信号。对每局八个互异首步独立搜索到 910 节点，记录胜负与胜路。 [逐局结果](../reports/historical_root_training_9501_12000/comparison.json) [决策点信号](../reports/historical_root_training_9501_12000/route_signals.jsonl)

完整三晋级名单的固定探测开销决定了 910 节点续搜上限。对于名单中三个候选在该额度内均未解的替换，三个定额结果足以判定替换未解。名单存在定额可解首步时，实跑现行联合终选以判断是否选中胜步。提前结束的探测按实际开销核对。独立重建复算定额与续搜结果，并在每个使用定额判定的牌局中实跑一个替换名单作交叉核对。

| 补采或对照项 | 结果 |
| --- | --- |
| 历史原队列基线 | 五段共 456 局，复现全部 91 个现行胜局 |
| 普通模型终选 | 解出 10 局，补回 9 局，全量改路丢掉 90 个现行胜局 |
| 探测后切回原队列 | 20 节点探测后保住 80 个现行胜局，40 节点探测后保住 78 个 |
| 固定首步额度 | 3,648 条标签，其中 50 个首步可解 |
| 单搭档替换 | 4,560 个名单，实跑 188 个，用定额结果判定 4,372 个未解 |
| 替换相对原队列 | 93 个方案在 24 个未解局增胜，其中 15 局普通模型终选未解。902 个方案丢胜，涉及全部 91 个现行胜局 |

独立重建核对 456 个首阶段和原队列结果、912 次计费续搜、3,648 个定额首步、188 个替换实跑、448 个定额判定的实跑见证和 299 条胜路。三份报告、决策点信号和胜路逐字节一致，675 项测试通过。 [独立复验](../reports/historical_root_training_9501_12000/verification.json)

~~~powershell
$source = 'reports/bidirectional_route_training_12051_12550/verification.json'
$primary = 'reports/historical_root_training_9501_12000'
$copy = 'reports/historical_root_training_9501_12000_reproduction'
python -B -m benchmarks.collect_historical_root_training --verification $source --output-dir $copy
python -B -m benchmarks.collect_historical_root_training --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付的集中维护复跑了未解局诊断、双向路由采集和历史原队列补采三个核验入口，校验 391 个不同的正式归档引用，清理三个与正式归档逐字节一致的复跑目录，共 380 个文件。README、实验记录和项目交接已同步，维护计数归零。

### 原队列试探门槛六折对照

固定历史五段及新段 12051–12550 中的 546 局现行原队列路由，直接续搜共有 109 个胜局。每轮整段留出，以另外五段拟合和联合校准两道门槛。首阶段用基础进展统计，或再加上四个待展开牌面的冻结编码，判断是否值得做八个 20 节点探测。试探之后，用候选的冻结分差和现行读出，或再加上牌面编码，比较保留原晋级名单、换一个搭档与付费回原队列。每个不同的改动方案从初始牌面实跑，回原队列需要扣除 160 节点探测预算。 [六折结果与实跑记录](../reports/root_probe_gates_9501_12550/comparison.json)

| 首阶段信号 | 20 节点信号 | 试探局数 | 新增胜局 | 丢失现行胜局 |
| --- | --- | ---: | --- | --- |
| 进展统计 | 候选分数 | 57 | 9853 | 11769 |
| 进展统计 | 候选牌面编码与分数 | 55 | 0 | 11769 |
| 进展统计与待展开牌面编码 | 候选分数 | 85 | 9853、10096 | 9734、9984 |
| 进展统计与待展开牌面编码 | 候选牌面编码与分数 | 95 | 10317 | 9734、9984 |

9734 和 9984 付费回原队列仍能解出，已实测的模型名单均未解，两种带队列编码的方案却都选了替换。11769 的付费原队列与所有模型名单均未解，两个仅用首阶段进展统计的方案在支付探测开销后失去原队列胜路。四种方案均未达到保留 109 个现行胜局且至少新增 1 局的入围线。12551–12600 继续留作预锁定方案的独立对照。 [已核验的历史逐局标签](../reports/historical_root_training_9501_12000/comparison.json) [六折读出与门槛](../reports/root_probe_gates_9501_12550/readouts.json)

在全部 26 个已有可解模型方案的未解局中，新增两局的方案有 21 局在首阶段选择直接续搜，进入试探后有 1 局回到了未解的原队列，另有 2 局选中的名单未解。首阶段试探门槛和探测后的计划选择都影响了增胜。 [六折决策](../reports/root_probe_gates_9501_12550/comparison.json)

独立重建六折训练集合、读出、两阶段门槛和 206 个改变的计划。两次实跑与独立复验的报告和参数逐字节一致。另用 800 个带同分的样例穷举核对门槛选择，675 项测试通过。 [独立复验](../reports/root_probe_gates_9501_12550/verification.json)

~~~powershell
$source = 'reports/historical_root_training_9501_12000/verification.json'
$primary = 'reports/root_probe_gates_9501_12550'
$copy = 'reports/root_probe_gates_9501_12550_reproduction'
python -B -m benchmarks.compare_root_probe_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_root_probe_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 原队列试探的两道保护

沿用 546 局、109 个现行胜局和相同六折。两种对照分别使用首阶段进展统计、进展统计与待展开牌面编码，并沿用已核验的 20 节点名单评分。第一道保护在试探前使用冻结队列编码，学习支付 160 节点后会丢失现行胜局的情形。第二道保护读取八个 20 节点牌面的冻结编码及分数范围，通过已实测的整局结果判断是否有模型名单优于付费原队列。单测每道保护，也测试两道同时启用。每折只在另外五段上拟合和选择保护门槛。 [六折与实时决策](../reports/root_probe_protection_9501_12550/comparison.json)

| 原试探信号 | 保护位置 | 试探局数 | 新增胜局 | 丢失现行胜局 |
| --- | --- | ---: | --- | --- |
| 进展统计 | 探测前 | 30 | 0 | 0 |
| 进展统计 | 探测后 | 57 | 9853 | 11769 |
| 进展统计 | 两道 | 30 | 0 | 0 |
| 进展统计与队列编码 | 探测前 | 55 | 10096 | 9984 |
| 进展统计与队列编码 | 探测后 | 85 | 9853、10096 | 9734、9984 |
| 进展统计与队列编码 | 两道 | 55 | 10096 | 9984 |

9734 在队列编码对照加探测前保护时回到直接续搜并获胜。11769 在进展统计对照加探测前保护时也获胜。9984 在队列编码对照的三种保护下仍选未解的模型名单，历史实跑表明付费回原队列可解。26 个已知可增胜发牌中，带队列编码的两道联合保护在 23 局选择直接续搜，在 1 局付费回原队列，在 1 局选错名单，补回 10096。六种方案均未同时满足增胜和保护全部现行胜局。 [逐局保护与门槛](../reports/root_probe_protection_9501_12550/comparison.json)

补做原队列定额搜索以选择下一轮的探测上限。在原本因支付 160 节点而丢失的 13 个现行胜局中，给八个首步各预留 5 节点时，原队列配额 4,960，可解 10 局；各预留 10 节点时，配额 4,920，可解 6 局。11769 在两档均可解。下一轮还需实跑首步预探测与续搜，验证这些配额能在同一整局队列上兑现。 [历史计费标签](../reports/historical_root_training_9501_12000/comparison.json)

独立重建六折两道保护的拟合、门槛和 142 个实跑计划，逐字节复现结果和参数。上一轮四种对照共 206 个改动计划也复跑一致。门槛选择在 1,200 组独立穷举检查中一致，675 项测试全部通过。 [独立复验](../reports/root_probe_protection_9501_12550/verification.json)

~~~powershell
$source = 'reports/root_probe_gates_9501_12550/verification.json'
$primary = 'reports/root_probe_protection_9501_12550'
$copy = 'reports/root_probe_protection_9501_12550_reproduction'
python -B -m benchmarks.compare_root_probe_protection --verification $source --output-dir $copy
python -B -m benchmarks.compare_root_probe_protection --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 原队列的 5 与 10 节点预探测

沿用六段的 546 局原队列路由。首阶段保留原队列，八个首步的独立队列依次到达 5、10 和 20 节点。分别在 5、10 节点停止首步搜索，扣除累计 40、80 节点后回原队列，两条路线的整局上限均为 5,000 节点。继续到 20 节点的方案使用同一批首步队列，只补齐到累计 160 节点，随后沿用现行晋级和终选。保存浅层的待展开牌面、实际展开、冻结分数和现有 20 节点读出在该牌面上的分数。 [逐局预算与胜负](../reports/root_probe_previews_9501_12550/comparison.json) [浅层探测信号](../reports/root_probe_previews_9501_12550/preview_signals.jsonl)

| 各首步的探测上限 | 累计探测配额 | 回程原队列上限 | 保住现行胜局 | 较 20 节点多保住 |
| --- | ---: | ---: | ---: | ---: |
| 5 节点 | 40 | 4,960 | 106 | 10 |
| 10 节点 | 80 | 4,920 | 102 | 6 |
| 20 节点 | 160 | 4,840 | 96 | 0 |

11769、9734、9984 在两档回程都可解。即使每个首步只探测 5 节点，9567、11025、12317 仍会丢失原队列胜路，三局的已有模型名单全部未解。26 个已知可增胜发牌在两档直接回程仍未解，需要由模型分支兑现增胜。复用两档预探测队列继续到 20 节点，逐局复现八个首步的牌面和分数、普通晋级名单、整局配额和终选结果，共复现 11 个普通模型胜局。 [逐局回程与继续结果](../reports/root_probe_previews_9501_12550/comparison.json)

独立重建核对 546 个继续模型的计划、1,092 个付费原队列回程、8,736 个独立浅层开局结果和牌面及 208 条付费回程胜路。两次实跑与独立复验的报告、浅层信号和胜路逐字节一致。678 项测试全部通过。 [独立复验](../reports/root_probe_previews_9501_12550/verification.json)

~~~powershell
$source = 'reports/root_probe_protection_9501_12550/verification.json'
$primary = 'reports/root_probe_previews_9501_12550'
$copy = 'reports/root_probe_previews_9501_12550_reproduction'
python -B -m benchmarks.collect_root_probe_previews --verification $source --output-dir $copy
python -B -m benchmarks.collect_root_probe_previews --compare-to "$copy/comparison.json" --output-dir $primary
~~~

第三个交付后集中复跑原队列试探门槛、两道保护和浅层预探测的核验入口。校验 239 个不同的正式归档引用，清理三个与正式归档逐字节一致的复跑目录，共 214 个文件。README、实验记录和项目交接已同步，维护计数归零。

### 浅层提前回程的六折对照

沿用同一 546 局和六个完整留出发牌段。首阶段读出使用原队列待展开牌面，比较浅层探测费用会丢失的现行胜局与模型已知可补回的未解局。在 5 或 10 节点时读出八个首步的牌面与分数，比较实测的浅层回程胜负与可解模型名单。继续到 20 节点时复用已核验的候选名单评分，实跑保留原名单、单搭档替换或支付完整探测费用后回原队列。每折用另外五段联合校准三个决策点，训练时先满足保住现行胜局，再最大化增胜，并在同分时减少试探和深探次数。 [六折逐局结果](../reports/root_preview_gates_9501_12550/comparison.json)

| 浅层探测 | 20 节点名单信号 | 试探局数 | 浅层回程局数 | 新增胜局 | 丢失现行胜局 |
| --- | --- | ---: | ---: | --- | ---: |
| 5 节点 | 候选分数 | 217 | 170 | 9853、10154 | 4 |
| 5 节点 | 候选分数与牌面编码 | 287 | 226 | 10096、10317 | 6 |
| 10 节点 | 候选分数 | 174 | 91 | 9853 | 2 |
| 10 节点 | 候选分数与牌面编码 | 190 | 81 | 10096、10317 | 6 |

5 节点配候选分数的方案丢失的四个现行胜局分属两个环节。11025、12317 在浅层付款后已无回程胜路，9734、11138 在浅层回程可解却继续选择了未解名单。四种方案都试探了 11025，在回程时丢掉该局。5 节点配候选分数的方案对 26 个已知可增胜局直接续搜 13 局、浅层回程 9 局、选错名单 2 局、补回 2 局。四种方案均未满足保住 109 个现行胜局且新增至少 1 局的入围线，12551–12600 继续留作锁定方案后的独立对照。 [逐阶段决策与归因](../reports/root_preview_gates_9501_12550/comparison.json)

独立重建核对了六折拟合、三个门槛、546 局留出和 623 个实跑计划，报告及读出逐字节一致。原 20 节点门槛的 206 个改动计划也通过回归复验。用 990 组含同分的样例独立穷举核对三阶段门槛，678 项测试通过。 [独立复验](../reports/root_preview_gates_9501_12550/verification.json)

~~~powershell
$source = 'reports/root_probe_previews_9501_12550/verification.json'
$primary = 'reports/root_preview_gates_9501_12550'
$copy = 'reports/root_preview_gates_9501_12550_reproduction'
python -B -m benchmarks.compare_root_preview_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_root_preview_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 探测前的原队列分流

在首阶段暂停时决定整局路线。两种入口特征分别读取原队列待展开牌面，以及在同一特征上加入八个候选首步牌面的冻结估值与编码。后者只生成牌面和评分。直接续搜仍使用 5,000 节点整局上限。选择模型后才开始八个首步的 20 节点探测，再按候选分数或分数加牌面编码选择三晋级名单。

继续使用六段、546 局的完整发牌段留出。每个外折的五个训练段再各留出一次，用余下四段拟合名单评分。在内折实际选中的名单上读取已核验的整局胜负，和原队列的胜负配对训练分流。入口门槛只在外折的五段训练局上校准，先保住所有原队列胜局，再增加胜局，并在增胜相同时减少改路。外折名单评分重新用五段拟合，外折验证段始终隔离。 [内外折训练清单与读出](../reports/preprobe_root_gates_9501_12550/readouts.json)

| 入口特征 | 名单特征 | 改走模型 | 新增胜局 | 丢失现行胜局 |
| --- | --- | ---: | --- | --- |
| 原队列 | 候选分数 | 56 | 9853、10096、10317 | 9734、9984、10872 |
| 原队列 | 分数与牌面编码 | 42 | 无 | 9547、9734、10872 |
| 原队列及首步牌面 | 候选分数 | 67 | 9853、10096、10317 | 10103、10799、10872 |
| 原队列及首步牌面 | 分数与牌面编码 | 60 | 10096 | 10872 |

172 个不同整局计划中，模型改路全部实跑，另实跑复核五个重点发牌上的直接续搜。四种方案均在 11025、11138、11769 直接续搜并取胜。加入首步牌面的两种方案还保住了 9734 和 9984。四种方案均把 10872 交给模型，现行原队列在该局可以取胜。26 个已知可增胜局中，首步牌面配编码只将 9853、10096、10384 交给模型，实际名单补回 10096。所有方案均未同时保住 109 胜并新增至少一局，12551–12600 继续留作锁定方案后的独立对照。 [逐局预算、路线与名单](../reports/preprobe_root_gates_9501_12550/comparison.json)

两份独立运行的报告与读出逐字节一致。核验入口重新拟合六个外折和 30 个内折，复验 172 个整局计划，并检查留出段与保留发牌隔离。原 20 节点门槛的 206 个计划也通过回归复验，报告逐字节一致。用 1,000 组含同分样例另外穷举门槛，678 项测试通过。 [独立复验](../reports/preprobe_root_gates_9501_12550/verification.json)

~~~powershell
$source = 'reports/root_preview_gates_9501_12550/verification.json'
$primary = 'reports/preprobe_root_gates_9501_12550'
$copy = 'reports/preprobe_root_gates_9501_12550_reproduction'
python -B -m benchmarks.compare_preprobe_root_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_preprobe_root_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 原队列优先的两档预算

在同一批 546 局中，把首阶段保留的原队列续到 4,500 与 4,700 节点。原队列已经解出时就结束。未解时逐个用剩下的 500 或 300 节点实跑原八个候选首步，测量只走一个首步时的上界。模型名单方案先给八个首步各 20 节点，再沿用冻结领头与两个搭档，分别在 40、120 或 40、60 节点进行联合评分。支付其他队列的探测费用后，完整名单的终选队列累计上限分别是 160 与 80 节点。

每个未解局实跑现行名单。单搭档替换在名单中至少一个候选可在相应终选上限内解出时全程实跑。其余替换由定额结果判定。每局的首个替换若由定额判负，核验时另行实跑检查。报告分别计数原队列提前解出的现行胜局、剩余额度可以挽回的现行胜局，以及当前未解局中的预算内胜路。 [发牌段、整局预算与结果](../reports/root_first_budget_9501_12550/comparison.json)

| 原队列上限 | 原队列已解 | 尚未解出的现行胜局 | 单首步实跑 | 现行名单实跑 | 任何模型新增胜局 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,500 | 80 | 29 | 3,728 次，500 节点 | 466 | 0 |
| 4,700 | 93 | 16 | 3,624 次，300 节点 | 453 | 0 |

10872 在两档均由原队列解出，9984 到 4,700 节点时解出。11025、11138 和 11769 在两档均无预算内胜路。此前能改路补回的 9853、10096、10317，在已验证候选中至少需要 838、848、799 个累计节点，两档的剩余额度均不足。两档共实跑 7,352 个单首步额度和 7,352 个名单终选额度，9,190 个替换名单由对应终选额度判负。没有训练或锁定这两档的分流模型。 [逐局结果](../reports/root_first_budget_9501_12550/cases.jsonl) [历史候选胜路](../reports/historical_root_training_9501_12000/comparison.json)

独立冷跑复验了 1,092 次原队列检查点、14,704 个候选定额结果、919 个现行名单和 93 条胜路。9,190 个替换名单的定额推断全部核对，其中 919 个另行实跑。报告、逐局结果、牌面快照及 trace 全部逐字节一致，678 项测试通过。 [独立复验](../reports/root_first_budget_9501_12550/verification.json)

用既有胜路的累计生成数反查更早的原队列上限。4,100、4,200、4,300 节点预计分别提前保住 36、47、64 个现行胜局。按已核验的首步胜路，剩余的 900、800、700 节点分别至少允许在 33、13、4 个现行未解局找到单首步路径。该计数用于确定下一轮采集额度，采集完成后再按发牌段验证实际选中的首步。 [历史原队列补采](../reports/historical_root_training_9501_12000/comparison.json) [新段双向路由标签](../reports/bidirectional_route_training_12051_12550/comparison.json)

~~~powershell
$source = 'reports/preprobe_root_gates_9501_12550/verification.json'
$primary = 'reports/root_first_budget_9501_12550'
$copy = 'reports/root_first_budget_9501_12550_reproduction'
python -B -m benchmarks.measure_root_first_budget --verification $source --output-dir $copy
python -B -m benchmarks.measure_root_first_budget --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 较早切换的单首步训练标签

对六段共 546 局原队列路由，单独实测原队列在 4,100、4,200、4,300 节点的搜索结果和待展开牌面。同一局的八个候选首步保持原冻结名单次序，每个候选分别独享余下的 900、800、700 节点。候选记录保留原始着法、对称类、冻结估值和价值排名，未支付探测额度的评分可由同一牌局和着法复现。 [逐局牌面和首步标签](../reports/root_first_single_openings_9501_12550/cases.jsonl)

历史 456 局沿用相同首步、深度和去对称规则下的 910 节点完整标签。已有胜局实跑最小额度和低一节点的边界，并对照原胜路。已有未解局在同一确定性搜索的较低额度也未解，核验时逐局另外实跑一个未解候选。新段 90 局将八个候选都从 700 节点续到 800 和 900，核验时用三个固定上限独立重跑。 [采集范围、预算和统计](../reports/root_first_single_openings_9501_12550/comparison.json)

| 原队列上限 | 单首步上限 | 原队列提前解出 | 有可解候选的现行未解局 | 有可解候选的剩余现行胜局 | 冻结融合首选命中新增机会 | 冻结价值首选命中新增机会 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,100 | 900 | 36 | 34 | 4 | 5 | 7 |
| 4,200 | 800 | 47 | 13 | 2 | 0 | 2 |
| 4,300 | 700 | 64 | 4 | 1 | 0 | 0 |

两种冻结首选都未补回任何尚未提前解出的现行胜局。如果一律改路，三档分别损失 73、62、45 个现行胜局。900 节点档的 34 个新增机会中，两种冻结首选合计覆盖 10 局。16 局的首个可解候选排在原名单第 4 至第 7 位。新发现的 12484 可由首步 10 解出，至少需要 890 节点。900、800、700 节点三档分别有 53、20、6 个首步胜负标签为胜。下一轮同时考察首步打分和是否改路，原队列未提前解出时保留直接续到 5,000 节点的选项。 [六段结果和候选名单](../reports/root_first_single_openings_9501_12550/comparison.json)

独立重建复验了 1,638 个原队列检查点、13,104 个首步定额标签、56 个最小额度边界和 120 条胜路，正式归档逐字节一致。上一轮预算的四个代表局也复查了未指定新额度时的结果和牌面。678 项测试通过。 [独立复验](../reports/root_first_single_openings_9501_12550/verification.json)

~~~powershell
$source = 'reports/root_first_budget_9501_12550/verification.json'
$primary = 'reports/root_first_single_openings_9501_12550'
$copy = 'reports/root_first_single_openings_9501_12550_reproduction'
python -B -m benchmarks.collect_root_first_single_openings --verify --output-dir $primary
python -B -m benchmarks.collect_root_first_single_openings --verification $source --output-dir $copy
~~~

### 单首步评分与改路的六段对照

在 4,100、4,200、4,300 节点三个原队列检查点，比较冻结融合首选、冻结价值首选和有监督的价值评分，共九种方案。前者取现行冻结名单第一位，第二种取八个首步牌面的最高冻结估值。有监督的读出结合冻结估值、候选位置、价值排名与冻结牌面编码，以对应单首步额度内的胜负拟合。原队列在检查点已经解出时直接返回胜局。

对每个外折，把另外五段轮流留出一段。用余下四段拟合价值读出并实际挑选内折首步，把选中首步的整局胜负与原队列的 5,000 节点结果配对，校准外折的改路门槛。门槛读取原队列的牌面和基础牌进度，以及选中首步的冻结估值与排名。训练时先保住全部原队列胜局，再最大化增胜，并在并列时减少改路。外折所有改路都在原队列检查点重算分数，单独实跑选中的首步和原队列基线。 [外折和内折发牌清单](../reports/root_first_single_opening_gates_9501_12550/readouts.json)

| 单首步额度 | 首步评分 | 改路局数 | 新增胜局 | 丢失现行胜局 |
| ---: | --- | ---: | --- | --- |
| 900 | 冻结融合 | 80 | 9853、10096 | 10314 |
| 900 | 冻结价值 | 95 | 无 | 10314 |
| 900 | 监督价值 | 44 | 9853 | 无 |
| 800 | 冻结融合 | 0 | 无 | 无 |
| 800 | 冻结价值 | 17 | 无 | 无 |
| 800 | 监督价值 | 41 | 11643 | 12471 |
| 700 | 冻结融合 | 0 | 无 | 无 |
| 700 | 冻结价值 | 0 | 无 | 无 |
| 700 | 监督价值 | 17 | 无 | 10314、12471 |

900 节点档的监督价值评分在 34 个潜在增胜局中选中两个可解首步，分别是 9853 和 10096。门槛在 9853 选择首步 4 并解出，10096 续搜原队列后仍未解。该门槛还把 10317、12307 交给模型，两局均未选中可解首步。两种冻结评分分别能选中 5、7 个潜在增胜局，接入各自门槛后都丢失 10314。仅 4,100 加 900 的监督价值方案保住全部 109 个现行胜局且增胜，已用六段发牌重拟合并锁定参数。锁定门槛使用六段留出时选中首步的结果进行校准。 [逐局选择、预算和胜负](../reports/root_first_single_opening_gates_9501_12550/comparison.json) [锁定读出](../reports/root_first_single_opening_gates_9501_12550/readouts.json)

独立重建复验了 6 个外折、30 个内折、546 局和 534 个整局计划，其中 277 个计划切换到单首步。报告与读出逐字节一致。另从导出文件恢复四个代表局涉及的读出，逐项核对首步选择和门槛分数。678 项测试通过。 [独立复验](../reports/root_first_single_opening_gates_9501_12550/verification.json)

~~~powershell
$source = 'reports/root_first_single_openings_9501_12550/verification.json'
$primary = 'reports/root_first_single_opening_gates_9501_12550'
$copy = 'reports/root_first_single_opening_gates_9501_12550_reproduction'
python -B -m benchmarks.compare_root_first_single_opening_gates --verify --output-dir $primary
python -B -m benchmarks.compare_root_first_single_opening_gates --verification $source --output-dir $copy
~~~

### 锁定单首步分流的 50 局独立对照

在 12551–12600 上逐局实跑现行路线和锁定路线。两侧使用相同的 3,750 节点首阶段规则，各自按最多 5,000 节点记账。首阶段结束的牌局与首阶段转入现行模型的牌局沿用现行搜索。首阶段走原队列时，锁定方案最多先续到 4,100 节点。仍未解时用锁定的价值评分和门槛，决定继续原队列还是把 900 节点交给选中的首步。对照读取六段留出后锁定的张量，拟合发牌、既有观察发牌与本批发牌保持隔离。 [锁定参数与逐局预算](../reports/locked_root_first_single_opening_12551_12600/comparison.json)

两套方案均解出同样的 33 局。31 局在首阶段解出，12553 由原队列续搜解出，12569 由现行模型分支解出。九局进入 4,100 节点门槛，其中仅 12551 改走首步 32。该首步用完 900 节点仍未解，该局展开由 3,603 降到 3,414，50 局总展开由 91,048 降到 90,859。锁定方案保住了全部胜局，新增胜局为零，未通过桌面试用门槛。 [两侧胜负、评分和路线](../reports/locked_root_first_single_opening_12551_12600/comparison.json)

两份整局报告和独立冷跑逐字节一致。复验覆盖两侧共 100 条整局路线、9 个门槛分数和 33 条胜路。用既有双向路由入口复核原队列和模型分支各两个代表局。另将共享后的首步特征提取入口与训练归档中的 4,368 个候选逐条对齐，恢复 9853 的留出读出并核对首步和门槛分数。678 项测试通过。 [独立核验](../reports/locked_root_first_single_opening_12551_12600/verification.json)

~~~powershell
$source = 'reports/root_first_single_opening_gates_9501_12550/verification.json'
$primary = 'reports/locked_root_first_single_opening_12551_12600'
$copy = 'reports/locked_root_first_single_opening_12551_12600_reproduction'
python -B -m benchmarks.compare_locked_root_first_single_opening --verification $source --output-dir $copy
python -B -m benchmarks.compare_locked_root_first_single_opening --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 独立单首步分流的 17 个未解局

从 12551–12600 的独立对照中取两侧均未解的 17 局，其中原队列路由 8 局，现行模型路由 9 局。逐局重放两侧的原结果，再实跑 5,000 节点原队列和八个原候选首步在 700、800、900、910 节点下的结果。910 节点是现行模型完整支付首探测和晋级费用后的终选队列上限。 [逐局诊断与预算](../reports/locked_root_first_misses_12551_12600/comparison.json)

现行晋级仍由冻结领头加两个搭档组成。替换一个搭档后，若完整名单至少包含一个能在终选上限内解出的候选，则全程实跑相应模型路线。可由定额结果判负的名单仍保留记录，独立复验每局至少实跑一种可判负的替换。对原队列路由保留锁定门槛分数、提议首步及 900 节点内的可解首步，用来区分改路判断与首步选择。整批 50 局继续作为观察资料。

17 个原队列和 136 个首步实跑后均未解，四档共有 544 个首步定额结果。常规晋级也未解，170 个单搭档替换名单在 910 节点上限内均无可解候选。12551 的锁定门槛分数约为 2.988，高于 2.544 的门槛。它选中的首步 32 与其余七个首步在 900、910 节点下都未解。另七个直接续搜的门槛局也没有 900 节点内的可解候选。 [预算、晋级名单与门槛分数](../reports/locked_root_first_misses_12551_12600/comparison.json)

独立冷跑重现了 17 个原队列和全部 544 个定额结果，并逐局实跑一个按额度判负的替换名单。两次采集和冷跑报告逐字节一致，678 项测试全部通过。 [独立复验](../reports/locked_root_first_misses_12551_12600/verification.json)

按生成合法着法后牌面的去对称键盘点，17 局的 585 个合法首步分属 177 个对称类。其中 41 个类从未进入现行八首步名单，分布在 15 局，12551 有四个。下一轮将覆盖全部未试过的 449 个实际着法，分别查明遗漏对称类与同类其他坐标在对应预算内是否有胜路。

~~~powershell
$source = 'reports/locked_root_first_single_opening_12551_12600/verification.json'
$primary = 'reports/locked_root_first_misses_12551_12600'
$copy = 'reports/locked_root_first_misses_12551_12600_reproduction'
python -B -m benchmarks.measure_locked_root_first_misses --verification $source --output-dir $copy
python -B -m benchmarks.measure_locked_root_first_misses --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 未解局的全部合法首步

逐局枚举首步的真实着法坐标，沿用现行搜索顺序和首步深度，并在后续队列启用对称去重。这一步仍实跑同类其他坐标，以覆盖搜索顺序受牌面位置影响的可能性。记录着法的对称类、冻结动作排名、冻结价值排名和融合排名。所有发牌继续作为观察资料。 [逐着法结果](../reports/locked_root_first_all_openings_12551_12600/comparison.json)

17 局共有 585 个合法首步，分属 177 个对称类。沿用 136 个原名单着法的两个已核验结果。新增实跑的 449 个着法中，330 个与名单内着法同类，119 个分属 41 个名单外的对称类。900 和 910 节点两档均无可解着法。12551 的 36 个合法首步均未解，名单外的对称类为 3、4、10、12，包含 16 个实际着法。 [全部额度与对称类汇总](../reports/locked_root_first_all_openings_12551_12600/comparison.json)

两次采集与独立冷跑的报告逐字节一致。复验重跑了 898 个新增定额结果，逐条核对沿用的 272 个结果，并每局选一个原名单着法在两档重新实跑。另用两个历史胜路复核跨过 900 节点时的最小获胜上限，678 项测试通过。 [独立核验](../reports/locked_root_first_all_openings_12551_12600/verification.json)

~~~powershell
$source = 'reports/locked_root_first_misses_12551_12600/verification.json'
$primary = 'reports/locked_root_first_all_openings_12551_12600'
$copy = 'reports/locked_root_first_all_openings_12551_12600_reproduction'
python -B -m benchmarks.measure_locked_root_first_all_openings --verification $source --output-dir $copy
python -B -m benchmarks.measure_locked_root_first_all_openings --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 未解局的额度与搜索顺序对照

沿用独立对照的 17 个未解局和全部 585 个合法首步。原牌面用低牌压埋优先顺序实跑 5,000 节点，与默认原队列的同额结果配对。每个首步实跑默认顺序 1,250 节点，以及低牌压埋优先顺序 910、1,250 节点。默认顺序 910 节点的结果来自上一交付。1,250 节点对应 3,750 节点首阶段之后的全部剩余额度。测试每个首步时将剩余额度全部给这个队列，不计其他首步的探测。 [逐局预算与胜路](../reports/locked_root_first_search_priorities_12551_12600/comparison.json)

对所有找到的胜路，在最小额度和低一节点处独立验证。首步胜路保留其着法前缀、搜索顺序及最小节点上限。原牌面、同额首步和扩大额度的首步分别统计。17 局继续作为观察数据。

| 搜索条件 | 有胜路的牌局 | 可解着法数 |
| --- | --- | ---: |
| 原牌面，低牌压埋优先，5,000 节点 | 12575、12583、12594 | — |
| 单首步，默认顺序，910 节点 | 无 | 0 |
| 单首步，低牌压埋优先，910 节点 | 无 | 0 |
| 单首步，默认顺序，1,250 节点 | 12560、12562、12575、12584、12594 | 36 |
| 单首步，低牌压埋优先，1,250 节点 | 12575 | 10 |

低牌压埋优先的三条原牌面胜路分别至少需要 2,192、4,825、3,595 节点。12583 只在这次的原牌面换顺序测试中解出。1,250 节点条件下的两种顺序共找到 41 个不同首步，其中 5 个两种顺序都可解，另有 5 个只由低牌压埋优先解出，均出自 12575。12551 在所有新测条件下仍未解。 [最小额度轨迹与逐局坐标](../reports/locked_root_first_search_priorities_12551_12600/comparison.json)

默认顺序在 1,250 节点找到胜路的五局中，原八首步名单分别已经包含至少一条胜路。三个现行模型未解局中，冻结融合首选和冻结价值首选都只命中 12560，选中的首步 8 最少需要 1,017 节点。12562 和 12594 都需要另选首步才可解。 [首步结果和名单身份](../reports/locked_root_first_search_priorities_12551_12600/comparison.json)

两次采集和独立冷跑的报告逐字节一致。复验核对了 34 个原牌面结果、1,755 个新增首步定额结果和 49 条最小额度胜路，并关联 585 个已有的 910 节点默认顺序结果。678 项测试通过。 [独立核验](../reports/locked_root_first_search_priorities_12551_12600/verification.json)

~~~powershell
$source = 'reports/locked_root_first_all_openings_12551_12600/verification.json'
$primary = 'reports/locked_root_first_search_priorities_12551_12600'
$copy = 'reports/locked_root_first_search_priorities_12551_12600_reproduction'
python -B -m benchmarks.measure_locked_root_first_search_priorities --verification $source --output-dir $copy
python -B -m benchmarks.measure_locked_root_first_search_priorities --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 单首步全额与换顺序的新 50 局对照

在新发牌 12601–12650 上对照四种固定方案。现行方案使用 3,750 节点首阶段及现行分流。低牌压埋优先从原牌面开始，整局使用 5,000 节点。两个单首步方案保留现行首阶段结束和原队列续搜，在现行模型分支把 1,250 节点全部给冻结融合首选或冻结价值首选。早胜和原队列结果可共用，同一候选在两个方案中被选中时共用该预算内的实跑。 [四种方案的逐局结果](../reports/full_budget_opening_transfer_12601_12650/comparison.json)

模型路由上的八个标准首步另外在 910、1,250 节点下逐个实跑并验证最小胜路额度。整局结果只计所选首步的额度和实际展开。两档的候选胜路可作为比较预算与选择的依据，整批发牌与拟合保留隔离。

| 固定方案 | 解出 | 相对现行方案新增 | 丢失现行胜局 | 总展开 |
| --- | ---: | ---: | ---: | ---: |
| 现行方案 | 36 | 0 | 0 | 77,877 |
| 低牌压埋优先原牌面 | 23 | 2 | 15 | 114,165 |
| 冻结融合首选独享额度 | 36 | 0 | 0 | 79,408 |
| 冻结价值首选独享额度 | 36 | 0 | 0 | 79,430 |

现行方案在首阶段解出 35 局、原队列续搜解出 1 局，另有 8 个原队列续搜和 6 个现行模型分支未解。低牌压埋优先补回 12615、12631。两种冻结首选在六个模型分支都未解。 [逐局胜负与展开](../reports/full_budget_opening_transfer_12601_12650/comparison.json)

六个模型路由的 48 个候选在 910 节点下全部未解，提升到 1,250 节点后，12606 的首步 5 和 12631 的首步 24、28 解出。最小额度分别为 1,098、1,211、1,029。12606 的首步 5 未进现行晋级名单，两种冻结方案均选首步 19。12631 的两个可解首步均已进现行名单，两种冻结方案均选首步 12。 [候选覆盖、分数和胜路](../reports/full_budget_opening_transfer_12601_12650/comparison.json)

独立冷跑重现 200 个逐局方案结果、96 个候选定额结果和 62 条去重胜路。两份采集报告及冷跑报告逐字节一致，678 项测试通过。 [独立核验](../reports/full_budget_opening_transfer_12601_12650/verification.json)

~~~powershell
$source = 'reports/locked_root_first_search_priorities_12551_12600/verification.json'
$primary = 'reports/full_budget_opening_transfer_12601_12650'
$copy = 'reports/full_budget_opening_transfer_12601_12650_reproduction'
python -B -m benchmarks.compare_full_budget_opening_transfer --verification $source --output-dir $copy
python -B -m benchmarks.compare_full_budget_opening_transfer --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 模型分支的 1,250 节点首步训练标签

沿用 9501–12000 的五个历史发牌段和 12051–12550 的新段。只取已核验的 357 个模型路由，逐局把原八个候选首步从 910 节点续到 1,250 节点。历史五段把八个候选的 910 节点结果逐条对回旧档。新段核对原晋级、原终选及其 910 节点结果，并补齐其余候选。保留现行整局胜负、分配额度、实际展开与胜路，供后续用增胜与丢胜约束评分。 [逐局标签与现行结果](../reports/full_budget_model_openings_9501_12550/cases.jsonl)

每个候选保存冻结状态估值、原名单位置、冻结价值排名及走出首步后牌面的冻结编码。这些量可在搜索前计算。胜路记录最小累计生成节点上限。训练资料与已经观察的发牌段以及 `12651–12700` 独立保留段隔离。 [训练段与保留发牌](../reports/full_budget_model_openings_9501_12550/comparison.json)

| 候选额度 | 可解首步 | 至少一个首步可解的牌局 |
| ---: | ---: | ---: |
| 910 | 70 | 41 |
| 1,250 | 195 | 114 |

1,250 节点让另外 73 局出现可解首步。六段中现行方案共解出 9 局，另外 105 局在 1,250 节点有可解候选。如果直接采用冻结融合首选，可补回 19 局并丢掉 11164、11181、11511。冻结价值首选可补回 23 局并丢掉 11164、12242、12270。两个规则均保住 6 个现行胜局。六段分别有 15、18、17、15、14、26 个潜在增胜局。同一局内一胜一负的候选共 1,105 对，任意留出两段后仍有至少 631 对。 [各段覆盖和冻结首选结果](../reports/full_budget_model_openings_9501_12550/comparison.json)

独立冷跑重现了 5,712 个定额结果及 195 条最小额度胜路。2,408 个历史候选结果和 56 个新段现行终选结果均与既有 910 节点归档精确一致。汇总、逐局标签、冻结编码和 trace 逐字节一致，678 项测试通过。 [独立核验](../reports/full_budget_model_openings_9501_12550/verification.json)

~~~powershell
$source = 'reports/full_budget_opening_transfer_12601_12650/verification.json'
$primary = 'reports/full_budget_model_openings_9501_12550'
$copy = 'reports/full_budget_model_openings_9501_12550_reproduction'
python -B -m benchmarks.collect_full_budget_model_openings --verify --output-dir $primary
python -B -m benchmarks.collect_full_budget_model_openings --verification $source --output-dir $copy
~~~

### 模型分支全额首步评分的六段对照

在六段、357 个现行模型路由上比较冻结融合、冻结价值和成对训练的价值评分。成对训练从冻结价值读出初始化，只用同一局中一胜一负的候选更新线性读出，训练标签为 1,250 节点内是否解出。切换门槛分别比较原队列进度与冻结首步分数，以及加入原队列待展开牌面编码的输入。进入模型分支后先完成上述决定。允许切换时把剩余的 1,250 节点全给选中的首步，否则使用三级探测。 [模型与门槛的内外折参数](../reports/full_budget_model_opening_gates_9501_12550/readouts.json)

每个外折的训练段再轮流留出一个内折。门槛只使用内折选中的首步和现行整局结果，按发牌计算互斥胜负，训练门槛先满足保住现行胜局，再尽量增胜。完整实跑所有改路，并复核全部现行胜局。12651–12700 留给锁定后的独立对照。 [逐局评分与预算](../reports/full_budget_model_opening_gates_9501_12550/comparison.json)

| 门槛输入 | 首步评分 | 改路 | 现行未解局中新增 | 丢失现行胜局 |
| --- | --- | ---: | ---: | ---: |
| 搜索进度及冻结分数 | 冻结融合 | 293 | 16 | 3 |
| 搜索进度及冻结分数 | 冻结价值 | 314 | 20 | 1 |
| 搜索进度及冻结分数 | 成对价值 | 239 | 7 | 3 |
| 再加待展开牌面编码 | 冻结融合 | 316 | 14 | 3 |
| 再加待展开牌面编码 | 冻结价值 | 319 | 19 | 1 |
| 再加待展开牌面编码 | 成对价值 | 271 | 9 | 4 |

成对价值评分在 235 局选中了与冻结价值不同的首步。每局都走它的首选时，可独立补回 17 局，损失 4 个现行胜局。两套冻结价值门槛都只丢失 12270：该局只有首步 27 在额度内可解，最少需要 691 节点，两套门槛都放行了首步 1。六套方案均未同时保住 9 个胜局并增胜。 [逐局选择与胜负](../reports/full_budget_model_opening_gates_9501_12550/comparison.json)

按已验收的最小节点上限反查，若先付八个首步各 20 节点，再把剩余额度给选中的队列，其累计上限是 1,110 节点。该上限覆盖 80 个现行未解局。12270 的可解首步 27 在 20 节点时同时为冻结价值及现行读出的首选。当前结果中的两个探测前冻结首选在 118 局一致，包含 9 个新增胜局且无丢胜。这条一致规则用作下一轮预定对照。 [最小胜路额度](../reports/full_budget_model_openings_9501_12550/cases.jsonl) [20 节点信号](../reports/bidirectional_route_training_12051_12550/route_signals.jsonl)

独立冷跑重现了 6 个外折、30 个内折和 1,087 条整局计划。其中 730 条为定额单首步计划，其余为重跑的现行模型路线。两次采集与独立重建的报告和读出逐字节一致。从导出参数恢复 4 个代表局的 24 个决定，得到了完全一致的首步选择和门槛分数。678 项测试通过。 [独立核验](../reports/full_budget_model_opening_gates_9501_12550/verification.json)

~~~powershell
$source = 'reports/full_budget_model_openings_9501_12550/verification.json'
$primary = 'reports/full_budget_model_opening_gates_9501_12550'
$copy = 'reports/full_budget_model_opening_gates_9501_12550_reproduction'
python -B -m benchmarks.compare_full_budget_model_opening_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_full_budget_model_opening_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 共享首步探测后的模型分支切换

沿用六段中 357 个现行模型分支。所有八个候选首步先各探测到 20 节点，合计占用 160 节点。此时可以按现行顺序晋级和终选，也可以让一个原队列直接占用剩余的 1,090 节点，使这个队列累计达到 1,110 节点。加上 3,750 节点的首阶段，两条路线共用 5,000 节点整局上限。以已验收的最小胜路额度核对 1,110 节点标签。

对照 20 节点冻结价值，以及从冻结价值头初始化、按局比较胜负首步的线性读出。两个切换门槛都使用实际留出的首选与现行结果，输入为首阶段收牌进度、20 节点冻结分数及首选位置。外折整段留出，五个训练段再逐段内留出；门槛用内留出的路线胜负拟合和定阈。另实跑上轮探索后固定的冻结融合与冻结价值一致规则；一致时在任何首步探测前将 1,250 节点给共同的首选。同一批发牌上的这条对照是探索结果的实跑复核。12651–12700 保留为后续独立发牌。

| 策略 | 改路 | 新增胜局 | 丢失现行胜局 |
| --- | ---: | ---: | ---: |
| 20 节点冻结价值与切换门槛 | 269 | 14 | 0 |
| 20 节点成对价值与切换门槛 | 294 | 17 | 2 |
| 探测前两个冻结首选一致 | 118 | 9 | 0 |

1,110 节点覆盖 80 个现行未解局。两种 20 节点评分在 168 局选了不同首步。冻结价值在 9501–10000 这一外折的训练样本没有出现会丢失现行胜局的案例，门槛按规则全部沿用现行路线。成对价值的门槛丢失 9502 和 10405。冻结价值是唯一入围的共享探测方案，按六段留出首选拟合并锁定门槛，阈值为 `-0.48301684856414795`，包含八项进度与分数输入。 [逐局选择和预算](../reports/shared_first_probe_model_gates_9501_12550/comparison.json) [拟合分组与锁定系数](../reports/shared_first_probe_model_gates_9501_12550/readouts.json)

12270 的两个 20 节点评分都把唯一可解的首步 27 排在首位，最小额度为 691 节点。两种门槛在该外折均沿用现行晋级和终选，实跑仍通过首步 27 解出。探测前的冻结融合选择 27，冻结价值选择 1，一致规则也沿用现行路线。

两次实跑重现 895 条整局计划，包括 338 条现行路线、439 条共享探测后续跑和 118 条探测前切换。从导出的系数恢复六段各一个代表局，复现全部选择和门槛分数。另逐条回放了 48 条不同的归档胜路，680 项测试通过。 [独立冷跑核验](../reports/shared_first_probe_model_gates_9501_12550/verification.json)

~~~powershell
$source = 'reports/full_budget_model_opening_gates_9501_12550/verification.json'
$primary = 'reports/shared_first_probe_model_gates_9501_12550'
$copy = 'reports/shared_first_probe_model_gates_9501_12550_reproduction'
python -B -m benchmarks.compare_shared_first_probe_model_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_shared_first_probe_model_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 锁定共享首步门槛的 50 局独立对照

在预留的 12651–12700 上从各自初始牌面实跑现行与锁定方案。锁定方案读取六段对照导出的门槛，整批发牌都与拟合隔离。两侧采用同一 3,750 节点首阶段、初始分流和 5,000 节点整局上限。只在进入现行模型分支并取得八个 20 节点暂停后评分。门槛放行时，所选原队列累计可用 1,110 节点；其余情况沿用现行晋级和终选。逐局记录门槛分数、原首步、最终选择、胜负和实际展开。

两个方案解出完全相同的 35 局，现行共展开 76,581 节点，锁定方案共展开 77,629 节点。六个模型分支都评分并改路，六局均未解。额外 1,048 次展开全部发生在改路局。其余 44 局的路线、结果、胜路和展开节点一致。这批发牌的新增胜局为零，未达到桌面试用条件。 [逐局结果](../reports/locked_shared_first_probe_model_gates_12651_12700/comparison.json)

| 发牌 | 现行首步 | 锁定首步 | 增加的展开节点 |
| --- | ---: | ---: | ---: |
| 12666 | 8 | 21 | 106 |
| 12688 | 23 | 37 | 64 |
| 12691 | 24 | 28 | 102 |
| 12692 | 14 | 1 | 179 |
| 12695 | 29 | 20 | 473 |
| 12699 | 31 | 7 | 124 |

逐局复核了 100 条整局路线、48 个独立定额的首步暂停、6 个门槛决定及 35 条不同胜路。两次实跑和独立冷跑的报告与胜路逐字节一致，680 项测试通过。12651–12700 纳入观察集，供诊断使用并继续与拟合隔离。 [独立核验](../reports/locked_shared_first_probe_model_gates_12651_12700/verification.json)

~~~powershell
$source = 'reports/shared_first_probe_model_gates_9501_12550/verification.json'
$primary = 'reports/locked_shared_first_probe_model_gates_12651_12700'
$copy = 'reports/locked_shared_first_probe_model_gates_12651_12700_reproduction'
python -B -m benchmarks.compare_locked_shared_first_probe_model_gates --verification $source --output-dir $copy
python -B -m benchmarks.compare_locked_shared_first_probe_model_gates --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 共享首步门槛切换后的六个未解局

按 50 局报告锁定六个切换局，逐局复跑现行与锁定路线，再用原八个候选首步分别核对 910、1,110 和 1,250 节点的固定额度结果。三档均采用默认搜索顺序，单个候选的额度只计其自身队列。910 节点对应现行终选，1,110 节点对应共享探测后的续跑，1,250 节点对应探测前将首阶段的余额全给一个队列。逐一重放最小额度胜路，核对八个首步的原始着法、对称类、20 节点分数和排序。本次发牌保留为观察集。

48 个候选在 910 节点内均未解。1,110 和 1,250 节点解出同样的两个首步。12691 的首步 32 最少需要 962 节点，12695 的首步 29 最少需要 1,048 节点；冻结价值把它们都排在第六位。12695 的现行终选本来就是首步 29，在 910 节点内未解，锁定方案改选首步 20。另四局的八个候选在 1,250 节点内均未解，名单外着法待测。 [逐局预算与胜路](../reports/locked_shared_first_probe_misses_12651_12700/comparison.json)

独立冷跑核对了 144 个定额结果、12 个现行及锁定路线结果和两条最小额度胜路。报告与胜路在两次实跑和独立冷跑中逐字节一致，680 项测试通过。 [独立核验](../reports/locked_shared_first_probe_misses_12651_12700/verification.json)

第三个交付后的集中维护复跑了六段门槛对照、50 局独立对照和六局诊断的核验入口。校验 96 个不同的正式归档引用，回放 85 条胜路。逐文件对比后清理三个重复复跑目录，共 41 个文件。README、实验记录和项目交接已同步，维护计数归零。

~~~powershell
$source = 'reports/locked_shared_first_probe_model_gates_12651_12700/verification.json'
$primary = 'reports/locked_shared_first_probe_misses_12651_12700'
$copy = 'reports/locked_shared_first_probe_misses_12651_12700_reproduction'
python -B -m benchmarks.measure_locked_shared_first_probe_misses --verification $source --output-dir $copy
python -B -m benchmarks.measure_locked_shared_first_probe_misses --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 六个共享首步改路未解局的全部合法首步

对同六局的每个合法首步实跑 910、1,110 和 1,250 节点，统一使用默认搜索顺序。按精确着法区分原八首步、名单内对称类的其他着法，以及名单外对称类。原候选的定额结果与最小胜路逐个对回上一轮。每个合法着法都单独探测 20 节点，记录冻结价值的全量坐标排名，以及每个对称类按其最高分排序的名次。探测前的动作、价值和融合排名以对称类为单位。各候选的定额结果和排名用于诊断覆盖与评分，六局继续留在观察集。

214 个合法首步分属 70 个对称类。除 48 个原候选外，新增定额测量的 166 个着法包括 117 个名单内对称类的其他坐标，以及分属 22 个名单外对称类的 49 个着法。

| 发牌 | 910 节点内可解首步 | 1,110 节点新增可解首步 | 最小所需节点 |
| --- | --- | --- | ---: |
| 12688 | 名单外首步 6 | — | 785 |
| 12691 | 同类变体 11、21、25、33 | 原候选 32 | 820 |
| 12695 | — | 原候选 29、同类变体 26、27、28 | 1,024 |

1,250 节点的结果与 1,110 节点一致。12666、12692、12699 在三档中均无可解首步。12688 的唯一可解类在探测前的价值与融合排名均为第 13，在全量 20 节点排序按该类最高分排第 9。12691 在四个不同的入围对称类中，只有最左空闲格的坐标能在 910 节点解出。其中首步 25 在全量 20 节点坐标与类排名均为第一。12695 的可解着法都属于现行终选的同一个对称类，四个空闲格版本分别需要 1,024、1,040、1,034、1,048 节点。 [逐步排名和胜路](../reports/locked_shared_first_probe_all_openings_12651_12700/comparison.json)

冷跑核对全部 642 个定额结果，其中 498 个来自新增坐标，并重放 10 条最小胜路。原有两条胜路通过归档引用复用，新增八条胜路。报告与全部新增胜路在两次采集和独立冷跑中逐字节一致，680 项测试通过。 [独立核验](../reports/locked_shared_first_probe_all_openings_12651_12700/verification.json)

~~~powershell
$source = 'reports/locked_shared_first_probe_misses_12651_12700/verification.json'
$primary = 'reports/locked_shared_first_probe_all_openings_12651_12700'
$copy = 'reports/locked_shared_first_probe_all_openings_12651_12700_reproduction'
python -B -m benchmarks.measure_locked_shared_first_probe_all_openings --verification $source --output-dir $copy
python -B -m benchmarks.measure_locked_shared_first_probe_all_openings --compare-to "$copy/comparison.json" --output-dir $primary
~~~

### 三批发牌的 CPU 计时

沿用三批 seed 3501–3650 和第三批前固定的四种主方案。每个方案都从新建的初始牌面独立计算。计时包括发牌、求解、失败时的后继评分和单支续搜。单列 PyTorch 初始化和 checkpoint 加载，排除暖机试跑、归档核验及输出。以 PyTorch 单线程在本机 CPU 连续执行四轮，每轮中从四个运行位置轮换起点，每个发牌的方法在四轮中各占每个位置一次。

本机为 Windows 11，Python 3.13.14，PyTorch 2.12.1 CPU 版。整轮中位数来自四次完整 150 局的累计时间，逐局统计使用每个方案的 600 个计时样本。

| 方案 | 每轮解出 | 整轮中位数 | 逐局中位数 | 逐局第 95 百分位 |
| --- | ---: | ---: | ---: | ---: |
| 5,000 节点直接搜索 | 112 | 25.31 秒 | 90.38 毫秒 | 472.09 毫秒 |
| 启发式第二名 | 113 | 24.25 秒 | 88.57 毫秒 | 450.92 毫秒 |
| 训练 seed 123 对照组第二名 | 113 | 24.33 秒 | 91.78 毫秒 | 447.57 毫秒 |
| 训练 seed 123 价值组第二名 | 113 | 24.11 秒 | 89.18 毫秒 | 448.37 毫秒 |

本机四轮中，三种单分支方案每轮累计时间都比直接搜索短，整轮中位数缩短 3.9%–4.7%。第四轮四种方案均变慢，原始整轮时间从 29.43 到 30.89 秒。单独测得 PyTorch 初始化约 1.47 秒，两个 checkpoint 加载和评分器准备分别约 4.38 和 1.54 毫秒。触发分支时，启发式、对照组和价值组选步阶段耗时平均为 0.83、1.50 和 1.53 毫秒。

~~~powershell
python -B -m benchmarks.time_initial_branch_search --confirmation reports/single_branch_comparison_3601_3650/confirmation.json --output-dir reports/initial_branch_timing_3501_3650_reproduction
~~~

全部 2,400 次计时逐次核对归档中的走法及搜索计数，另行复算每轮总时间、逐局分位数和方法位置。报告见 `reports/initial_branch_timing_3501_3650/timings.json`，验收见同目录的 `verification.json`。

### 终端两阶段发牌求解

`autoplay.py --staged-initial` 采用本机计时对照中的纯启发式方案。首轮用 3,750 节点，失利后只从第二个对称不等价后继搜索 1,250 节点。终端显示各阶段是否执行、结束原因和累计展开节点。胜局 trace 记录实际找到解的阶段预算、深度及搜索起点。

| 发牌 seed | 结果 | 搜索起点 | 记录节点上限 | 完整路径长度 |
| ---: | --- | ---: | ---: | ---: |
| 3502 | 首轮解出 | 0 | 3,750 | 103 |
| 3618 | 分支补回 | 1 | 1,250 | 102 |
| 3501 | 两阶段均未解出 | — | — | — |

两份胜局 trace 与实验归档逐字节一致，`replay.py --reproduce-search` 精确重跑动作与节点计数。seed 3501 保留已有输出文件。使用常规 Python 标准库环境运行，两阶段结果、显式预算和模式冲突的拒绝行为见 `reports/autoplay_staged_initial/verification.json`。

桌面「两阶段求解」沿用同一分支选择和预算，可在发牌起点启动。真实 Tk 窗口验收了 seed 3502 的首轮胜局和 seed 3618 的分支胜局，均从第 0 步播放完成。两份导出轨迹与终端逐字节一致，seed 3618 可以跳到第 1 步续搜起点。首轮及分支分别取消时，后台搜索均以 `cancelled` 返回，当前牌面保持完整。seed 3501 两阶段用完预算后仍在发牌起点。另行核对了人工走牌后停用和全部撤销后重新启用。见 `reports/gui_staged_initial/verification.json`。

终端交互 `main.py` 的 `hs` 可在发牌起点请求两阶段提示。真实进程里 seed 3502 提示动作 22，seed 3618 提示动作 0，均与对应胜局轨迹的首步一致。执行动作 0 后保存了单步牌局，恢复并撤销后再次得到相同提示。seed 3501 两阶段均未解出，重复请求返回已有结果。首轮和分支分别模拟 `Ctrl+C`，验证取消后可继续输入、重新求解及复用结果。见 `reports/terminal_staged_hint/verification.json`。

### 终端两阶段入口的 150 局验收

逐局启动 `autoplay.py --staged-initial` 与 `main.py` 的交互进程，覆盖发牌 seed 3501–3650。首轮解出 110 局，分支补回 3586、3618、3643 三局，37 局用完两阶段预算，累计展开 211,837 个节点。每局胜负与节点计数均匹配三批实验归档。113 局胜局的完整终端走法与归档一致，保存的 trace 逐字节匹配，精确重跑后走法与搜索计数相同。

113 局的 `hs` 提示均指向归档胜局的首步。输入提示编号后，存档中的动作和牌面与预期一致。37 局未解出时均显示相应提示，保存的牌局仍在初始状态。逐局结果和归档摘要见 `reports/terminal_staged_cli_3501_3650/verification.json`。在保留实验归档的工作区中，可用标准库环境复现。

~~~powershell
python -B -S -m benchmarks.verify_staged_initial_cli --confirmation reports/single_branch_comparison_3601_3650/confirmation.json --output-dir reports/terminal_staged_cli_3501_3650_reproduction
~~~

### 桌面两阶段入口的 150 局验收

在真实 Tk 8.6.15 窗口逐局触发「两阶段求解」，覆盖 seed 3501–3650。搜索阶段、完成状态、路径长度及累计展开的 211,837 个节点均与终端验收一致。113 局用「保存 trace」写出的文件逐字节匹配归档，并用跳步和最后一步单步操作走到获胜牌面，完整动作历史与归档一致。

分支补回的 3586、3618、3643 三局均能用「跳到续搜起点」进入第 1 步，牌面与归档首步落子后相同。110 个首轮胜局禁用该按钮。37 局未解出时，牌面保持初始状态，trace 保存入口停用，普通牌局仍可保存并读回。脚本为文件对话框和步号输入提供固定值，求解、按钮状态和文件写入由桌面程序处理。

需要可用的 Tk 图形会话及上节的终端验收报告。逐局结果见 `reports/desktop_staged_gui_3501_3650/verification.json`。

~~~powershell
python -B -S -m benchmarks.verify_staged_initial_gui --terminal-verification reports/terminal_staged_cli_3501_3650/verification.json --output-dir reports/desktop_staged_gui_3501_3650_reproduction
~~~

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

### 有限回退的直接游玩

固定同样六个模型，使用新的 seed 451–500。每局最多落子 500 步，双方均按实际坐标记录已访问牌面。有限回退组遇到无路可走的局面时可回到前一个牌面，最多回退 16 步。弃用分支中的牌面保留在已访问记录中，已撤销的落子仍计入上限。

| 游玩方式 | 胜局 | 平均归堆 | 平均落子 | 因循环结束 | 无合法动作 | 到步数上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接选步 | 0/300 | 3.34 | 25.54 | 163 | 137 | 0 |
| 最多回退 16 步 | 12/300 | 6.22 | 78.33 | 251 | 36 | 1 |

这 12 胜涵盖 5 个发牌 seed，全部胜局轨迹已按原始坐标回放。比如训练随机 seed 123 的重复单路径模型，在发牌 seed 475 落子 165 次并回退 3 步，最终胜局路径长 162 步。总计使用 4,714 次回退，许可上限为 4,800 次。收益伴随更多搜索，下一轮需在新的 50 局复核，并比较不同的回退预算。结果见 `reports/learned_backtrack_s50/summary.json`。

### 不同回退预算的独立牌局复核

固定相同的六个模型、实际坐标访问判定与每局 500 次落子上限，另用 seed 501–550 检验回退预算。每档各 300 次游玩，逐项核对了 checkpoint 的 SHA-256、步数上限和胜局回放。

| 回退上限 | 胜局 | 不同的获胜发牌 seed | 平均归堆 | 平均落子 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7/300 | 2 | 5.36 | 27.48 |
| 8 | 9/300 | 4 | 6.71 | 56.06 |
| 16 | 13/300 | 7 | 7.74 | 77.11 |
| 32 | 19/300 | 13 | 9.36 | 110.81 |

对每个模型，较低预算下获胜的发牌 seed 在较高预算下也获胜。四档共 48 份胜局轨迹通过回放，其中包括不同档位在同一牌局的重复胜局。逐局记录和汇总位于 `reports/learned_backtrack_budget_s50/`。

### 回退时复用候选动作排序

评估器回到先前的牌面时，接着检查该牌面尚未尝试的候选动作，并按当前的已访问记录过滤。以提交 `ad981a3` 为基线，固定上节的六个 checkpoint、seed 501–550、32 步回退上限和 500 次落子上限，在 CPU 上交替运行新旧实现。300 对游玩的结束原因、归堆、步数、访问状态数和返回的动作序列逐局一致，19 条胜局路径均再次通过回放。

模型评分调用从 41,185 次降到 32,105 次，减少 9,080 次（22.0%）。累计游玩用时从 83.01 秒降到 67.52 秒，为本机这一次测量。逐局调用次数与 checkpoint SHA-256 见 `reports/learned_backtrack_score_reuse_s50/comparison.json`。

### 合并等价牌面与有限回退的配对验证

使用同样六个模型和新的 seed 551–600，每局最多落子 500 次、回退 32 步。两组只改变已访问牌面的判定，45 条胜局路径和其中的策略游玩设置均通过校验。

| 已访问牌面判定 | 胜局 | 不同的获胜发牌 seed | 平均归堆 | 平均落子 | 回退总数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 实际坐标 | 23/300 | 12 | 9.49 | 119.21 | 8,967 |
| 合并等价牌面 | 22/300 | 10 | 9.47 | 117.79 | 9,015 |

300 对游玩中，17 对两组皆胜，6 对仅实际坐标组获胜，5 对仅合并等价牌面组获胜。当前样本未显示合并等价牌面能提高有限回退的胜率，继续以实际坐标为默认。复核时可用 `python learned_policy_eval.py --model <checkpoint> --seed-start 551 --seed-count 50 --max-steps 500 --max-backtracks 32 --device cpu`，并为第二组加 `--collapse-symmetries`。汇总、模型 SHA-256 和逐局结果见 `reports/learned_backtrack_symmetry_s50/`。

从 `report.py` 或 `experiment.py` 运行同样的策略游玩配置时，使用带 `--model-` 前缀的选项。模型游玩的判定方式与求解器的判定方式分别记录。以 seed 1 运行完整实验，模型游玩使用等价牌面判定、300 次落子和 8 步回退上限，manifest 和报告中的配置一致，直接评估同一 checkpoint 的逐局结果和实际回退次数一致。

### 同等回退预算下的模型评分贡献

在 seed 601–650 上比较六个固定 checkpoint 和一个确定性基线。两组共用合法动作顺序、启发式重排、实际坐标访问判定、每局 500 次落子上限和 32 步回退上限。基线将模型分数统一设为零，每个发牌 seed 运行一次，并与该 seed 上的六个模型结果配对。模型权重的 SHA-256 与前次实验逐一核对。

| 动作评分 | 胜局 | 不同的获胜发牌 seed | 平均归堆 | 平均落子 | 达到落子上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 仅启发式重排 | 0/50 | 0 | 6.06 | 323.04 | 25/50 |
| 模型加启发式重排 | 12/300 | 7 | 8.32 | 127.32 | 11/300 |

六个模型均至少获胜一次，12 条胜局路径全部通过回放。模型组在这批牌局中获得了更多胜局和更高的归堆数。平均落子统计包含失败局，且单次模型评分仍需要推理。逐局结果、结束原因和 checkpoint 摘要见 `reports/learned_scoring_ablation_s50/summary.json` 及同目录下的分组报告。

### 模型评分与启发式调整的独立对照

复用六个固定 checkpoint，在新的 seed 651–700 上运行三种评分方式。每局保持实际坐标访问判定、500 次落子上限和 32 步回退上限。确定性的启发式组每个 seed 只运行一次，另外两组各运行六个 checkpoint。`learned_policy_eval.py --scoring` 选择评分方式，`--format json` 输出逐局结果。

| 动作评分 | 胜局 | 不同的获胜发牌 seed | 平均归堆 | 平均落子 |
| --- | ---: | ---: | ---: | ---: |
| 仅启发式调整 | 0/50 | 0 | 6.28 | 295.20 |
| 仅模型评分 | 14/300 | 9 | 8.86 | 132.32 |
| 模型加启发式调整 | 15/300 | 10 | 9.22 | 133.06 |

两种使用模型的方式共赢下 29 局，全部轨迹均通过回放。300 对游玩中有 12 对同胜、3 对仅组合评分获胜、2 对仅模型评分获胜。启发式调整带来的胜局差异很小，且随 checkpoint 变化，组合评分继续作为默认。逐局 JSON、模型 SHA-256 和胜局轨迹见 `reports/learned_scoring_modes_s50/`。

### 状态价值监督与有限回退的实战复核

复用 5.58 的三对 v4 checkpoint，在独立 seed 701–750 上进行对照。核对了每对模型一致的训练和验证 seed、监督样本数、对比样本数及训练超参数。状态价值组额外使用权重 0.1 的价值损失，参与价值训练的 seed 与验证及本次评估均无交集。六个 checkpoint 的 SHA-256 随报告保存。评估固定组合评分、实际坐标访问和 500 次落子上限，同时运行零回退和 32 步回退。

| 回退上限 | 关闭状态价值损失 | 启用状态价值损失 | 平均归堆（关闭 / 启用） |
| ---: | ---: | ---: | ---: |
| 0 | 2/150 | 1/150 | 4.49 / 4.09 |
| 32 | 6/150 | 5/150 | 7.57 / 6.70 |

32 步回退下有 2 个配对两组皆胜、4 个仅关闭组获胜、3 个仅启用组获胜。两档共 14 条胜局轨迹通过回放。两档结果均未复现状态价值损失带来的胜局和归堆提升，保持默认关闭。逐局报告见 `reports/5_58_value_backtrack_s50/`。

### 状态价值标签的留出误差

将历史的 57,698 行价值样本按发牌 seed 和牌面合并为 3,720 个状态。每个 checkpoint 使用它训练时留出的 7 个发牌 seed 验证，同一对模型使用相同状态。基线只用对应价值训练集拟合，分别预测训练集的标签均值，以及归堆张数的线性函数。以下是价值输出对历史标签的均方根误差，越低越好。

| 训练随机 seed | 留出状态数 | 训练集均值 | 归堆张数 | 启用价值损失的模型 |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 710 | 0.1554 | 0.0551 | 0.0666 |
| 123 | 708 | 0.1553 | 0.0544 | 0.0587 |
| 321 | 725 | 0.1568 | 0.0542 | 0.0988 |

价值训练在三个划分中都优于均值，其中归堆张数基线的误差最低。标签取自已知求解路径的剩余步数并做归一化。这项误差衡量的是对该标签的拟合程度，实战收益仍由新牌局的胜局和归堆评估。基线拟合系数、每个发牌 seed 的误差和数据摘要见 `reports/5_58_value_validation_s50/summary.json`。

训练程序现在会记录这三项留出误差。以 seed 3–5 跑完整实验，seed 5 的 84 个唯一状态仅用于验证。训练摘要、checkpoint 和 manifest 的指标一致。新实现也复现了表中的历史结果。

### 归堆张数相同的合法后继

对独立 seed 751–800 使用 5,000 节点、深度 200 的对称搜索，求出 33 个发牌 seed 的可回放解法。从解法上抽取 50 个决策状态，按发牌 seed 轮流选取，最多选到每局两个。随机抽样使用固定 seed 751800。每对候选包括原轨迹动作和一个合法备选，两者的归堆张数相同，后续牌面在交换列或空当后仍不等价。

两个后继各使用 2,000 节点、深度 200 的对称搜索。46 对两边均找到解，3 对仅原轨迹动作找到解，1 对两边均未找到解。原轨迹动作的唯一未知由节点上限造成。备选动作有 3 次达到节点上限、1 次搜索前沿耗尽。95 条新解法均从原发牌开始完整回放。未找到解保留为未知，这批从成功解法采样的牌面也只代表该采样范围。逐对记录见 `reports/successor_search_751_800/comparison.json`。

用 `compare_successors.py` 将同一批牌面与候选动作扩展到三档预算，深度仍为 200。2,000 节点档的前缀、后继、结果、节点计数和续走路径逐对复现，33 份源轨迹的 SHA-256 一致。

| 后继节点上限 | 两侧均找到解 | 仅原轨迹动作找到解 | 两侧均未知 | 已验证解法 |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 24 | 1 | 25 | 49 |
| 2,000 | 46 | 3 | 1 | 95 |
| 5,000 | 48 | 2 | 0 | 98 |

三档共 242 条解法通过完整回放。500 节点下唯一的单侧成功在更高预算下变成两侧成功。5,000 节点下的 2 个单侧成功在 2,000 节点档也为单侧成功，备选侧分别停在节点上限和搜索前沿耗尽。成功路径上的样本很少产生可跨预算重复的单侧差异。逐对结果和独立回放校验见 `reports/successor_search_budgets_751_800/`。

### 从未获胜的策略轨迹抽取决策牌面

用训练随机 seed 321 的重复单路径 checkpoint，以组合评分、500 次落子上限和零回退游玩 seed 801–850。50 局均未获胜，24 局停止于访问循环，26 局无合法动作。每局选取最后一个具有等归堆、非等价合法备选的决策牌面，备选随机 seed 为 801850。决策动作之后原轨迹平均还有 0.80 步，最远 3 步。

| 后继节点上限 | 两侧均找到解 | 仅备选动作找到解 | 两侧均未知 |
| ---: | ---: | ---: | ---: |
| 500 | 0 | 0 | 50 |
| 2,000 | 2 | 11 | 37 |
| 5,000 | 2 | 14 | 34 |

2,000 节点档的 11 个仅备选成功在 5,000 节点档全部复现。各档没有仅模型选步成功的牌面，共 33 条解法从原始发牌完整回放。该对照只测了每个牌面的一个备选，以及预算内可获得的解法。覆盖率和前缀见 `reports/policy_failure_successors_801_850/`。

`compare_successors.py --model` 逐局复现了 50 条策略轨迹和三档共 300 次后继搜索，包括动作、节点计数和续走路径。复现时使用 `--seed-start 801 --seed-count 50 --selection-seed 801850 --probe-max-nodes 500 2000 5000`，模型为 `reports/solver_priority_matched_s50/runs/321/matched_repeats.pt`。

### 从失败牌面交给求解器

在同一批 50 局上，分别从发牌、模型结束牌面和不同回退牌面运行一次 5,000 节点、深度 200 的对称搜索。当两个起点相同时复用结果。回退进入的牌面从原发牌沿策略前缀重建，所有胜局完整回放。

| 求解起点 | 找到解 | 平均生成节点 |
| --- | ---: | ---: |
| 原始发牌 | 39/50 | 2,248.70 |
| 模型结束牌面 | 2/50 | 478.40 |
| 回退一步 | 8/50 | 999.56 |
| 回退四步 | 28/50 | 1,757.92 |
| 最后一个具有等归堆非等价备选的牌面 | 19/50 | 1,417.10 |

96 个成功结果均通过回放。回退四步覆盖了从发牌求解未成功的 seed 826，但少覆盖该起点解出的 12 局。同预算下，从发牌开始的总体覆盖最高。下一轮将比较总节点预算相同的单次搜索与分阶段搜索，确定回退起点作为第二次搜索是否有额外价值。逐局结果见 `reports/policy_solver_handoff_801_850/`。

### 相同总节点上限的分阶段求解

在独立发牌 seed 851–900 上，对照一次 10,000 节点对称搜索与两阶段方案。两阶段先从发牌搜索 5,000 节点，未解出时用固定模型零回退游玩，若模型仍未获胜，从轨迹结束前四步的牌面再搜 5,000 节点。每次搜索深度上限为 200。每局交替先运行的方案，checkpoint 与上节一致并核对了 SHA-256。

单次搜索解出 38/50，两阶段解出 40/50，额外覆盖 seed 870、887。两阶段中的 37 局由首轮解出，3 局经回退后解出。13 局调用了模型，模型没有直接获胜。78 条成功路径通过独立回放。两方案平均生成节点分别为 3,506.76 和 3,132.48。此次本机累计用时分别为 42.78 秒和 37.00 秒，后者包含 0.27 秒游玩推理，另有一次模型加载 1.16 秒。逐局结果见 `reports/equal_budget_policy_handoff_851_900/`。

用独立 seed 901–950 复核同样的模型和设置，并加入低牌压埋优先重试。该方案共用默认的 5,000 节点首轮，首轮失败后从原发牌换排序再搜 5,000 节点。首轮覆盖 34/50。三种方案共 117 个成功结果通过独立回放。

| 策略 | 解出 | 平均生成节点 | 本机累计耗时 |
| --- | ---: | ---: | ---: |
| 单次 10,000 节点 | 35/50 | 4,255.10 | 54.55 秒 |
| 模型回退四步续搜 | 42/50 | 3,661.46 | 41.66 秒 |
| 低牌压埋优先重试 | 40/50 | 4,066.18 | 46.26 秒 |

两种重试都覆盖了单次搜索成功的牌局。模型回退独有 5 局，换排序独有 3 局，两者的胜局并集为 45 局。16 局调用了模型，模型未直接获胜，表中模型方案包含 0.35 秒游玩推理，另有一次加载 1.65 秒。两批独立牌局中，单次搜索合计 73/100，模型回退续搜为 82/100。报告见 `reports/equal_budget_policy_handoff_901_950/`。

`compare_solver_retries.py` 已逐局复现 seed 901–950 的三种方案，包括全部动作、结束原因和节点计数。可使用 `--seed-start 901 --seed-count 50 --model reports/solver_priority_matched_s50/runs/321/matched_repeats.pt` 和新的 `--output-dir` 重跑。`--first-nodes` 调整首轮预算，剩余节点预算用于重试。省略 `--model` 时仍可运行单次搜索和换排序重试。逐局复核见 `reports/solver_retry_compare_reproduced_901_950/`。

### 首轮与重试的节点分配

用独立 seed 951–1000，固定总上限 10,000 节点、深度 200、对称搜索及同一 checkpoint。三档分别把 2,500、5,000、7,500 节点分配给首轮，剩余预算单独用于换排序重试和模型回退四步续搜。三次单次搜索基线的动作和节点数逐局一致，均解出 37/50，平均生成 4,250.72 节点。

| 首轮节点上限 | 首轮解出 | 换排序解出 | 模型续搜解出 | 平均生成节点（换排序 / 模型续搜） | 调用模型的局数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,500 | 28 | 37 | 37 | 4,204.38 / 3,181.46 | 22 |
| 5,000 | 33 | 39 | 38 | 4,142.20 / 3,614.48 | 17 |
| 7,500 | 35 | 39 | 37 | 4,237.54 / 3,976.80 | 15 |

三档均记录使用的搜索节点和模型推理，计时来自三档并发运行。全部 338 个成功结果通过回放，其中单次基线的 37 局按三次运行重复计数。5,000 节点在两种重试中都达到最高覆盖，换排序与 7,500 节点并列。逐局结果和复核见 `reports/solver_retry_splits_951_1000/`。

### 桌面版重试顺序对照

在独立 seed 1001–1050 上复现实机的重试门槛。先以现有默认顺序运行 5,000 节点对称搜索，解出 39 局。只对达到节点上限的 11 局重试，以原牌面各运行一次 10,000 节点的默认顺序和低牌压埋优先顺序，仍固定深度 200。两组分别成功 4 局和 3 局。默认顺序独有 3 局，换排序独有 seed 1017、1022。两种重试合计覆盖其中 6 局。按两种方案计的 85 个成功结果全部通过回放，其中首轮成功的 39 局计入两种方案。逐局记录见 `reports/solver_gui_retry_priority_1001_1050/`。

桌面版现提供两个独立的重试按钮。用真实 Tkinter 窗口验证 seed 1017 时，普通重试耗尽预算后仍可换排序重试，提示出现时局面和历史记录保持原样。重新开局后，换排序成功播放 122 步。窗口保存的 trace 记录 10,000 节点与 `buried-first`，用 `replay.py --reproduce-search` 得到相同动作序列。

### 两种重试的性能分析

对上述 11 个触发重试的牌局，各用两种顺序运行 10,000 节点、深度 200 的对称搜索。带 `cProfile` 的 22 次运行复现全部动作、节点数与结束原因。默认顺序与低牌压埋优先顺序的合法动作枚举累计分别为 49.94 秒与 40.52 秒，约占受测求解函数累计时间的 60% 与 58%。两组共调用 8,993,150 次可搬运长度计算。完整牌面键的构造也是共用开销，分别累计 16.87 秒和 14.60 秒。计时包含性能分析开销，主要用于定位热点。原始记录见 `reports/solver_retry_profiles_1001_1050/`。

合法动作枚举现在复用同一牌面的目标列容量和已校验的牌组，只为合法候选构造动作对象。用提交 `4ccc29e` 的动作枚举作基线，在同一进程交替运行优化前后版本，保持两种优先顺序与预算。22 对结果的路径、节点数、最大队列大小和结束原因与历史记录逐局一致，7 条胜局路径再次通过回放。本机无性能分析的累计用时由 26.98 秒降至 14.19 秒（默认顺序），由 21.35 秒降至 11.77 秒（低牌压埋优先）。明细见 `reports/solver_retry_move_generation_1001_1050/`。

求解器在一个合法移动后复用长度未变的牌列及归堆键，重新计算变化的牌堆和四个空当。单独以已优化动作枚举的提交 `a4cfd45` 为基线，22 对搜索的路径、节点数、最大队列大小及结束原因逐局一致。8 对带牌面快照的 JSONL 观察器输出逐字节相同，覆盖两种搜索顺序和两种牌面判定。本机累计用时由 15.10 秒降至 11.08 秒（默认顺序），由 12.25 秒降至 9.51 秒（低牌压埋优先）。窗口保存的 seed 1017 解法也可重跑出同样的 122 步。记录见 `reports/solver_retry_state_keys_1001_1050/`。

### 两项求解优化的独立复核

从同一进程交替运行 `4ccc29e` 与 `388e420` 的求解实现，在独立 seed 1051–1100 上分别使用两种顺序。每次采用对称去重、5,000 节点和深度 200。100 对搜索的动作、结束原因、扩展和生成节点数、最大队列大小全部一致，默认顺序解出 34 局，低牌压埋优先解出 27 局。两版分别回放全部 61 条解法。默认顺序本机累计用时由 27.87 秒降到 12.20 秒（减少 56.2%），低牌压埋优先由 36.24 秒降到 15.45 秒（减少 57.4%）。逐局明细见 `reports/combined_solver_optimizations_1051_1100/comparison.json`。

复用此前 11 个高预算重试牌局重新使用 `cProfile`。两种顺序的 22 次结果仍匹配历史记录。优化后两种顺序在合法动作枚举上分别累计 10.23 秒和 8.02 秒，单步更新牌面键分别累计 7.21 秒和 6.10 秒。列间相容性检查仍调用 751.8 万和 594.9 万次，其内部的颜色比较成本可通过先检查相邻点数降低。性能分布含分析开销，明细见 `reports/solver_optimized_profiles_1001_1050/`。

列间放置、移动牌组验证及求解评分中的相邻牌检查现在先比较点数。穷举 52 张牌的 2,704 个有序对，三种检查的结果均与旧版一致。同一进程交替运行 `388e420` 和新实现，22 对重试的路径、节点数、最大队列大小及结束原因仍一致。默认顺序本机累计用时从 12.44 降至 11.21 秒，低牌压埋优先从 10.42 降至 9.57 秒。另对 seed 1007 单独采样，两种顺序调用 `Card.color()` 的次数分别从 1,497,118 降到 148,790、从 1,389,100 降到 132,214。逐局结果见 `reports/solver_rank_before_color_1001_1050/`。

### 减少搜索中重复构造和复制

更新发生变化的牌堆键时，取牌复用原元组的剩余部分，加牌只编码新增的牌。以 `3dfbaa9` 为基线，22 对重试的路径、节点数、最大队列大小及结束原因一致，8 对带牌面快照的观察器输出逐字节一致。默认顺序本机累计用时由 11.55 降至 11.21 秒，低牌压埋优先由 9.86 降至 9.61 秒。明细见 `reports/solver_changed_pile_suffix_1001_1050/`。

对称搜索找到到达同一牌面的更短路径时，直接标记旧节点。出队时检查该标记，原有路径引用仍可用于回溯。以 `714bc7c` 为基线，22 对搜索结果及 8 对观察器输出一致。对 seed 1007 的独立采样中，两种顺序的等价牌面键计算各减少 10,000 次，分别有 3,742 和 5,248 个节点被更短路径替代。本机累计用时由 10.82 降至 10.61 秒和由 9.01 降至 8.86 秒。证据见 `reports/solver_queue_identity_1001_1050/`。

常规搜索分支只复制合法移动所涉及的牌列或归堆，四个空当仍用独立列表。规则测试将五种移动的分支与完整副本比较，并核对原牌面。以 `5595d8b` 为基线，22 对对称搜索与另 12 对按实际坐标搜索逐局一致，8 对观察器输出逐字节一致。两种顺序的对称搜索本机累计用时分别由 10.64 降至 9.80 秒和由 9.02 降至 8.40 秒。单独对 seed 1007 使用 `tracemalloc`，两种顺序的 Python 分配峰值均由约 29.0 MB 降到 17.9 MB，减少约 38%。逐局结果与峰值采样见 `reports/solver_clone_changed_piles_1001_1050/`。

### 本轮三项求解优化的独立复核

在 seed 1101–1150 交替对照 `3dfbaa9` 与 `2e53a72`，每次使用 5,000 节点、深度 200 和对称搜索。100 对搜索的动作、结束原因、节点数及最大队列大小均一致。两版分别回放默认顺序的 36 条胜局和低牌压埋优先的 29 条胜局。默认顺序本机累计用时从 11.18 秒降到 9.98 秒（约 10.7%），低牌压埋优先从 15.92 秒降到 14.28 秒（约 10.3%）。逐局结果见 `reports/solver_shared_piles_combined_1101_1150/comparison.json`。

### 补齐训练区间的胜局轨迹

回放并汇总历史 5.58 对照轨迹、seed 1–50 的对称搜索轨迹和两种搜索顺序轨迹，四份来源的并集覆盖 43 个训练发牌 seed。对还缺少轨迹的 seed 2、7、9、14、17、27、49，使用 10,000 节点及深度 200，对照两种顺序与两种牌面判定，共运行 28 次搜索。

默认对称搜索补齐 seed 49 的 132 步解法，低牌压埋优先对称搜索补齐 seed 7 的 116 步解法。两条路径均用 `replay.py --reproduce-search` 回放并重新求解，动作一致。训练覆盖由 43/50 增至 45/50，仍缺 seed 2、9、14、17、27 的胜局轨迹。历史来源、缺口和新路径的 SHA-256 见 `reports/training_trace_gap_1_50/coverage.json`。

### 等量的新牌局覆盖对照

旧牌局每个 seed 选一条可回放的历史解法，共 4,441 行。把 seed 7 和 49 的 248 行追加到新增组，对照组用固定顺序重复 248 条旧行。两组均为 4,689 行，覆盖 43 和 45 个发牌 seed，包含 4,441 和 4,689 个不同牌面。两组共用从旧牌局生成的 4,281 条对比样本。两份监督数据和对比数据合计 13,659 行全部通过来源审计。

可用 `match_trace_datasets.py --match-total-rows` 配合 `reports/training_coverage_matched_1_50/` 中的 `known.jsonl`、`new_deals.jsonl` 重建对照。两个单轮训练均读取了全部监督与对比样本，已通过载入和保存检查。数据摘要、来源审计和训练试跑结果也在同一目录。后续固定三个训练随机 seed 并关闭内部验证抽样，用独立发牌 seed 1151–1200 做对照。

按训练随机 seed 17、123、321 完成三对 v4 模型。参数固定为 5 轮、隐藏层 128、batch 4、学习率 0.001，progress 和 comparison 权重均为 0.1，关闭价值损失与内部验证抽样。每个模型使用 4,689 条监督样本及同一份 4,281 条对比数据。三对 checkpoint 均已重新加载，核对了随机 seed、训练划分和 SHA-256。监督数据只有新增组包含发牌 seed 7 和 49，全部训练与辅助样本的发牌 seed 均与独立牌局不重叠。训练记录见 `reports/training_coverage_matched_1_50/runs/`。

在发牌 seed 1151–1200 上，每个 checkpoint 使用组合评分、实际坐标判定、500 次落子上限和 32 步回退。每个训练随机 seed 得到 50 对结果，胜局数按对照组与新增组排列，分别为 `4 / 5`、`3 / 3`、`5 / 3`。合计对照组胜 12/150，新增组胜 11/150，平均归堆为 9.33 和 9.09，平均落子为 119.01 和 105.00。150 对中两组同胜 6 对，只有对照组胜 6 对，只有新增组胜 5 对。23 条胜局均从发牌开始重放验证，并保存了回退预算与实际落子数。逐局记录与汇总见 `reports/training_coverage_matched_1_50/summary_1151_1200.json` 及相应训练目录。

在 seed 1201–1250 上用相同的六个 checkpoint 复核。两组各胜 8/150，按训练随机 seed 的胜局分别为 `2 / 3`、`4 / 3`、`2 / 2`。两批结果的 checkpoint 摘要一致。所有 39 条胜局都再次通过回放。

| 独立发牌 seed | 对照 / 新增胜局 | 平均归堆（对照 / 新增） | 平均落子（对照 / 新增） |
| --- | ---: | ---: | ---: |
| 1151–1200 | 12/150 / 11/150 | 9.33 / 9.09 | 119.01 / 105.00 |
| 1201–1250 | 8/150 / 8/150 | 8.55 / 8.19 | 127.94 / 121.70 |
| 合计 | 20/300 / 19/300 | 8.94 / 8.64 | 123.48 / 113.35 |

这个对照中，补齐两个训练发牌 seed 没有提高总胜局或平均归堆。新增组每局平均少落子约 10 步，但平均回退从 30.18 增至 30.57。两组各有 266 和 277 局用完 32 步回退预算。结果见 `reports/training_coverage_matched_1_50/combined_holdout_results.json`。下一步把采样重点移到训练区间的模型失败牌面，收集能回放到胜局的备选动作。

### 从训练牌局的失败前缀找胜局备选

用三个重复组 checkpoint 在发牌 seed 1–50 上运行 `compare_successors.py --selection-seed 150 --probe-max-nodes 2000 5000`。每份模型比较 50 对末段等归堆后继，两种预算均使用对称搜索及深度 200。每个决策前缀都与模型未获胜的原轨迹一致，119 条分支解法均从原始发牌完整回放。

| 每个后继的节点上限 | 两侧找到解 | 仅模型选步找到解 | 仅备选找到解 | 两侧未知 |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 16 | 2 | 21 | 111 |
| 5,000 | 18 | 4 | 24 | 104 |

这批候选只来自训练区间。逐局前缀、解法、节点计数、来源 checkpoint 摘要和独立回放校验在 `reports/training_failure_successors_1_50/`。标为未知的搜索结果保留原结束原因。

完整胜局 trace 可记录 `search_start_step`，表示续搜前已完成的动作数。回放仍验证整条轨迹；重新求解会先重建前缀，再按记录预算求出后缀。种子 4 的备选胜局记录了 20 步前缀和 119 步完整解法，`replay.py --reproduce-search` 的动作及节点计数与采样时一致。该字段也进入训练样本的来源摘要。试跑轨迹见 `reports/training_failure_successor_smoke_1_50/`。

### 仅备选成功的训练正例

`build_successor_positives.py` 从三份报告的 5,000 节点档提取正例。只在备选找到解、模型选步为未知时采样，并通过新增覆盖组原有的监督数据过滤已知动作。每个决策仅取一行，按发牌 seed、牌面和动作去重。本次得到 19 个训练发牌 seed 的 24 条不同正例，均可验证为新增动作。数据集不包含把未知结果判为失败的对比标签。

24 行全部通过来源审计；从各条完整解法重新生成的样本与导出行一致。所有续搜也再次得到相同动作、扩展节点数、生成节点数和最大队列大小。发牌 seed 17 此前在训练区间缺少胜局轨迹，这次从第 26 步后的牌面续搜，取得 142 步完整解法。正例、完整轨迹、报告 SHA-256 与逐条验证见 `reports/training_successor_positives_1_50/`。

### 胜局备选正例的等量训练对照

两组共用 4,689 行原监督数据。新增组追加 24 条已验证备选动作，对照组按固定随机 seed 123 打乱旧行并复制前 24 行。两组各 4,713 行，覆盖 45 和 46 个训练发牌 seed。逐条比对 4,281 个旧对比样本的负选与新增正例，没有发现冲突，两组共用原文件。监督与对比数据合计 13,707 行全部通过轨迹来源审计，发牌范围限于 1–50。数据、样本数与 SHA-256 见 `reports/training_successor_positive_matched_1_50/verification.json`。

按训练随机 seed 17、123、321 完成三对 v4 模型，每份训练五轮，隐藏层 128、batch 4、学习率 0.001，progress 和 comparison 权重为 0.1，关闭价值损失与内部验证抽样。已按 checkpoint 复核训练样本、发牌划分及 SHA-256。作为训练内诊断，三对模型各自重评分这 24 个决策牌面。新增组的正例首选次数由 12/72 增至 14/72，正例评分高于原模型选步的次数由 13/72 增至 17/72，平均名次由 4.79 升至 4.56。训练划分、权重和逐样本结果见 `reports/training_successor_positive_matched_1_50/runs/` 和 `training_state_diagnostics.json`。

### 胜局备选正例的首批独立实战

用发牌 seed 1251–1300 配对评估六个 checkpoint，固定组合评分、按实际坐标区分牌面、每局最多落子 500 次和回退 32 步。逐个检查了训练及辅助数据的发牌 seed 与此评估不重叠。22 条胜局均按原始发牌回放，训练随机 seed 321 的新增组也通过公开 CLI 复现了发牌 seed 1253 的 165 步解法和实际回退数。

| 训练随机 seed | 对照组 / 新增组胜局 | 对照组 / 新增组平均归堆 |
| ---: | ---: | ---: |
| 17 | 4 / 4 | 9.96 / 10.94 |
| 123 | 4 / 5 | 10.72 / 10.40 |
| 321 | 1 / 4 | 8.02 / 11.06 |
| 合计 | 9/150 / 13/150 | 9.57 / 10.80 |

150 对中，两组同胜 2 对，仅对照组获胜 7 对，仅新增组获胜 11 对。平均落子为 156.34 和 145.81，平均回退为 28.95 和 29.14。净增的 4 胜中有 3 胜来自训练随机 seed 321。用同样六份 checkpoint 在 seed 1301–1350 复核后再评估效果稳定性。逐局数据见 `reports/training_successor_positive_matched_1_50/holdout_summary_1251_1300.json` 和各模型目录。

### 胜局备选正例的独立复核

固定原六份 checkpoint 的 SHA-256 和游玩配置，在新发牌 seed 1301–1350 复核。150 对中，两组同胜 3 对，仅对照组获胜 5 对，仅新增组获胜 8 对。19 条胜局都从原发牌回放，并核对了实际落子和回退数。

| 训练随机 seed | 对照组 / 新增组胜局 | 对照组 / 新增组平均归堆 |
| ---: | ---: | ---: |
| 17 | 2 / 3 | 7.48 / 8.54 |
| 123 | 3 / 3 | 9.08 / 8.28 |
| 321 | 3 / 5 | 8.56 / 11.00 |
| 合计 | 8/150 / 11/150 | 8.37 / 9.27 |

两批独立牌局合计 17/300 和 24/300 胜，平均归堆 8.97 和 10.04。训练随机 seed 321 贡献 7 场净增胜局中的 5 场。逐局结果和六份 checkpoint 摘要见 `reports/training_successor_positive_matched_1_50/holdout_summary_1301_1350.json` 及各模型目录。

### 关闭回退后的正例效果对照

在两批共 100 个独立发牌 seed（1251–1350）上，用相同 checkpoint 再跑一次，回退上限设为 0。组合评分、按实际坐标区分牌面和每局 500 次落子上限均保持一致。每档每组有 300 次游玩。

| 回退上限 | 对照组 / 新增组胜局 | 对照组 / 新增组平均归堆 |
| ---: | ---: | ---: |
| 0 | 3 / 1 | 5.07 / 5.13 |
| 32 | 17 / 24 | 8.97 / 10.04 |

开启回退后，对照组额外解出 14 局，新增组额外解出 23 局，零回退的 4 个成功结果均保留。新增正例带来的实战胜局增量出现在允许回退的配置中。两档的 45 条胜局均通过回放，配对汇总见 `reports/training_successor_positive_matched_1_50/backtrack_budget_summary_1251_1350.json`。

### 直接游玩复用合法动作列表

直接游玩在首次访问牌面时为评分和选步共用一份合法动作列表，回退时继续使用原候选迭代器。以提交 `7ac4b86` 的评估循环为基线，在同一进程交替运行两个版本。在发牌 seed 1301–1350 上保持六份 checkpoint、组合评分、32 步回退及实际坐标判定。300 对最终路径、结束原因、落子数、回退数和已访问状态数逐项相同，19 条胜局也与已有可回放记录一致。

直接游玩累计调用合法动作枚举的次数由 79,288 降至 35,831，减少 54.8%。本机 CPU 累计游玩时间由 49.15 秒降至 47.48 秒。另用 27 对游玩覆盖三种评分、零回退与 32 步回退、实际坐标与等价牌面判定，配对路径和结果一致。明细见 `reports/training_successor_positive_matched_1_50/rollout_legal_moves_reuse_1301_1350/comparison.json`。

### 扩展失败轨迹中的决策采样

固定三份原采样 checkpoint，在训练发牌 seed 1–50 上将 `compare_successors.py --max-pairs` 从 50 提到 150。保留选样随机 seed 150、每个后继 5,000 节点、深度 200 和对称搜索。三份报告的源轨迹、各发牌的候选数以及最初 150 对的动作、求解路径和节点计数逐项复现。延续按发牌轮流取样，两个来源各有 49 个可采样发牌，另一个有 50 个。

| 三份报告中的位置 | 两侧找到解 | 仅模型选步找到解 | 仅备选找到解 | 两侧未知 |
| --- | ---: | ---: | ---: | ---: |
| 各第 1–50 对 | 18 | 4 | 24 | 104 |
| 各第 51–100 对 | 50 | 3 | 16 | 81 |
| 各第 101–150 对 | 65 | 9 | 13 | 63 |

新增的 300 对决策中，29 对只在备选动作后找到解，涉及 22 个发牌 seed。全部 335 条胜局分支从原发牌完整回放。下一步将备选动作与已有监督正例和对比负例核对。逐对结果及每个发牌的候选顺位汇总见 `reports/training_failure_successors_deeper_1_50/`。

### 扩展正例的逐发牌等量对照

以之前的 4,713 行正例组监督数据为已知样本，用 `build_successor_positives.py` 从三份扩展报告提取 5,000 节点档中仅备选动作成功的记录。排除原有 24 条和一条重复候选，留下 22 个训练发牌 seed 的 28 条新正例。每行都由完整胜局轨迹重新生成核对，并按记录的续搜起点重跑，动作和搜索计数一致。

新正例中有一条来自原监督数据未覆盖的发牌 seed 2，两组都加入这一条，共有 4,714 条相同监督行。实验组追加剩余 27 条新标签，对照组按相同的追加顺序从各自发牌的已知监督行中抽取重复样本，固定抽样随机 seed 123，同一发牌内无放回。两组各 4,741 行，逐发牌行数完全相等。检查 4,281 条旧对比样本的负标签后，两组继续使用同一份对比数据。13,763 条监督和对比记录全部通过来源审计。数据、配平记录与校验见 `reports/training_successor_positive_deeper_matched_1_50/verification.json` 和 `reports/training_successor_positives_deeper_1_50/verification.json`。

下一轮训练固定随机 seed 17、123、321，各训练一对五轮 v4 模型。首批实战固定独立发牌 seed 1351–1400、组合评分、实际坐标、500 次落子上限和 32 步回退。监督与辅助数据的发牌都在 seed 1–50。

### 扩展正例对模型排序的影响

三对 v4 模型已完成训练。每份训练五轮，隐藏层 128、batch 4、学习率 0.001，progress 和 comparison 权重各 0.1，价值损失及内部验证抽样设为 0。已核对六份 checkpoint 的 SHA-256、训练划分与所用数据。三组模型各自用组合评分重评原 24 个和新增 27 个决策牌面。

| 决策集合 | 正例排第一（对照 / 新增） | 正例分数高于原选步（对照 / 新增） | 正例平均名次（对照 / 新增） |
| --- | ---: | ---: | ---: |
| 27 条新增正例 | 9/81 / 13/81 | 13/81 / 18/81 | 5.62 / 5.41 |
| 原 24 条两组共有正例 | 19/72 / 16/72 | 22/72 / 19/72 | 4.49 / 4.67 |

这些是训练内的排序诊断。逐样本的模型原始分数差、组合分数差和名次见 `reports/training_successor_positive_deeper_matched_1_50/training_state_diagnostics.json`，每组训练配置和 checkpoint 摘要见 `runs/`。

### 扩展正例的首批独立实战

在发牌 seed 1351–1400 上用六份最终 checkpoint 配对游玩，固定组合评分、实际坐标、500 次落子和 32 步回退上限。训练和辅助数据均来自发牌 seed 1–50。

| 训练随机 seed | 对照组 / 新增组胜局 | 对照组 / 新增组平均归堆 |
| ---: | ---: | ---: |
| 17 | 3 / 2 | 8.68 / 9.32 |
| 123 | 2 / 4 | 9.26 / 10.06 |
| 321 | 1 / 2 | 6.74 / 8.12 |
| 合计 | 6/150 / 8/150 | 8.23 / 9.17 |

150 对中，两组同胜 3 对，仅对照组获胜 3 对，仅新增组获胜 5 对。两组平均落子分别为 127.42 和 141.45，平均回退为 30.39 和 30.10。14 条胜局均完成回放。逐局结果以及模型和报告摘要见 `reports/training_successor_positive_deeper_matched_1_50/holdout_summary_1351_1400.json`。下一批固定六份模型和游玩配置，在未使用的发牌 seed 1401–1450 复核。

### 扩展正例的独立实战复核

沿用六份 checkpoint 的 SHA-256 和先前的游玩配置，在新发牌 seed 1401–1450 配对评估。两组同胜 2 对，仅对照组获胜 3 对，仅新增组获胜 7 对。14 条胜局均从原发牌通过回放，实际落子和回退数与报告一致。

| 训练随机 seed | 对照组 / 新增组胜局 | 对照组 / 新增组平均归堆 |
| ---: | ---: | ---: |
| 17 | 1 / 2 | 7.38 / 8.94 |
| 123 | 2 / 3 | 9.24 / 10.24 |
| 321 | 2 / 4 | 8.42 / 10.72 |
| 合计 | 5/150 / 9/150 | 8.35 / 9.97 |

两批独立牌局合计 11/300 和 17/300 胜，平均归堆 8.29 和 9.57。训练随机 seed 17 两组均胜 4 局，seed 123 和 321 各有 3 场净增胜局。逐局结果见 `reports/training_successor_positive_deeper_matched_1_50/holdout_summary_1401_1450.json` 和各模型目录。

### 扩展正例的回退配置对照

用这六份 checkpoint 在发牌 seed 1351–1450 关闭回退重跑。组合评分、实际坐标判定和 500 次落子上限与原运行一致。每组每档 300 次游玩。

| 回退上限 | 对照组 / 新增组胜局 | 对照组 / 新增组平均归堆 |
| ---: | ---: | ---: |
| 0 | 1 / 0 | 4.78 / 4.63 |
| 32 | 11 / 17 | 8.29 / 9.57 |

开启回退后，对照组新增 10 个胜局，保留原来的一胜。新增组获得 17 个胜局。两档合计 29 条胜局均通过回放，新增正例组的胜局增量出现在有限回退配置。逐模型和逐局配对结果见 `reports/training_successor_positive_deeper_matched_1_50/backtrack_budget_summary_1351_1450.json`。

### 用配对命令复现实战报告

`compare_policy.py` 使用相同配置在每个发牌上运行两份模型，交替调整先运行的组。对照输出包含 checkpoint 摘要、已记录的发牌重叠、逐局落子和回退数，以及能从原发牌回放的胜局。启用 `--require-holdout` 后，发牌 seed 2 因出现在训练列表中被拒绝，错误发生在创建输出目录前。

用三对训练 checkpoint 分别复现发牌 seed 1351–1400、1401–1450 的 32 步回退对照，以及 seed 1351–1450 的零回退对照。600 对游玩的逐局胜负、结束原因、落子、回退、归堆数和访问状态数一致，29 条胜局文件内容一致。报告摘要和逐个运行的 SHA-256 见 `reports/training_successor_positive_deeper_matched_1_50/paired_cli_verification_1351_1450.json`。

### 三档有限回退的独立预算对照

在新发牌 seed 1451–1500 上固定六份 checkpoint、组合评分、实际坐标和 500 次落子上限，使用 `compare_policy.py --require-holdout` 对照 16、32 和 64 步回退。每档每组均有 150 次游玩。

| 回退上限 | 胜局（对照 / 新增） | 平均落子（对照 / 新增） | 平均归堆（对照 / 新增） |
| ---: | ---: | ---: | ---: |
| 16 | 7 / 7 | 71.65 / 87.21 | 7.57 / 8.05 |
| 32 | 8 / 15 | 118.50 / 130.55 | 8.92 / 10.64 |
| 64 | 13 / 18 | 182.99 / 192.10 | 11.03 / 12.22 |

各档共 68 条胜局通过从原发牌回放。提高预算保留了低预算中全部成功路径，对照组两次提高预算各额外得到 1 和 5 胜，新增组各额外得到 8 和 3 胜。新增组从 32 提到 64 时，每局平均多走 61.55 步。逐局结果和模型摘要见 `reports/training_successor_positive_deeper_matched_1_50/backtrack_ladder_summary_1451_1500.json`。

### 策略游玩复用轻量牌面复制

对六份 checkpoint 在三个发牌上进行性能采样。18 次游玩中，通用深复制及其内部调用累计占受测游玩时间的约 63%。候选防循环检查和回退点现在复用 `game_model.py` 的搜索布局复制，只复制牌堆容器。`apply_move()` 仍负责合法性检查和移动。性能采样见 `reports/training_successor_positive_deeper_matched_1_50/rollout_move_features_profile/baseline.json`。

在发牌 seed 1451–1500 上固定六份模型、组合评分和 32 步回退，与提交 `d644df5` 在同一进程交替运行。300 对游玩的动作序列、结束原因、落子、回退和访问状态数逐局一致，23 条胜局与既有记录一致。96,334 次牌面复制采用较轻量的方式，本机累计游玩用时由 58.23 秒降到 27.80 秒。另以 36 对游玩核对三种评分、三档额外回退预算和两种牌面判定。详见 `reports/training_successor_positive_deeper_matched_1_50/rollout_state_copy_1451_1500/comparison.json`。

下一轮检验按局面分配额外回退的效果。用 seed 1451–1500 作校准，在用完 32 步回退且落子尚未达上限的失败结果中，以当前归堆至少 8 张作为延长到 64 步的条件。这项筛选在新增组中保留 3 个额外胜局和 2,746 次额外落子，全量延长时为 3 个胜局和 9,233 次额外落子。对照组筛选后保留 2 个额外胜局，全量延长时为 5 个。固定同一阈值在新发牌 seed 1501–1550 检查。校准明细见 `reports/training_successor_positive_deeper_matched_1_50/selective_extension_calibration_1451_1500.json`。

### 按归堆数延长回退的独立对照

发牌 seed 1501–1550 使用固定六份 checkpoint，各运行 32 和 64 步回退。在每对结果中，仅当 32 步方案失败、用完回退预算、落子尚未达上限且已归堆至少 8 张时，选用 64 步结果。此处根据固定预算的逐局结果计算筛选效果。两档合计 51 条胜局通过完整回放。

| 方案 | 胜局（对照 / 新增） | 平均落子（对照 / 新增） | 相比固定 32 档增加的落子（对照 / 新增） |
| --- | ---: | ---: | ---: |
| 固定 32 | 9 / 12 | 126.31 / 119.01 | 0 / 0 |
| 达到阈值后延长到 64 | 12 / 17 | 154.85 / 138.99 | 4,282 / 2,998 |
| 固定 64 | 12 / 18 | 189.75 / 180.41 | 9,517 / 9,211 |

筛选保留 9 场额外胜局中的 8 场，额外落子减少约 61%。唯一遗漏的胜局是训练随机 seed 321 的新增组在发牌 seed 1503 上的结果，32 步回退后归堆为 1 张。下一步把规则接入游玩循环，并核对继续游玩的结果和完整路径。逐局记录见 `reports/training_successor_positive_deeper_matched_1_50/selective_extension_holdout_1501_1550.json`。

### 直接游玩支持按归堆数延长回退

`learned_policy_eval.py` 和 `compare_policy.py` 支持 `--max-backtracks 32 --extend-backtracks 64 8`。触发时继续使用同一次游玩的牌面、候选排序和访问记录，落子上限覆盖整局。保存的报告和轨迹记录初始回退上限、归堆阈值和总上限。

在发牌 seed 1501–1550 上实际运行该选项。300 次游玩的结果和完整动作序列均与离线筛选所指定的固定上限一致，29 条选择性延长方案的胜局通过回放。发牌 seed 1504 的新增组用单模型命令和配对命令保存了内容相同的胜局文件，共执行 348 次落子、回退 37 步。结果和动作序列校验见 `reports/training_successor_positive_deeper_matched_1_50/live_selective_extension_summary_1501_1550.json` 及 `live_selective_extension_paths_1501_1550.json`。

### 选择性回退在新发牌上的实盘复核

在未参与阈值校准和命令验证的发牌 seed 1551–1600 上，实际运行固定 32、按归堆 8 张延长到 64、固定 64 三种配置。每档每组各有 150 次游玩。使用同样的六份 checkpoint 和 500 次落子上限，三档全部 39 条胜局通过回放。

| 方案 | 胜局（对照 / 新增） | 平均落子（对照 / 新增） | 额外落子（对照 / 新增） |
| --- | ---: | ---: | ---: |
| 固定 32 | 4 / 3 | 106.83 / 109.37 | 0 / 0 |
| 达到阈值后延长到 64 | 7 / 8 | 121.27 / 125.75 | 2,167 / 2,458 |
| 固定 64 | 8 / 9 | 164.22 / 168.96 | 8,609 / 8,939 |

两批实盘合计，阈值方案保留 19 个额外胜局中的 16 个，额外落子由 36,276 次降到 11,905 次。遗漏的三次胜局在初始预算期间最高分别归堆 4、5、7 张。逐局结果与遗漏胜局复核见 `reports/training_successor_positive_deeper_matched_1_50/live_selective_extension_summary_1551_1600.json` 及 `selective_extension_missed_wins_1501_1600.json`。

### 用记录设置重跑策略胜局

`replay.py --reproduce-policy --model <checkpoint>` 从原发牌读取轨迹中的评分、牌面判定、落子上限和回退配置，再独立核对完整动作、落子和回退数。用正确 checkpoint 复现了选择性回退的 seed 1504（348 次落子、37 次回退）、固定回退的 seed 1522（87 次落子、1 次回退）及旧零回退的 seed 1375（108 次落子）。给 seed 1504 的轨迹传入另一份模型时，命令返回失败并报告重跑的结束原因。已同时验证原有的直接回放和求解重跑入口。

### 策略胜局保存实际加载的 checkpoint 摘要

单模型和配对命令保存的模型胜局现在记录实际加载的 checkpoint 的 SHA-256。给定摘要时，重跑先比较同一份待加载文件内容，再进入模型加载和游玩。用训练随机 seed 321 的模型验证了 7 条配对胜局与各自的报告和 checkpoint 摘要一致。发牌 seed 1504 从两个入口生成的轨迹内容相同，正确 checkpoint 重跑成功，另一份 checkpoint 在加载前被拒绝。旧轨迹仍可重跑。由新轨迹生成的 311 条监督样本保留了该摘要，全部通过来源审计。明细见 `reports/training_successor_positive_deeper_matched_1_50/checkpoint_digest_validation/`。

### 统一报告和一体化实验记录选择性回退

`report.py` 与 `experiment.py` 支持 `--model-max-backtracks 32 --model-extend-backtracks 64 8`。报告记录总上限、初始上限、归堆阈值和实际回退。实验 manifest 同时保留原始参数，便于重跑。用真实 checkpoint 对发牌 seed 1504 生成统一报告，复现单模型命令的 348 次落子和 37 次回退。另以发牌 seed 1 从求解、生成 89 条监督样本、训练到文本和 JSON 报告，验证同一组参数贯穿完整实验。延长上限低于初始值时，实验在创建输出目录前拒绝运行。实测文件见 `reports/training_successor_positive_deeper_matched_1_50/report_extension_validation/`。

### 选择性回退下对照评分方式

在新发牌 seed 1601–1650 上固定六份 checkpoint、实际坐标、500 次落子与归堆 8 张时把回退上限从 32 提高到 64 的配置。组合评分和仅模型评分各进行 300 次游玩，45 条胜局均通过回放并核对 checkpoint 摘要。

| 评分 | 对照组 / 新增组胜局 | 平均落子 | 平均归堆 | 平均回退 |
| --- | ---: | ---: | ---: | ---: |
| 组合 | 10 / 11 | 139.67 | 9.35 | 36.94 |
| 仅模型 | 10 / 14 | 131.76 | 9.52 | 37.49 |

300 对中有 18 对同胜、3 对仅组合评分获胜、6 对仅模型评分获胜。仅模型评分的 3 场净增胜局来自新增正例组。用相同六份 checkpoint 和配置在发牌 seed 1651–1700 复核。逐局报告见 `reports/training_successor_positive_deeper_matched_1_50/selective_scoring_summary_1601_1650.json`。

### 在第二批发牌复核评分方式

固定模型、评分方式和回退配置，在发牌 seed 1651–1700 上分别得到组合评分 14/300 胜、仅模型评分 11/300 胜。第二批有 8 对同胜、6 对仅组合评分获胜、3 对仅模型评分获胜，25 条胜局均通过回放与 checkpoint 核对。

两批合计，两种评分各胜 35/600 局。600 对中有 26 对同胜、两种模式各有 9 对独胜。组合评分与仅模型评分的平均落子分别为 141.49 和 137.89，平均归堆为 8.70 和 8.54，实际延长回退的次数均为 128。当前继续使用组合评分默认。逐局报告见 `reports/training_successor_positive_deeper_matched_1_50/selective_scoring_summary_1651_1700.json`。

### 动作评分复用牌堆属性和已验证牌面

选择性回退的性能采样中，18 次游玩共提取 19,051 个候选的动作特征。特征批处理现在复用已验证的牌面，动作特征和启发式调整各自复用已读取的牌堆属性，通过移动会占用和腾出的空位判断可用空间是否减少。采样见 `reports/training_successor_positive_deeper_matched_1_50/selective_feature_profile_1601_1650/baseline.json`。

逐项复核了 4,741 条训练记录的 73,851 个候选特征和实时游玩的 19,051 个候选特征、模型分数与启发式调整，输出完全一致。固定发牌 seed 1651–1700 与六份 checkpoint，600 对前后运行的完整动作序列、落子、回退数和结束状态一致，25 条胜局再次通过回放。本机同一进程交替运行的累计用时，组合评分由 20.09 秒降至 19.26 秒，仅模型评分由 20.06 秒降至 19.41 秒。另验证了 12 对纯启发式游玩。详见 `reports/training_successor_positive_deeper_matched_1_50/selective_feature_reuse_1651_1700/comparison.json`。

### 审计同一牌面的多个已验证获胜动作

从训练发牌 seed 1–50 的三份扩展决策报告中提取 5,000 节点档两侧均找到解的 133 对决策，从原发牌重放了全部 266 条胜局分支。按发牌和实际坐标牌面去重后，34 个发牌共有 127 个局面和 257 条不同的获胜动作。124 个局面各有 2 条获胜动作，另 3 个各有 3 条。

同现用的 4,741 条监督记录相比，有 3 个局面重叠、2 个动作已收录。现用的 4,281 条对比记录中，这些获胜动作成为负例的次数为 0。下一步先用监督数据未覆盖的 124 个局面构建等量对照。两组使用同一发牌、牌面与参考轨迹，新增组记录同一牌面经回放证实的其他获胜动作。逐组来源见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_sets_audit/summary.json`。

### 构建等量的单动作与多获胜动作数据

`build_winning_action_sets.py` 从同一批训练报告建立两组共 4,865 条的监督数据。两组共享原有 4,741 条监督、124 个新增牌面的参考动作与进度标签，以及 4,281 条对比样本。多动作组在新增牌面记录所有额外获胜动作的候选索引、步号和轨迹摘要。124 个新增牌面中，122 个有两个获胜动作，两个有三个。

250 条已保存的解法均从记录的续搜起点重跑，动作与节点计数一致。监督与对比数据共 14,011 条均通过来源审计。额外动作的审计会复原其轨迹步之前的牌面，要求和参考动作的牌面完全相同。训练与辅助数据来自发牌 seed 1–50，首轮实战留出发牌 seed 1701–1750。构建和验证记录见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/`。

### 多获胜动作监督的训练诊断

有多个已验证动作的行，动作损失为这些动作的总预测概率的负对数。离线评估在两组共用的标注上统计是否选中任一已验证动作。进度损失仍以参考轨迹计算。三对 v4 模型按训练随机 seed 17、123、321 各跑五轮，隐藏层 128、batch 4、学习率 0.001，progress 和 comparison 权重均为 0.1。已核对模型摘要与训练划分。每对的多动作组都使用 124 条多目标行，单动作组仍使用一条参考动作。

在新增的 124 个训练牌面上，对三对模型使用同一份多动作标注。单动作组和多动作组首选任一获胜动作的次数分别为 285/372 和 289/372，首选参考动作的次数为 206/372 和 200/372。已验证动作的平均总概率分别为 60.85% 和 60.38%。逐样本分数及模型摘要见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/training_state_diagnostics.json`。下一步按组合评分、500 次落子及 32 到 64 步选择性回退，在独立发牌 seed 1701–1750 实测三对模型。

### 多获胜动作监督的首批独立实战

在发牌 seed 1701–1750 上固定组合评分、实际坐标、500 次落子及 32 到 64 步选择性回退。单动作组的三份模型分别胜 6、5、5 局，多动作组分别胜 2、3、2 局。

| 训练组 | 胜局 | 平均归堆 | 平均落子 | 平均回退 |
| --- | ---: | ---: | ---: | ---: |
| 单动作 | 16/150 | 10.41 | 136.59 | 36.27 |
| 多获胜动作 | 7/150 | 8.00 | 129.77 | 39.15 |

150 对中有 4 对同胜、12 对仅单动作组获胜、3 对仅多动作组获胜。全部 23 条胜局通过回放与 checkpoint 核对。独立实战的方向与训练内首选次数的变化不同。固定模型和设置，在新发牌 seed 1751–1800 复核。逐局结果见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/holdout_summary_1701_1750.json`。

### 在第二批发牌复核多获胜动作监督

沿用六份模型、组合评分与选择性回退配置，在发牌 seed 1751–1800 上两组各胜 7/150 局。14 条胜局通过回放。150 对中有 1 对同胜、两组各有 6 对独胜。单动作组与多动作组的平均归堆分别为 7.24 和 7.55，平均回退分别为 36.23 和 38.70。

两批合计，单动作组和多动作组分别胜 23/300 和 14/300 局，平均归堆分别为 8.83 和 7.77。胜局差来自首批。下一步用同样六份模型在这 100 个独立发牌上改用固定 64 步回退，检查按归堆数延长的条件是否改变两组差距。逐局结果见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/holdout_summary_1751_1800.json`。

### 固定回退上限核对多动作实战差距

在同一批发牌 seed 1701–1800 用六份原 checkpoint 重跑，将回退上限固定为 64。固定档下单动作组和多动作组分别胜 25/300 和 17/300 局，平均归堆为 9.59 和 8.97。两组均保留原选择性回退的胜局及完整动作路径，分别新解出 2 局和 3 局。额外落子分别为 14,294 和 14,444 次，固定档下仍有 8 局胜局差距。42 条固定档胜局均通过回放与模型摘要核对。逐局预算对照见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/backtrack_gate_comparison_1701_1800.json`。

下一轮将保留参考动作损失，在多动作行上与获胜动作总概率损失各用一半权重。用同样数据、训练随机 seed 和超参数训练后，在未使用的发牌 seed 1801–1850 同时与两个原组比较。采用原组合评分、500 次落子与 32 到 64 步选择性回退。

### 多动作行支持参考动作与获胜集合的混合损失

`train_policy.py --winning-set-loss-weight` 控制多动作行上获胜动作总概率损失所占比例，剩余权重用于参考动作的交叉熵。默认 1 对应原多动作训练，设置 0 对应原参考动作训练。离线正确率仍按给定标注判断，局面进度仍用参考轨迹。

用含 124 条标注的 156 行数据在 CPU 训练两轮。以提交 `79a54ad` 为基线，权重 0 与原单动作训练的全部参数张量一致，权重 1 与原多动作训练的全部参数张量一致，等权混合得到不同的参数。权重记录在训练摘要和 checkpoint 中。验证见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/loss_weight_smoke/verification.json`。

### 参考动作与获胜集合等权训练的诊断

沿用 4,865 条监督数据、4,281 条对比数据和原三组随机 seed，完成权重 0.5 的三份五轮 v4 训练。每份 checkpoint 均核对了实际权重、输入摘要和发牌划分。三组评估使用相同的 124 个多动作训练牌面。

| 训练目标 | 首选参考动作 | 首选任一获胜动作 | 已验证动作平均总概率 |
| --- | ---: | ---: | ---: |
| 参考动作 | 206/372 | 285/372 | 60.85% |
| 获胜动作集合 | 200/372 | 289/372 | 60.38% |
| 等权混合 | 208/372 | 285/372 | 60.77% |

等权组的参考动作首选次数回到单动作组附近。在固定的新发牌 seed 1801–1850 上对照三组。训练摘要和诊断见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/mixed_loss/`。

### 等权混合的首批三组实战

在独立发牌 seed 1801–1850 上固定九份 checkpoint、组合评分、实际坐标、500 次落子及 32 到 64 步的选择性回退。两份配对报告共用单动作组，逐局核对重复运行的结果和胜局轨迹。三组的 27 条胜局通过回放及 checkpoint 摘要校验。

| 训练目标 | 胜局 | 平均归堆 | 平均落子 |
| --- | ---: | ---: | ---: |
| 参考动作 | 9/150 | 7.81 | 120.91 |
| 获胜动作集合 | 8/150 | 7.93 | 137.29 |
| 等权混合 | 10/150 | 8.03 | 122.52 |

等权组相对单动作组在三个训练随机 seed 上分别多 1 胜、多 2 胜、少 2 胜。两组有 2 对同胜，7 对仅单动作组胜，8 对仅等权组胜。下一步固定九份模型与同一配置，在发牌 seed 1851–1900 复核。逐局结果见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/mixed_loss/holdout_summary_1801_1850.json`。

### 在第二批独立发牌复核等权混合

固定九份 checkpoint 和选择性回退配置，在发牌 seed 1851–1900 上，单动作、获胜动作集合、等权混合三组分别胜 5/150、9/150、6/150 局，平均归堆为 6.73、8.60、7.65。20 条胜局均通过回放和模型摘要核对。

两批合计分别胜 14/300、17/300、16/300 局。两批胜局数最高的组分别是等权混合和获胜动作集合。本次继续保留已有训练默认，随后在同一批发牌用固定 64 步回退核对预算对差异的影响。逐局结果见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/mixed_loss/holdout_summary_1851_1900.json`。

### 等权混合和原两组的固定回退对照

固定发牌 seed 1801–1900、九份 checkpoint、组合评分和 500 次落子，将回退上限固定为 64。固定档的 58 条胜局均通过回放和 checkpoint 核对，选择性回退已有的 47 条胜局保留相同路径和计数。

| 训练目标 | 选择性回退胜局 | 固定回退胜局 | 固定档额外落子 |
| --- | ---: | ---: | ---: |
| 参考动作 | 14/300 | 19/300 | 13,882 |
| 获胜动作集合 | 17/300 | 21/300 | 13,503 |
| 等权混合 | 16/300 | 18/300 | 13,709 |

等权组在固定回退档多解 2 局，仍与另外两组接近，延续保留现有训练权重默认。逐局预算对照见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/mixed_loss/backtrack_comparison_1801_1900.json`。

### 候选批次复用同一份牌面张量

实时选步、离线评估、监督和对比训练现在共用候选输入构建函数。牌面向量在拼接候选特征之前使用张量视图，最终模型输入仍是连续张量。核对 4,865 条监督数据中 74,683 个候选的输入张量，值逐项一致。

用 156 条监督和 64 条对比样本分别按权重 0、0.5、1 训练两轮，训练指标和模型参数张量均与提交 `0365076` 一致。固定九份 checkpoint 在发牌 seed 1851–1900 复核 450 对完整游玩，动作序列、结果和回退计数均一致，20 条胜局再次通过回放。本机累计用时从 25.45 秒降至 23.63 秒。验证见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/candidate_input_reuse_1851_1900/comparison.json`。

下一轮比较同一批已验证牌面上的参考动作选择。124 个牌面中，46 个有已存档的更短解法，涉及 24 个发牌 seed。更换参考后，已知解法的剩余步数中位数减少 2 步，最大减少 25 步。逐动作长度见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shorter_reference_analysis.json`。

### 用已存档的更短解法更换参考动作

`build_winning_action_sets.py --reference shortest` 在已经验证的动作及其存档轨迹中按剩余步数选择参考，同长度时沿用输入顺序。固定原报告和基础监督数据后，新构建的两份数据各 4,865 行，共用原 4,281 条对比数据。250 条证据轨迹文件逐字节相同，获胜动作集合也相同。46 个替换行使用所选动作对应的轨迹和进度，其他监督行一致。两份新数据均通过来源审计。

下一步用新单动作数据按原三组随机 seed 和超参数训练，保留参考动作及对应进度标签的联合变化。在独立发牌 seed 1901–1950 与原单动作模型比较，固定组合评分、500 次落子和 32 到 64 步选择性回退。明细见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/verification.json`。

### 较短参考动作的训练排序诊断

沿用原三个训练随机 seed、五轮训练、隐藏层 128、batch 4、学习率 0.001 和 progress、comparison 权重 0.1。三份模型均使用 4,865 条监督数据和 4,281 条共用对比数据。已核对输入摘要、发牌划分和 checkpoint 摘要。

在更换参考动作的 46 个训练牌面上，三对模型共进行 138 次配对评分。较短动作的首选次数由 33/138 增至 45/138，平均排名由 4.43 提升到 4.07，分数高于原参考动作的次数由 36/138 增至 51/138。用同一份 checkpoint 分别编码原记录和新记录，所有候选分数一致，验证了 v4 动作评分对记录中剩余步数字段的屏蔽。训练内结果见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/training_state_diagnostics.json`。

### 较短参考动作的首批独立实战

发牌 seed 1901–1950 固定组合评分、实际坐标、500 次落子和 32 到 64 步选择性回退。原参考组和较短参考组分别胜 15/150 和 11/150 局，平均归堆 10.18 和 9.53，平均落子 153.77 和 152.41。150 对中有 6 对同胜、9 对仅原参考组胜、5 对仅较短参考组胜。较短参考组三个训练随机 seed 的胜局变化分别为 0、少 6、多 2。

26 条胜局均通过回放、计数和 checkpoint 核对。下一批沿用六份模型和同一配置，在 seed 1951–2000 复核。逐局记录见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/holdout_summary_1901_1950.json`。

### 在第二批发牌复核较短参考动作

用同样六份模型和选择性回退配置，在发牌 seed 1951–2000 上，原参考组胜 3/150 局，较短参考组胜 6/150 局。9 条胜局均通过回放和模型摘要核对。150 对中有 1 对同胜、2 对仅原参考组胜、5 对仅较短参考组胜。

两批合计分别胜 18/300 和 17/300 局，平均落子 137.74 和 136.38，平均归堆 8.09 和 8.32。较短参考的训练内排序变化已确认，两批实战的胜局差方向相反，保留默认参考选择。逐局记录见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/holdout_summary_1951_2000.json`。

### 策略游玩复用已经通过查重的后继

候选动作仍先通过 `apply_move()` 检查，再核对是否到达已访问牌面。选中时直接保留已经构建的后继和牌面键，回退历史保留原牌面与未尝试的候选。

与提交 `23e8bc2` 比较，发牌 seed 1951–2000 的六份固定模型共 300 对游玩，完整动作序列、实际回退、归堆数和结束结果逐局一致，9 条胜局通过回放。规则层的动作执行检查和牌面键计算各少 36,306 次，牌面复制少 36,202 次。本机累计用时由 10.94 秒降至 10.20 秒。另有 27 对覆盖零回退、固定回退、不同评分和等价牌面判定。明细见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/reuse_successor_1951_2000/comparison.json`。

### 策略游玩增量更新牌面键

沿用求解器的牌堆键更新，候选移动后复用未变化的牌堆键。回退保存并恢复完整的实际坐标键，启用等价牌面时由完整键生成查重用的等价键。

在发牌 seed 1901–1950 固定六份模型和选择性回退配置，与提交 `8bb6b5f` 比较。300 对游玩的完整路径、结束结果及各局计数逐项一致，26 条胜局通过回放。完整牌面键计算由 74,950 次降到 300 次，其余 74,650 次通过更新牌堆键得到。本机累计用时由 13.86 秒降至 12.93 秒。另用 27 对游玩核对不同评分、回退和等价牌面配置，并在 8,166 次更新时立即重建完整键核对。明细见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/incremental_keys_1901_1950/comparison.json`。

### 牌面键优化后的策略游玩性能采样

固定六份模型在发牌 seed 1901、1925、1975 上使用组合评分和选择性回退。18 次游玩均复现已有的结果和计数。候选评分共 1,394 次，累计约 0.801 秒。同一批中模型的设备设置和推理模式设置也各执行 1,394 次，累计约 0.137 和 0.068 秒。整个游玩入口的累计用时约 1.055 秒，计时包含性能采样开销。明细见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/inference_profile/summary.json`。

### 策略游玩在每局复用推理准备

组合评分和纯模型评分在一局第一次评分时准备模型，当局后续评分复用模型设备和推理模式。纯启发式和零步游玩跳过模型准备。

相对提交 `683c6aa`，用六份固定 checkpoint 在发牌 seed 1951–2000 进行 300 对 CPU 游玩。完整动作、结束结果和回退次数逐局一致，9 条胜局通过回放。模型设备设置和推理模式设置各由 34,660 次减至 300 次，前向计算仍为 34,660 次。带调用计数的本机累计用时由 22.85 秒降至 18.67 秒。另有 30 对用来覆盖零步、零回退、固定回退、评分模式和等价牌面配置，并在 1,609 个牌面逐一核对 8,896 个候选分数，覆盖本机 CPU 下的默认设备、`auto` 和显式 `cpu`。明细见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/inference_reuse_1951_2000/comparison.json`。

### 离线评估复用推理准备和候选特征

离线评估在首条有效样本上准备模型，随后复用同一评分器。每条样本仍经验证，牌面和候选动作特征各构建一次。

相对提交 `344cf5a`，用六份固定 checkpoint 评分 4,865 条监督样本，其中 124 条含多个已验证获胜动作。448,098 个候选分数与六份评估摘要逐项一致。特征构建由 58,380 次减至 29,190 次，设备和推理模式设置各由 29,190 次减至 6 次。带调用计数的本机 CPU 累计用时由 22.80 秒降至 14.46 秒。另核对 v2、v3 结构在各 64 条样本上的一致性，并通过命令行复核真实模型的 3,073/4,865 条判对结果。明细见 `reports/training_successor_positive_deeper_matched_1_50/winning_action_set_training/shortest_reference/dataset_inference_reuse/comparison.json`。

### 桌面版扩大预算时重复执行的搜索

在独立发牌 seed 2001–2050 上，按桌面版默认设置进行 5,000 节点对称搜索，深度上限为 200。首轮解出 38/50 局。其余 12 局均触发节点上限，同排序从原牌面以 10,000 节点重试后新增 4 胜。42 条胜局路径均可回放。

对 12 局逐项比对实际展开的牌面和候选动作产生的后继。首轮的展开和探查顺序均为重试的前缀。在重试的 83,341 次展开和 249,198 次合法后继探查中，分别有 45,947 次和 138,196 次重复此前的工作。带计数的重试在本机累计约 7.00 秒。下一步在节点上限处保留待扩展队列与未试完的候选，验证续搜能复现独立的 10,000 节点结果。逐局记录见 `reports/gui_same_priority_retry_overlap_2001_2050/summary.json`。

### 求解器保留队列以扩大同排序预算

`solve_with_continuation()` 在节点上限处保留队列、已见牌面和当前候选位置。续搜使用增加后的总预算，并接受新的取消回调。普通 `solve()` 仍按一次性预算返回结果和观察事件。

发牌 seed 2001–2050 上，首轮结果全部复现，12 次续搜均与从头运行 10,000 节点的动作、计数和结束结果一致，4 条续搜胜局通过回放。重试阶段的实际展开从 83,341 次减少到 37,394 次，合法后继探查从 249,198 次减少到 111,002 次，本机累计用时从 6.70 秒降到 2.88 秒。另有 40 组覆盖不同排序、牌面判定和深度的多档暂停复核，以及 4 组独立的普通搜索观察器核对。明细见 `reports/solver_continuation_2001_2050/comparison.json`。

### 桌面版接入同排序续搜

「加大预算重试」接着原搜索继续，累计上限由 5,000 增至 10,000 节点。「换排序重试」仍从当前牌面重新搜索。换排序先失败时保留原搜索队列。停止和牌面变化会清除旧队列。

在本机 Tkinter 实测，seed 2007 的加大预算重试播放完 103 步并获胜，窗口保存的 trace 可按 10,000 节点从头重跑，路径和计数一致。相同牌局的续搜提示只显示第一步。seed 2023 核对了换排序失败后仍能同排序续搜、停止正在续搜的工作线程以及手动走牌后失效。轨迹与检查记录见 `reports/gui_search_continuation_smoke/summary.json`。

### 多档策略回退的重复评分

六份固定 checkpoint 在独立发牌 seed 2051–2100 各使用 0、16、32、64 步固定回退，保持 CPU、组合评分、实际坐标和 500 次落子上限。逐一比较评分前的牌面键和合法动作列表。300 对模型与发牌组合中，每个低档的评分序列都是下一档的前缀。四档分别获胜 0、12、19、25 局，56 条胜局路径均通过回放。

四档单独运行共评分 112,357 个牌面，其中相邻预算间重复 61,110 次，约占 54%。重复牌面含 503,853 次候选动作评分。下一步让一条策略运行产出多档结果，并逐档比对独立运行的完整动作路径、回退数和结束状态。明细见 `reports/policy_backtrack_budget_overlap_2051_2100/summary.json`。

### 用一次策略游玩生成多档回退结果

`play_game_backtrack_sweep()` 在每一档耗尽时保留该档路径快照，随即提升回退上限并复用余下候选与已访问牌面。共享游玩仍按原规则计入落子和回退。

与提交 `9072658` 对照，六份固定模型在发牌 seed 2051–2100 的 1,200 个分档结果，完整动作、回退和结束状态全部一致，56 条胜局通过回放。评分牌面由 112,357 减至 51,247，候选动作评分由 868,260 减至 364,407。用同一组调用计数进行本机 CPU 对照，累计用时由 70.64 秒降至 31.64 秒。另有 117 个结果覆盖零步、零回退、短步数上限、等价牌面、纯模型、纯启发式和原有选择性回退。明细见 `reports/policy_backtrack_budget_sweep_2051_2100/comparison.json`。

### 配对命令支持多档固定回退

`compare_policy.py --backtrack-budgets 0 16 32 64` 对每份模型和发牌游玩一次。输出根目录的 `sweep.json` 索引各档摘要，子目录沿用单档的报告与轨迹格式。

在 seed 2051–2100 上，对两份真实 checkpoint 执行命令，四份分档报告与四次单独运行逐字节一致。19 条胜局 trace 逐字节一致且通过回放，其中两条用原 checkpoint 重跑了动作和计数。重复使用现有输出目录与混用选择性回退参数的检查均通过。明细见 `reports/compare_policy_backtrack_sweep_2051_2100/verification.json`。

### 首批固定回退档的评分方式对照

在发牌 seed 2051–2100 上固定六份 checkpoint、实际坐标和 500 次落子。回退上限为 0、16、32、64 时，组合评分与纯模型分别胜 0 对 0、12 对 10、19 对 16、25 对 25，每档各有 300 组模型与发牌配对。64 步档有 17 组同胜，另有 8 组仅组合评分获胜、8 组仅纯模型获胜。新增的 51 条纯模型胜局全部通过回放。

本批在 16 和 32 步档观察到少量组合评分净增胜局。下一步在发牌 seed 2101–2150 独立复核四档。逐局结果见 `reports/policy_scoring_by_backtrack_budget_2051_2100/summary.json`。

### 独立复核四档预算下的评分方式

发牌 seed 2101–2150 上，以相同六份 checkpoint 和配置复核。0、16、32、64 步档的组合与纯模型胜局分别为 1 对 2、14 对 17、23 对 24、33 对 36。150 条胜局全部通过回放。两批合计各档有 600 组配对，两种评分依次胜 1 对 2、26 对 27、42 对 40、58 对 61。中档的首批优势在新一批没有复现，保留组合评分默认。

64 步档比 32 步档分别增加 16 和 21 胜。下一步用两批固定预算结果复核按归堆数选择性延长时保留多少额外胜局，以及额外落子成本。逐局结果见 `reports/policy_scoring_by_backtrack_budget_2101_2150/summary.json`。

### 两批牌局上的选择性回退门槛

用 seed 2051–2150 的 32 和 64 步固定结果估算各条件，按评分方式分别汇总。表中的额外落子与固定 32 步相比，新增胜局只计固定 32 步未解出的牌局。

| 从 32 步扩大到 64 步的条件 | 组合评分新增胜局 | 额外落子 | 纯模型新增胜局 | 额外落子 |
| --- | ---: | ---: | ---: | ---: |
| 固定 64 步 | 16 | 37,438 | 21 | 36,465 |
| 已归堆至少 4 张 | 16 | 25,561 | 20 | 24,954 |
| 已归堆至少 8 张 | 11 | 12,251 | 18 | 12,330 |
| 已归堆至少 12 张 | 8 | 6,084 | 11 | 5,133 |

另在两批牌局分别取样，72 次实际选择性游玩的完整路径与所选固定档一致。已有的 8 张条件约使用固定扩档额外落子的三分之一，保留的胜局随评分方式和样本批次变化。4 张与 12 张使用同一批结果评估，列为成本与胜局取舍的对照。明细见 `reports/policy_adaptive_thresholds_2051_2150/summary.json`。

### 多档策略评估的特征开销

固定六份 checkpoint，在 seed 2051、2075、2101、2125 上采样 24 次四档策略游玩，96 个分档计数和可核对的路径摘要均复现。采样总计 3.16 秒，包含采样开销。候选特征构建累计约 1.16 秒，其中牌面特征约 0.76 秒、动作特征约 0.38 秒。牌面转字典与动作转字典约为 0.16 和 0.01 秒，模型前向约 0.58 秒。牌面特征内部，牌位置映射约 0.27 秒。

先在相同特征契约下对照固定牌序的位置数组，检查真实数据与完整策略路径，再根据耗时判断是否需要扩展到直接读取规则层对象。明细见 `reports/policy_feature_profile_2051_2150/summary.json`。

### 按固定牌序写入位置特征

直接写入已知牌的特征位置。缺牌仍用四个零表示，牌序和特征尺寸沿用已有 checkpoint。4,865 条监督样本的牌面与候选特征逐项相等。七次交替跑完整批牌面编码，中位用时由 0.166 秒降至 0.147 秒。

与提交 `72a0de8` 比较，固定六份模型、组合评分、64 步回退，在发牌 seed 2101–2150 复现 300 对完整路径、回退和结束结果，33 条胜局通过回放。本机 CPU 累计用时由 36.46 秒降至 35.70 秒。明细见 `reports/policy_feature_indexed_locations_2101_2150/comparison.json`。

### 候选动作编码复用源牌列

候选动作的移动牌、源列是否腾空、是否露出低牌都由同一次源列查询得到。4,865 条监督样本的 74,683 个候选向量逐项一致，另核对 160 个含缺省字段或越界位置的旧输入。七次动作编码的中位用时由 0.210 秒降至 0.169 秒。

在发牌 seed 2151–2200 固定六份模型、组合评分与 64 步回退，300 对完整轨迹和结束结果一致，15 条胜局通过回放。整局本机 CPU 累计用时为 43.39 和 43.37 秒，差异很小。明细见 `reports/policy_feature_move_column_reuse_2151_2200/comparison.json`。

### 从既有牌面键构建候选输入的原型

将 4,865 条真实监督样本还原为规则层局面。对照直接序列化和从完整牌面键重建列表的原型，牌面字典及 74,683 个候选特征逐项相等。五次跑完整批数据，已有键转换的中位用时约 0.016 秒，直接序列化约 0.055 秒。计入牌面转换和候选特征构建时，中位用时为 0.391 秒和 0.467 秒。此对照预先持有完整键，下一步在真实游玩复用已计算的键，并单独核对分数、回退和完整路径。明细见 `reports/policy_existing_key_encoding_prototype/comparison.json`。

### 策略游玩沿用已有键构建候选输入

使用当局已计算的实际坐标键构建评分输入，按局复用每张牌的记录。等价牌面键用于查重，评分仍按实际坐标。直接单次评分入口仍可根据规则对象构建输入。

相对提交 `2942427`，六份模型在发牌 seed 2151–2200 的 300 对 CPU 游玩中，完整路径、回退和结束计数一致，15 条胜局通过回放。59,391 次牌面转换复用现有键，累计用时从 51.21 秒降到 49.79 秒。额外 18 对对照覆盖两种评分、实际坐标和等价牌面判定，3,139 个牌面的 26,947 个候选分数逐项一致。明细见 `reports/policy_existing_key_encoding_2151_2200/comparison.json`。

### 失败数据采集的牌面复制开销

固定六份 checkpoint，在发牌 seed 2151、2175、2200 上采样 18 次失败窗口采集，逐局核对胜负、退出原因和落子数与零回退策略游玩一致。采集累计 4.15 秒，包含采样开销。980 次完整牌局复制合计约 2.39 秒，其中 534 次用于查找可接受的后继，446 次用于判断候选是否减少空当和空列。评分与样本记录还合计执行 892 次牌面转字典。

优先让两处探查沿用规则层的搜索牌堆复制。用真实 checkpoint 比对生成的失败窗口、终止原因和诊断字段。明细见 `reports/policy_failure_collection_profile_2151_2200/summary.json`。

### 失败窗口采集复用轻量牌堆复制

候选查重和缓冲区诊断复用求解器的牌堆布局复制，然后继续执行正常合法性检查。固定六份模型，在发牌 seed 2151–2200 比较 300 对失败窗口，终止数据和 3,397 条样本的全部字段一致。21,628 次完整复制改为轻量复制，本机 CPU 累计用时由 28.92 秒降至 16.70 秒。真实命令行在三局上生成 30 条记录，输出与旧实现逐字节一致。明细见 `reports/policy_failure_collection_light_clone_2151_2200/comparison.json`。

### 失败窗口采集复用推理准备和牌面键

失败窗口采集按局准备模型，评分时复用已经用于访问检查的实际坐标键。固定六份模型，在发牌 seed 2201–2250 比较 300 对失败窗口，全部终止信息和 3,383 条样本逐字段一致。设备和推理模式设置各由 7,781 次减至 300 次，评分时的 7,781 次牌面转换均沿用已有键。本机 CPU 累计用时由 16.08 秒降至 14.32 秒。真实命令行另生成 35 条记录，与旧实现逐字节一致。明细见 `reports/policy_failure_collection_prepared_2201_2250/comparison.json`。

### 失败窗口采集复用已接受的后继

候选通过合法性检查和查重后，采集器复用已构建的后继及其牌面键，并用同一后继计算缓冲区变化。失败窗口仍保留动作前的牌面和终止候选的诊断。

固定六份模型，在发牌 seed 2251–2300 上比较 300 对结果，终止信息及 3,432 条样本逐字段一致。累计少执行 16,938 次动作检查、8,469 次完整牌面键构建和 8,469 次布局复制。本机 CPU 累计用时由 13.53 秒降至 12.51 秒。命令行在三局生成的 36 条记录与旧实现逐字节一致。明细见 `reports/policy_failure_collection_successor_reuse_2251_2300/comparison.json`。

### 只为最终失败窗口构建完整记录

游玩时在固定大小的队列中保留动作前牌面和已接受的后继，终局时才序列化保留的失败记录。固定六份模型，在发牌 seed 2301–2350 上比对 300 对结果。终止信息和 3,404 条记录全部一致，完整记录构建从 7,947 次减至 3,404 次，本机 CPU 累计用时由 7.76 秒降至 7.29 秒。命令行生成的 36 条记录逐字节一致。另以测试覆盖胜局跳过记录构建、步数截断和原牌面保留。明细见 `reports/policy_failure_collection_deferred_records_2301_2350/comparison.json`。

### 循环对比标签的查重证据核验

固定六份模型重跑发牌 seed 2301–2350，按原轨迹的访问集合逐个检查候选后继。183 个循环终止牌面的每个合法后继均已访问。旧对比器输出 43 对，所有偏好动作和拒绝动作都回到已访问牌面。另有 611 个保留的非终止决策先跳过了合计 667 个已访问后继，随后接受了可走到新牌面的动作。

下一步用这些已实际发生的查重决策生成对比，保留终止牌面用于诊断。明细见 `reports/policy_loop_comparison_evidence_audit_2301_2350/audit.json`。

### 循环对比改用已执行的查重决策

失败窗口记录被判定会回到已访问牌面的候选索引。对比器将实际选中的新后继作为偏好动作，将此前拒绝的候选作为负例。循环终止牌面继续用于诊断。旧窗口仍可读取，缺少查重证据的行计入 `rows_without_evidence`。

六份模型在发牌 seed 2351–2400 中生成 3,432 条窗口记录，原字段和终止信息逐项一致。按完整候选证据核验 668 对，偏好动作均进入新牌面，拒绝动作均回到已访问牌面。每条最多一对的默认设置输出 605 对，175 个循环终止牌面留作诊断。命令行验证了旧窗口的报告及新比较样本经训练入口读取和编码。明细见 `reports/policy_loop_comparison_verified_2351_2400/verification.json`。

### 训练区间循环标签与已知解法的冲突

六份模型在原训练发牌 seed 1–50 采集了 584 条循环对比，按实际坐标牌面及动作对去重后为 546 条。两条对比拒绝了已有轨迹证实的获胜动作。其余对比中，没有发现不同采集轨迹互相反向的动作对，也没有与已有 4,281 条对比重复或反向的精确动作对。

排除两条已知冲突后有 544 条候选。按发牌逐个匹配现有对比数，可等量替换 465 条，涉及 37 个发牌 seed。余下 79 条来自原对比集没有样本的六局。下一步用同一监督数据、相同逐发牌对比条数构造训练对照。明细见 `reports/policy_loop_training_overlap_1_50/audit.json`。

### 循环对比的逐发牌等量训练输入

两组使用同一份 4,865 条单动作监督数据。对照使用已有的 4,281 条对比，实验组用经过审计的 465 条循环对比替换同一发牌的原条目，其余 3,816 条相同。两份对比逐发牌样本数一致，并由训练入口读入复核。固定替换随机种子为 240125，重建后的摘要一致。输入、替换位置及重建脚本见 `reports/policy_loop_matched_comparisons_1_50/`。

### 三组成对训练与共同样本排序

两组均用 CPU、五轮训练、批大小 4、隐藏层宽度 128、学习率 0.001，进度和对比损失权重各为 0.1。训练随机种子为 17、123、321，数据划分逐对一致。三份对照的权重逐项复现了此前的单动作模型。

在相同 465 条训练内循环对比上，三组模型累计将正确排序从 227/1,395 提高到 270/1,395。原有对照的被替换项由 1,184/1,395 降至 1,178/1,395，共有项由 9,673/11,448 降至 9,660/11,448。独立实战预先固定发牌 seed 2401–2450，主配置采用组合评分、实际坐标、500 次落子和按归堆数从 32 增至 64 步的选择性回退，另记录四档固定回退结果。训练输入、运行参数、checkpoint 摘要和比较结果见 `reports/policy_loop_matched_comparisons_1_50/`。

### 循环对比训练的首批独立实战

在发牌 seed 2401–2450 的 150 组模型与牌局配对上，选择性回退时原对照胜 6 局，循环对比组胜 13 局。双方同胜 2 局，仅原对照胜 4 局，仅循环对比组胜 11 局。循环对比组平均归堆从 8.61 增至 10.34，平均落子从 159.04 降至 156.49。

固定回退 0、16、32、64 档的胜局依次为 1 对 0、2 对 2、4 对 10、6 对 15。五个配置的 59 条胜局轨迹均通过回放，主配置还各抽取一条胜局重跑并确认动作和计数。用相同 checkpoint 与配置在发牌 seed 2451–2500 复核。逐局记录见 `reports/policy_loop_matched_comparisons_1_50/holdout_2401_2450/summary.json`。

### 循环对比训练的第二批独立实战

在发牌 seed 2451–2500 上，选择性回退时原对照胜 7/150 局，循环对比组胜 8/150 局。两组获胜的模型与牌局配对没有重叠。两组的平均归堆分别为 7.41 和 8.89，平均落子为 130.74 和 154.74。固定回退 0、16、32、64 档的胜局依次为 0 对 0、1 对 3、4 对 7、7 对 9。46 条胜局均通过回放。逐局记录见 `reports/policy_loop_matched_comparisons_1_50/holdout_2451_2500/summary.json`。

### 两批循环对比实战的合并复核

同一发牌的三组模型配对保留在一起，按两个独立发牌批次分别做 10,000 次重采样。主配置合计原对照胜 13/300 局，循环组胜 21/300 局。胜率差为 2.67 个百分点，重采样中间 95% 的范围约为 −0.67 至 6.33 个百分点。三个训练随机种子的循环组净胜局变化分别为少 1、多 3、多 6。

固定 0、16、32、64 步回退档分别为 1 对 0、3 对 5、8 对 17、13 对 24，两批共核验 105 条胜局轨迹。当前保留原训练默认。下一轮固定这六份模型，在已有 100 个独立发牌上使用纯模型评分核查循环对比的收益是否依赖启发式重排。明细见 `reports/policy_loop_matched_comparisons_1_50/pooled_holdout_2401_2500.json`。

### 同一批牌局改用纯模型评分

固定六份 checkpoint 和发牌 seed 2401–2500，仅移除启发式重排。选择性回退时，两批的原对照与循环组分别胜 6 对 13 和 6 对 10 局，合计为 12 对 23 局。合计固定 32 步胜 7 对 15 局，固定 64 步胜 13 对 24 局。纯模型三档共 94 条胜局通过回放。

在这些模型与牌局上，两种评分的循环组均有净增胜局。复用了同一批发牌和三组训练随机种子，两个评分条件的结果存在关联。下一步用不同训练随机种子和一批新发牌验证收益是否稳定。明细见 `reports/policy_loop_matched_comparisons_1_50/scoring_comparison_2401_2500.json`。

### 用新的训练随机种子重复等量对照

将训练随机种子换为 71、211、509。两组继续使用同一份 4,865 条监督样本和各 4,281 条对比，差异仍是同一批 465 条逐发牌等量替换。沿用此前的模型宽度、训练轮数、批大小和损失权重。六份 CPU checkpoint 已核对输入摘要及数据划分，发牌 seed 2501–2550 与各训练数据列表均无交集。独立评估计划、命令和模型摘要见 `reports/policy_loop_new_training_seeds/`。

### 新的训练随机种子和发牌的实战复核

在 seed 2501–2550 上，选择性回退时两组各胜 12/150 局，其中 6 局同胜、各有 6 局只在一组获胜。固定 32 步两组各胜 8 局，固定 64 步为原对照 13 局、循环组 12 局。65 条胜局轨迹都已核对模型摘要和回放。

本次同时更换了训练随机种子与发牌，观察到两组结果接近。保留原训练默认，下一步检查逐发牌替换是否还改变了训练对比的归堆进度分布。逐局数据见 `reports/policy_loop_new_training_seeds/holdout_2501_2550/summary.json`。

### 等量替换前后的牌面归堆进度

465 条被替换的原对比平均归堆 18.42 张，补入的循环对比平均归堆 4.73 张。整批 4,281 条对比的平均归堆由 19.24 张降至 17.76 张，已归堆至多 4 张的样本从 574 条增至 743 条。逐发牌等量替换同时改变了牌面阶段的分布。

原对比中可按同一发牌与同一归堆张数匹配 225 条循环对比，按四档归堆范围可匹配 401 条。下一步固定同一批 225 条新增对比，以同发牌随机替换为对照，检查进一步保持归堆张数的影响。明细见 `reports/policy_loop_comparison_phase_audit/audit.json`。

### 构造同发牌、同归堆张数的替换对照

两组都加入相同的 225 条已审计循环对比，覆盖 37 个发牌 seed，并保持相同监督输入、对比总数和逐发牌样本数。按归堆张数匹配的一组保留原对比集完整的逐发牌归堆分布。按发牌随机替换的一组，移出的对比平均归堆 20.16 张，整批对比均值降至 18.43 张。两份数据及 manifest 均通过逐字节重建校验。输入摘要、替换行号及脚本见 `reports/policy_loop_phase_matched_training/`。

### 归堆进度对照的成对训练

以训练随机种子 71、211、509 完成六份 CPU 模型。两组使用相同的 4,865 条监督样本和各 4,281 条对比，逐对核对了输入摘要、模型摘要及数据划分。独立发牌 seed 为 2551–2600，主配置沿用选择性回退，另记录固定 32 步和 64 步。六份 checkpoint 与预先记录的评估设置见 `reports/policy_loop_phase_matched_training/`。

### 归堆进度对照的首批实战

在发牌 seed 2551–2600 上，按发牌随机替换与按发牌及归堆张数匹配两组，选择性回退时分别胜 13/150 和 9/150 局，固定 32 步时胜 11 对 8 局，固定 64 步时胜 14 对 9 局。选择性回退主配置下，三份匹配归堆的模型分别少胜 1 局、持平和少胜 3 局。三档共 64 条胜局已逐条通过回放。

这批结果比较了两种替换方式。下一步把同训练随机种子、使用完整原对比的 checkpoint 放到同一批发牌和预算下，核对两种替换各自相对于原训练的表现。明细见 `reports/policy_loop_phase_matched_training/holdout_2551_2600/summary.json`。

### 补齐完整原对比基线

在相同发牌和设置下加入训练随机种子相同的三份原对比模型，并再次验证数据划分。选择性回退时，完整原对比、按发牌随机替换、逐发牌匹配归堆的胜局分别为 7、13、9 局，每组 150 局。固定 32 步时为 3、11、8 局，固定 64 步时为 9、14、9 局。新补的 19 条胜局全部通过回放。

该批结果中，随机替换的胜局净增大于等归堆替换。原训练默认继续保留，现有结果尚不足以稳定预测新训练随机种子上的优势。逐局记录见 `reports/policy_loop_phase_matched_training/holdout_2551_2600/with_original.json`。

### 测量两轮 CPU 训练的重复编码

使用 4,865 条监督样本和 4,281 条比较样本，固定 CPU 单线程，正常入口训练两轮。带采样的总用时为 26.61 秒，包含 14,595 次监督特征构建和 18,292 次对比特征构建。后者累计 4.22 秒，调用来自读入校验、两轮损失计算和训练后的排序评估。

先仅为 CPU 对比训练准备可复用的输入，核对训练指标、参数和耗时，再决定是否扩展到监督特征。采样文件与运行脚本见 `reports/policy_training_feature_profile/`。

### CPU 对比训练复用候选输入

CPU 计算对比损失时，可在训练和训练后评估之间复用相同的两动作输入。缓存张量的负载上限为 32 MiB，其余设备及超量数据沿用逐条构建。使用 4,865 条监督和 4,281 条对比的两轮训练，对比特征构建由 18,292 次减至 8,562 次，训练指标、checkpoint 参数及元数据逐项一致。额外核对了按发牌留出、状态价值损失和缓存关闭时的结果。

全量实测两次交换运行顺序，用时分别为原版 20.19 秒、缓存 14.50 秒，以及原版 14.59 秒、缓存 15.43 秒。端到端耗时受运行顺序影响。下一步让输入准备直接复用加载时已验证的特征，消除保留的第二次编码。对照见 `reports/policy_training_comparison_cache/`。

### 对比输入复用读取时的特征

读入时保留已验证的对比特征，只为训练 seed 构建可复用张量。完整两轮的对比编码由原版的 18,292 次、上版缓存的 8,562 次降至 4,281 次。两个运行顺序的实测用时分别为 18.00 对 13.19 秒和 20.54 对 14.78 秒。两次皆核对全部权重、指标和元数据，另复核按发牌验证、价值训练及缓存退出路径。明细见 `reports/policy_training_comparison_read_cache/verification.json`。

### 监督输入复用读取时的紧凑张量

CPU 训练按条保存一个牌面张量和对应的候选动作张量，在计算损失时拼接。监督缓存的张量负载上限为 32 MiB。监督数据以发牌划分后，训练和验证各自使用所属样本的已验证目标。原有多获胜动作和进度损失继续使用相同输入。

在 4,865 条监督、4,281 条对比和多动作混合权重 0.5 的全量两轮对照中，监督编码由 14,595 次减至 4,865 次。两种执行顺序下，所有权重、指标和元数据逐项一致。补测的两对进程 CPU 时间为 12.19 对 11.00 秒和 11.81 对 11.95 秒。另核对了按发牌验证、价值训练和关闭监督缓存的路径。明细见 `reports/policy_training_supervision_read_cache/verification_cpu_timing.json`。

### 价值数据读入与聚合开销

在 57,698 条历史价值样本上执行一轮 CPU 训练，按发牌隔离后得到 2,902 个唯一训练状态和 818 个唯一验证状态。带采样总用时为 25.03 秒，价值读入与聚合累计 15.67 秒。价值特征函数执行 62,425 次，其中 57,698 次来自读入，其余来自损失和留出评估。

下一步让重复牌面复用已经完成的牌面特征校验，同时逐条校验动作、标签与种子。采样文件及复现脚本见 `reports/policy_value_feature_profile/`。

### 价值读入复用完全相同牌面的校验

聚合只对同发牌、同键且牌面字典相同的记录复用已完成的牌面校验。每条记录仍检查动作、价值范围和发牌 seed。相同显式键上出现不同牌面时，会为新牌面执行完整校验。测试覆盖了重复行中的无效动作及相同键上的无效牌面。

两次交换顺序的一轮 CPU 训练中，57,698 行价值数据的完整牌面编码均降为 3,720 次。读入 CPU 用时为 8.23 对 4.00 秒和 6.52 对 4.34 秒，全训练进程 CPU 用时为 14.53 对 8.78 秒和 12.30 对 9.77 秒。聚合分区摘要、元数据、训练指标和权重完全一致。下一步核对唯一价值样本的训练与验证输入复用。明细见 `reports/policy_value_validation_reuse/verification.json`。

### 聚合后价值输入复用已验证张量

CPU 使用价值损失时，每个聚合状态保留其代表记录已验证的一份输入，训练和留出评估都复用该输入。标签仍按发牌和牌面聚合，保留原抽样顺序。价值缓存的张量负载上限为 32 MiB，超过上限时由各批次构建输入。

57,698 行价值数据的两轮训练中，完整价值特征编码由 12,356 次减至 3,720 次。两次运行顺序的进程 CPU 时间分别为 12.70 对 11.66 秒和 12.30 对 12.39 秒。两次聚合数据、权重、指标及元数据逐项一致。明细见 `reports/policy_value_input_cache/verification.json`。

### 每组候选只编码一次共同牌面的原型

用三份 v4 模型在 4,865 条真实牌面上比较完整前向与共同牌面一次编码的原型。共比较 224,049 个动作分数，其中 154,672 个存在浮点差，最大绝对差约为 0.00000572。14,595 组候选的首选动作均一致，预先构建输入后的前向累计用时为 4.40 对 4.05 秒。

保持正式评分路径，下一步用固定实战 checkpoint 核对组合评分的完整路径、回退和终止信息。原型报告及脚本见 `reports/policy_shared_state_encoder_probe/`。

### 共同牌面一次编码的实战复核

固定六份模型、组合评分和 64 步回退，在发牌 seed 2501–2550 上对照原型与正式评分。300 对游玩的完整路径、终止状态和回退计数全部一致，两边各 25 条胜局通过回放。累计用时为正式评分 13.62 秒、原型 13.71 秒。本次实战未观察到前向测量中的速度收益，继续使用现行评分。逐局记录见 `reports/policy_shared_state_encoder_probe/path_comparison.json`。

### 当前游玩的阶段开销

固定相同六份模型抽取 24 局，逐局复现已知结束结果和回退数。带采样总用时为 1.38 秒，候选特征构建为 0.52 秒，模型前向为 0.20 秒。2,163 次牌面特征构建中，计算各列的可搬牌序列与低牌埋藏累计约 0.11 秒。下一步验证运行中已有的牌列键能否在一局内复用这些特征。采样明细见 `reports/policy_latest_rollout_profile/profile.json`。

### 用实际牌列键复用列结构特征

按局复用可搬序列与低牌埋藏特征，以及解码后的牌列。每个评分器最多缓存 2,048 个牌列。三份模型在 4,865 条牌面上的 224,049 个分数逐项一致。六份模型在 300 对实战中的路径、回退数和终止信息一致，25 条胜局再次通过回放。

同批实战的牌列结构编码从 380,872 次减至 21,231 次，带计数的本机 CPU 累计用时为 13.35 对 12.86 秒。下一步检查同一牌列内卡片的相对位置能否复用，同时按实际列号写入位置特征。明细见 `reports/policy_rollout_column_feature_cache/`。

### 复用列内相对位置并按实际列号编码

牌列键缓存增加卡片索引、相对深度和是否可访问。生成输入时使用当前列号，所以整列移动到空位后仍会得到新的实际坐标。4,865 条样本的训练特征、三份模型的 224,049 个候选分数，以及六份模型在 seed 2551–2600 的 300 对实战路径均逐项一致，23 条胜局通过回放。

带计数的实战中，完整卡片键读取由 3,010,124 次降为 710,122 次，累计用时为 17.96 对 17.40 秒。明细见 `reports/policy_rollout_column_location_cache/`。

### 失败窗口逐局导出

六份模型分别在发牌 seed 2601–2650 上运行旧版和逐局导出版。300 对结果中的 1 局胜局、299 局失败、2,924 条窗口样本及终止计数均一致，六组输出 JSONL 的 SHA-256 逐组相同。中途采集异常的测试覆盖了临时文件删除、保留已有输出以及重试成功。

在独立的 100 局模拟采集测试中，共写出 1,200 条同构样本，`tracemalloc` 测得 Python 分配峰值从 14,137,503 字节降至 304,729 字节。明细和复现脚本见 `reports/policy_failure_streamed_output_2601_2650/`。

### 循环对比逐行转换

合并同批 2,924 条真实窗口后，每个窗口最多生成 1 或 3 对的两档分别得到 475、524 对。两档的 JSONL 和摘要逐项一致。默认档的 Python 分配峰值从 56,765,664 字节降至 121,169 字节。测试覆盖了有部分有效输入时遇到格式错误的行号、保留已有输出，以及输入输出同路径的转换。明细见 `reports/policy_loop_comparison_streamed_2601_2650/`。

### 结构退化对比逐行转换

在同批 2,924 条真实窗口上，两档分别得到 600 对、1,800 对。生成顺序、JSONL 字节和按终止原因分组的计数均与旧版一致。默认档的 Python 分配峰值从 56,826,977 字节降至 123,197 字节。明细见 `reports/policy_degradation_comparison_streamed_2601_2650/`。

### 失败报告逐行抽取统计字段

报告从每个窗口保留计算平均值所需的标量，按原顺序计算全局和分组均值。2,924 条窗口的文本和 JSON 报告与原版逐字节一致，Python 分配峰值从 56,660,675 字节降至 1,043,804 字节。旧样本缺少分数或诊断字段时，沿用此前的平均值和默认值。明细见 `reports/policy_failure_report_streamed_2601_2650/`。

### 失败窗口运行清单

用随机种子 71 训练的原对比模型在 CPU 重新采集发牌 seed 2601–2650。两份结果均有 23 局循环终止与 27 局无合法动作，489 条窗口逐字节一致。清单中的 checkpoint 和窗口 SHA-256、路径、发牌顺序和实际设备均通过校验。复核脚本见 `reports/policy_failure_manifest/`。

`reproduce_failure_dataset.py` 从报告目录读取同一清单，重跑结果的 SHA-256 为 `2927136ca857985755b1a8c0b7c8e1de3904d8f22afc7fb3e5dfc35de1b61044`，采集计数一致。Windows 本地回归覆盖了模型摘要不符时在装载前停止，以及输出摘要或采集计数不符时保留已有目标文件。

循环对比在读入同一清单的 489 条窗口时校验原始字节，生成 83 对，与直接读入 JSONL 的对比摘要和文件均一致。测试确认源窗口多出一行有效空白时，校验会保留已有对比文件。

结构退化对比在同一清单上复用逐行校验，得到 116 对，其中 37 对来自循环终止窗口，79 对来自无合法动作窗口。两条输入路径的 JSONL SHA-256 均为 `7684ba76487c6bd9b2bc58ac83dcdda0a69b241336b191a97d2ffbf494e9e221`。

失败报告在同一批 489 条窗口上通过清单校验，文本和 JSON 的内容与直接读取逐字节一致。窗口摘要不匹配时没有部分报告写到标准输出。两种输入的实际报告保存在 `reports/policy_failure_manifest/`。

### 独立发牌上的配对胜局差

重跑训练随机种子 71 的原对比与循环对比，在 50 个独立发牌上比较选择性回退、固定 32 与固定 64。只有一方获胜的发牌数依次为 5、2、5，候选减基线的胜率差依次为 −2、0、−2 个百分点，双侧精确 McNemar p 值均为 1.0。原逐局路径和计数逐项一致。另从九份原报告重算统计，结果见 `reports/policy_paired_summary_2501_2550/summary.json`。 [McNemar 精确条件检验](https://link.springer.com/article/10.1186/1471-2288-13-91)

### 多组 checkpoint 按发牌汇总

使用同一批 50 个发牌 seed 2501–2550 的三套模型，每档有 150 次配对观测。选择性回退中，循环组在 3 个发牌上获胜次数更多，原对比在 3 个发牌上更多，另外 44 个发牌的获胜次数相同。有 3 个发牌在不同训练随机种子下都出现过两种独赢方向。固定 32 的方向是 2 比 2，固定 64 是 3 比 4。逐发牌的净胜次数与原汇总逐项核对，见 `reports/policy_paired_summary_2501_2550/grouped_by_deal.json`。

### 按发牌复核归堆阶段对照

对 seed 2551–2600 的 9 份配对报告及三组原始记录进行对齐。每档每组有 50 个不同发牌和 150 次配对观测。选择性回退中，随机替换相对完整原对比是 8 个发牌赢得更多、2 个较少，匹配归堆相对完整原对比是 5 对 3，随机替换相对匹配归堆是 7 对 4。

固定 32 步时三项比较的发牌数依次是 7 对 0、4 对 0、5 对 3。固定 64 步时依次是 8 对 3、4 对 4、7 对 3。保留原训练设置，在固定 checkpoint 上用新发牌检验这些方向。九组逐发牌明细和原始数据对齐脚本见 `reports/policy_phase_matched_by_deal_2551_2600/`。

### 新发牌的选择性回退复核

先锁定训练随机种子 71、211、509 的九份 checkpoint，确认 seed 2651–2700 与训练、验证及辅助数据的发牌均无交集。使用 CPU、组合评分、实际牌面坐标、最多 500 步与选择性回退 32→64 步，延长门槛为归堆 8 张。

三组各游玩 150 次。完整原对比胜 9 局，随机替换胜 9 局，匹配归堆胜 13 局。按发牌看，随机替换相对完整原对比在 4 局胜数更多、4 局较少，匹配归堆相对完整原对比为 9 对 5，匹配归堆相对随机替换为 8 对 4。40 份保存轨迹通过回放，其中 9 份是两个配对实验各自记录的共同原对比胜局。清单、运行脚本和逐局结果见 `reports/policy_phase_recheck_2651_2700/`。

### 新发牌的固定回退复核

同一批九份 checkpoint 在发牌 seed 2651–2700 上用固定 32 和 64 步回退。完整原对比、随机替换、匹配归堆依次在 32 步档胜 7、8、10 次，在 64 步档胜 9、11、13 次，每组每档 150 次游玩。匹配归堆相对随机替换按发牌的优劣方向分别是 6 对 4 和 8 对 6。

固定 32 步的每一条胜局在 64 步档具有同样的路径与计数。两档共保存并重新回放 74 份文件。计数中包括两组配对各自保存的原对比轨迹。明细见 `reports/policy_phase_recheck_2651_2700/fixed_summary.json`。

### 两批独立发牌合并复核

将 seed 2551–2600 和 2651–2700 对齐。各档固定使用三组 checkpoint 对，覆盖 100 个独立发牌，每组 300 次游玩。逐发牌的结果和分别汇总后直接合并的结果完全一致。

| 回退设置 | 完整原对比 | 随机替换 | 匹配归堆 |
| --- | ---: | ---: | ---: |
| 选择性 32→64 | 16 | 22 | 22 |
| 固定 32 | 10 | 19 | 18 |
| 固定 64 | 18 | 25 | 22 |

选择性回退下，随机替换相对完整原对比在 12 个发牌上赢得更多、6 个较少，匹配归堆为 14 对 8。两个替换组互比，匹配归堆在 12 个发牌上赢得更多、在 11 个较少。两个替换组的顺序随发牌区间变化，保留现行训练默认。复核见 `reports/policy_phase_whole_holdout/`。

### 当前训练数据的发牌与阶段覆盖

按训练记录和输入 SHA-256 读取九份 checkpoint 使用的数据。监督的 4,865 条记录对应 4,865 个不同牌面，覆盖 47 个训练发牌，缺少 seed 9、14、27。归堆 0–7、8–19、20–39、40–52 张的监督牌面数分别为 1,298、1,705、1,313、549。另有 124 个监督牌面具备两个或更多已验证获胜动作。

各对比数据均有 4,281 行，原对比的牌面都出现在监督数据中，两个替换组各覆盖额外 213 个牌面，归堆均少于 20 张。与已验证获胜动作全集相交检查，三个对比数据均无拒绝已知获胜动作的记录。下一步补齐训练区间缺少的发牌；逐 seed 计数和审计脚本见 `reports/policy_current_coverage/`。

### 补采缺失训练发牌的胜局

对 seed 9、14、27 使用对称搜索和 200 步深度上限，分别运行默认与低牌压埋优先排序。节点预算按 10,000、25,000、50,000、75,000 续搜。默认排序在 25,000 节点档解出 seed 9 和 14，路径长 163、121 步。seed 14 的低牌压埋优先在 75,000 节点档还得到一条 148 步解法。两种排序在 seed 27 均到达最后一档的节点上限。

三条胜局已逐步回放，并从所记录的预算和排序重跑得到相同动作与计数。两条默认排序轨迹共导出 284 条监督记录，全部通过来源审计。预算明细、trace 和数据见 `reports/policy_training_missing_deals_search/`。

### 按归堆进度与动作类型配平的覆盖对照

两组都保留原 4,865 条监督记录。新增组追加 seed 9 的 161 条、seed 14 的 120 条新牌面，对照组追加 281 条既有记录。同一追加位置保持归堆张数、动作类型和搬牌张数相同，既有记录无放回抽取。三条找不到同类原样本的后期搬牌排除在本轮。两份训练输入各 5,146 行，发牌覆盖分别为 47 与 49，均经训练加载器完整校验。

两组共用原 4,281 条对比。清单锁定训练随机种子 71、211、509，以及留出发牌 seed 2701–2750、选择性回退主配置和固定 32、64 步复核。记录、生成脚本和匹配表见 `reports/policy_coverage_expansion_9_14/`。

### 覆盖扩充对照训练

三个训练随机种子各训练一对 v4 模型，采用 CPU、隐藏层 128、batch 4、五轮训练及 0.1 的 progress 和 comparison 损失权重。六份 checkpoint 的训练发牌、空验证集、比较样本数及输入 SHA-256 与清单一致。

在新增的 281 个牌面上，用纯模型评分对照三组各 843 次首选动作。匹配对照命中 444 次，新增覆盖组命中 451 次。在 281 条已存在的匹配样本上，分别命中 518、516 次。该对照用于观察训练输入，独立发牌的实战另按已锁定的 seed 2701–2750 计。明细见 `reports/policy_coverage_expansion_9_14/training_input_accuracy.json`。

### 覆盖扩充首批独立发牌

三个训练随机种子使用相同的 50 个独立发牌 seed 2701–2750。组合评分与选择性回退下，等量重复对照胜 14 局，新增覆盖组胜 11 局，各 150 次游玩。按发牌计，新增组在 4 个发牌上赢得更多、在 6 个较少、40 个相同。新增减对照在训练随机种子 71、211、509 上的胜局差分别是 0、−4、+1。25 份胜局均通过回放，见 `reports/policy_coverage_expansion_9_14/holdout_2701_2750/primary_summary.json`。

### 覆盖扩充的固定回退复核

同一批 50 个发牌在固定 32 步下，等量重复对照胜 12/150 局，新增覆盖组胜 6/150 局。固定 64 步为 20/150 对 13/150。按发牌计，两个预算下新增组分别在 3、2 个发牌上比对照赢得更多，对照均在 9 个发牌上赢得更多。两档 51 份胜局轨迹与主配置的 25 份轨迹均通过回放。保留现行训练默认，后续先查明实际游玩中的差异。明细见 `reports/policy_coverage_expansion_9_14/holdout_2701_2750/fixed_summary.json`。

### 覆盖扩充对照的失败原因

在固定 64 步下，19 次单方获胜覆盖 15 个发牌。新增组在 13 次独有失败中有 9 次循环终止、3 次达到落子上限、1 次无合法动作，10 次用了满 64 步回退。等量重复对照的 6 次独有失败中有 5 次循环终止、1 次达到落子上限，5 次用了满 64 步回退。两组独有失败的平均归堆分别为 8.85 与 8.33 张。明细见 `reports/policy_coverage_expansion_9_14/diagnostics/terminal_diagnostics.json`。

### 保留路径的分岔位置

固定 64 步重跑全部 19 个单方获胜配对。38 次游玩的终止状态、落子数、回退数和已保存胜局均与原报告一致。最终保留路径的共同前缀中位数为 5 步，分岔牌面的归堆中位数为 2 张。按同一分岔牌面重新评分，获胜路径下一步在胜方的组合评分中的名次中位数为 1，败方为 2。该分析使用最终保留路径。逐次结果见 `reports/policy_coverage_expansion_9_14/diagnostics/path_divergence.json`。

### 分岔后继的等预算续搜

19 对分岔动作都保持相同归堆张数。对每个后继执行默认排序的对称续搜，预算为 500、2,000、5,000 节点。500 节点档没有发现解法。后两档的结果相同，11 对两侧都找到解法，2 对只有实战胜方的后继找到解法，1 对只有实战败方找到，另有 5 对在该预算内两侧均未找到。

25 条续搜轨迹均从原发牌回放，并按记录的搜索起点、排序和预算重跑到相同动作及节点数。诊断留出发牌中的结果用于解释实战差异，训练输入继续使用已锁定的训练区间。明细见 `reports/policy_coverage_expansion_9_14/diagnostics/successor_probe.json`。

### seed 27 的不同首步续搜

从 36 个合法首步得到 12 个对称去重后的不同后继。各后继以默认排序在 5,000 节点档搜索。第 1 列末牌移到空当 F0 的后继在展开 397 节点、生成 1,135 个后继时找到解法，其他 11 个后继达到预算上限。原发牌的 108 步完整轨迹通过回放和相同设置的重跑，108 条监督记录均通过来源审计。数据见 `reports/policy_seed_27_first_move_search/`。

### 多首步重试的首批同预算对照

首轮对称搜索的节点上限为 5,000。到达上限后按合法动作顺序选最多四个对称去重后的后继，均分剩余的 5,000 节点。计费包含每次搜索的起点。诊断局 seed 27 在总计 6,136 节点找到 108 步解法，同总上限的原顺序续搜和低牌压埋优先重试均到达节点上限。

独立发牌 seed 2751–2800 的首轮解出 35 局，共同总上限 10,000 时，原顺序续搜解出 42 局，换排序重试 40 局，多首步重试 35 局。47 份胜局轨迹均已回放。保持配置继续核对后一批发牌。见 `reports/policy_first_move_retry/holdout_2751_2800/`。

### 多首步重试的第二批复核

保持原型设置，在 seed 2801–2850 的 50 局中，原顺序续搜解出 47 局，换排序重试解出 44 局，多首步重试解出 45 局。两批合计依次为 89、84、80 局，所有原型胜局均包含在两种现有重试的并集中。103 份胜局文件通过回放，其中原型单独续搜得到的 5 条已重跑至相同动作和节点数。保留当前搜索入口。明细见 `reports/policy_first_move_retry/combined.json`。

### 通过命令复现覆盖配平

使用 `match_trace_datasets.py --match-progress-actions --selection-seed 91427` 重建 seed 9、14 的覆盖对照。281 个匹配位置和三条未配平记录均复现，两份各 5,146 行的监督输出 SHA-256 与原实验一致。此命令从当前基础轨迹重新生成 4,697 条公共比较，原实验使用的 4,281 条公共比较另行保存。重建明细见 `reports/policy_coverage_expansion_9_14/reproduced_match/`。

加 `--common-comparison-input` 选取原实验已锁定的 4,281 条公共比较后，三个输入文件全部逐字节复现。回归测试覆盖了原文件空白与行尾的保留、候选独有发牌进入共同输入、以及已知获胜动作被拒绝的情况。完整复现目录是 `reports/policy_coverage_expansion_9_14/reproduced_full_match/`。

### 覆盖 50 个训练发牌的输入归档

从已验证的 seed 9、14、27 轨迹重建 392 条记录，全部通过来源审计。按归堆张数、动作类型和搬牌张数配平后，加入 387 条新牌面，其中 seed 9、14、27 分别贡献 161、120、106 条，剩余五条没有配对。两组各 5,252 行，原 4,865 行完全相同，新组覆盖全部 50 个训练发牌。两份监督输入经训练加载器验证，两组共用原 4,281 条比较。清单与核验结果见 `reports/policy_training_coverage_50/`。

### 单独对照 seed 27 的新增覆盖

以此前已覆盖 49 个发牌的 5,146 行训练输入为共同起点。用 `--selection-seed 914270` 按归堆张数、动作类型和搬牌张数配对，保留 seed 27 的 106 个新牌面，并在对照组重复 106 条原记录。两组各 5,252 行，共同前缀与原输入逐字节相同。共同使用原 4,281 条比较，训练随机种子为 71、211、509，独立发牌 seed 2851–2900 已固定。清单见 `reports/policy_seed_27_incremental/manifest.json`。

三对模型完成五轮 CPU 训练。每份 checkpoint 的样本数、训练和辅助数据发牌、模型摘要与对应清单一致。纯模型首选动作在 106 个新增状态的三组观测中由 178/318 命中提高到 189/318，在 106 条已有匹配记录上由 217/318 降到 204/318。两项均为训练诊断，留出实战单独记录。明细见 `reports/policy_seed_27_incremental/training_input_accuracy.json`。

### seed 27 增量的独立实战

在 seed 2851–2900 上，每档各有 50 个独立发牌和每组 150 次游玩。等量重复对照与新增 seed 27 的结果在选择性回退下为 19 对 17 胜，固定 32 步各 13 胜，固定 64 步各 19 胜。选择性回退按发牌是新增组 7 个发牌赢得更多、对照 9 个、34 个相同。三档的 100 份胜局文件均通过回放。保留现行训练默认。见 `reports/policy_seed_27_incremental/holdout_2851_2900/`。

### 配平清单训练的真实对照

在 seed 27 增量实验的两份各 5,252 行监督与共用的 4,281 行比较上，分别用直接文件路径和配平清单跑一轮 CPU 训练。每组的模型参数、训练指标和已有 checkpoint 元数据逐项一致，清单入口另记录所选组和输入 SHA-256。

四次训练使用相同的随机种子与 20% 验证比例。两组的验证监督行分别为 1,047 与 1,079，排除的公共比较分别为 793 与 910。比例划分会随可用发牌集合变化，下一步为配对实验提供同一份显式验证发牌列表。逐组记录见 `reports/policy_matched_training_verification/summary.json`。

### 固定发牌验证集的真实对照

从 seed 27 增量实验的配平表中选出 8 个未被追加重复的共同发牌，写入同一验证文件。各组完成一轮 CPU 训练，均留出 713 条逐行一致的监督记录，排除 650 条公共比较。验证发牌均与模型的监督和比较训练发牌无交集，列表和选取文件进入 checkpoint 记录。运行脚本和摘要见 `reports/policy_fixed_validation/`。

`experiment.py` 也使用同一参数。实际从 seed 1–3 的两条胜局生成 181 条监督，显式留出 seed 3 的 92 条记录并排除该发牌的 87 条比较。两条轨迹通过回放，实验清单和模型都记录了验证来源。预算内未求出可用轨迹的验证发牌会在训练前报错。端到端输出见 `reports/policy_fixed_validation/orchestrated/`。

### 实验输出和输入文件的内容摘要

用同一个固定验证发牌的端到端实验复核新清单。监督、公共比较、验证列表与 checkpoint 各一个文件，另有两份报告和两条轨迹，共八个文件的字节数和 SHA-256 逐项匹配。验证列表可按相对清单目录的路径找到。清单见 `reports/policy_fixed_validation/orchestrated_with_hashes/manifest.json`。

将真实实验复制到新的目录和名称，在另一工作目录用 `experiment_manifest.py` 核验，八个文件全部通过，并重跑两条求解轨迹到相同行动。改写副本内同等大小的报告并移除副本中的比较输入后，命令分别给出内容不一致和缺失两项，原实验的所有摘要保持一致。明细见 `reports/policy_fixed_validation/orchestrated_portability.json`。

### 监督样本逐局导出

对同一批 37 条历史胜局，修改前后均导出 3,720 行，输出 SHA-256 和计数完全一致。Python 分配峰值从 58,040,725 字节降至 3,924,394 字节，带分配跟踪的 CPU 用时为 6.64 对 7.19 秒。输出会在整批结束后替换目标文件。遇到晚到的坏轨迹时保留已有输出，选择 `--skip-invalid` 时也不会写入该轨迹的任何行。测量见 `reports/supervision_streaming/verification.json`。

### 负采样对比逐行导出

固定 5,252 行监督、随机 seed 123 和每样本最多两个负例。随机采样及带已知获胜过滤的启发式采样均产出 9,589 条，两个模式各自与原实现逐字节一致。Python 分配峰值依次从 115,760,445 降到 139,402 字节，以及从 126,453,325 降到 10,746,161 字节。过滤模式的输入检查与获胜动作索引都已计入测量。

用历史多轨迹组的 7,803 行重跑过滤，排除 4 次候选，重建的 7,510 条比较与旧文件逐字节一致。构建索引和输出比较使用相同 SHA-256 的输入，末行损坏或两遍读取之间发生改写时，已有输出保留。测量见 `reports/comparison_streaming/verification.json`。

### 离线基线逐行评估与全流程复测

固定 5,252 条监督，`first_legal` 与 `heuristic` 命中分别仍为 1,037 和 2,749。两种策略的 Python 分配峰值均从约 108.4 MB 降到 0.12 MB，明细见 `reports/baseline_streaming/verification.json`。

复跑 seed 1–3 的固定验证实验，两条胜局轨迹、181 条监督和 176 条比较逐字节一致，checkpoint 权重逐项相同。模型元数据仅输出路径不同，报告仅模型路径和求解用时不同。清单中的八个文件全部通过核验。明细见 `reports/streamed_pipeline_smoke/verification.json`。

### 按胜局动作前缀核对样本牌面

`audit_dataset.py --verify-state` 从发牌走到每条记录的步号，核对动作前的牌列、空当与归堆。37 条胜局派生的 3,720 条监督和 3,578 条比较全部通过。在两个副本中把第一条记录的牌面换成下一步牌面，保留原摘要、步号与动作，均被报告为 `state_mismatch`。检查用时约 0.94 和 1.14 秒，明细见 `reports/audit_sample_positions/verification.json`。

### 模型离线评估逐行读入

固定 seed 71 的覆盖扩充模型和 5,252 条监督，原版与逐行版都命中 3,270 条。模型预先加载，评估的 Python 分配峰值从 108,523,040 降到 230,625 字节。关闭分配跟踪并固定 PyTorch 单线程后，两次交换顺序的本机用时为原版 1.45、1.61 秒和逐行版 1.24、1.50 秒。见 `reports/model_eval_streaming/verification.json`。

### 按轨迹复用已重放的牌面

严格审计为每条轨迹保留最后核验步号和对应牌面。后续步号较小时从原发牌重放。按原顺序核验 37 条轨迹的 3,720 行时，包含初始轨迹验证在内的 `apply_move()` 调用从 192,482 次降到 7,403 次，两轮 CPU 用时均从约 1 秒降到约 0.47 秒。固定打乱顺序后需要 131,757 次调用。原顺序、打乱顺序和故意换牌面的样本均与旧审计结果一致。详见 `reports/audit_position_cache/verification.json`。

### 从实验清单批量重跑求解

`experiment_manifest.py --reproduce-search` 在摘要核验后按每条轨迹记录的设置继续求解。固定验证实验的八个文件通过，两条路径均精确重现。在一个副本中将其中一条的节点预算改为 1，并同步更新字节数和摘要。原胜局仍能回放，重跑报告 `search_not_solved`，另一条路径照常重现。明细见 `reports/experiment_search_reproduction/verification.json`。

### 从清单恢复整轮实验参数

`experiment_manifest.py --arguments-for` 在核验后导出可直接交给 `experiment.py` 的参数数组。实际从另一工作目录恢复固定验证实验，验证列表仍选中 seed 3，监督、比较和两条轨迹逐字节相同，checkpoint 权重逐项相同。测试另覆盖附加比较、价值输入及回退扩展。明细见 `reports/experiment_parameter_rebuild/verification.json`。

### 一次命令完成整轮实验复现与比对

`reproduce_experiment.py` 核验原清单，在新目录重跑并核验输出。固定验证实验的两份数据、两条轨迹、模型权重和报告均匹配。报告比对忽略模型路径与求解用时。将参考报告副本的一项命中计数改动并更新摘要后，只有报告检查失败。用原实验路径作为输出时，命令返回失败且原清单保持相同摘要。详见 `reports/full_experiment_reproduction/verification.json`。

### 训练完成后替换 checkpoint

固定验证训练的目标 checkpoint 在 Windows 上被占用时，实测命令返回失败，旧文件仍逐字节完整。解除占用后重试，元数据和每个权重张量均与基准一致，无临时文件残留。原文件名参与 PyTorch 归档的方式随序列化入口不同，归档字节摘要因此不同；整轮复现比较的是权重张量。明细见 `reports/atomic_checkpoint_save/verification.json`。

### 实验报告替换与输入检查

真实 Windows 文件占用时，已有 JSON 报告保持原字节。解除占用后生成的文本和 JSON 报告与旧序列化结果逐字节一致。缺少附加比较，或将同一比较文件同时设为输入及生成目标，都会在求解前报错。取消生成比较后，同目录中的原文件可以正常用于训练，实测新清单八个文件全部通过核验。见 `reports/atomic_experiment_reports/verification.json` 和 `reports/experiment_input_preflight/verification.json`。

### 记录实际实验运行环境

从旧清单重跑固定验证实验，数据、轨迹、权重与报告全部匹配。新清单记录 CPython 3.13.14、Windows AMD64、PyTorch 2.12.1+cpu、16 个算子线程和实际设备 CPU，CUDA 构建字段为空。八个文件也通过清单核验。见 `reports/experiment_runtime/verification.json`。

固定同一输入，在默认 16 个算子线程上再跑时全部匹配。切换为 1 个线程后，数据、轨迹、报告及文件核验仍一致，权重张量未精确匹配。复现报告列出唯一的环境差异 16 对 1。详见 `reports/experiment_runtime/environment_difference_verification.json`。

### 按清单恢复 PyTorch 线程数

从 1 个线程的进程启用 `--match-torch-threads`，按原清单的 16 个线程重训。所有数据、轨迹、报告和权重再次精确匹配，复现结束后调用进程回到 1 个线程。旧清单缺少该字段时，显式启用会在生成输出前报错。见 `reports/experiment_runtime/thread_matching_verification.json`。

### 独立发牌上的桌面重试预算复核

固定 seed 2901–2925、深度 200、对称搜索。首轮 5,000 节点解出 21 局，4 局均因节点上限触发重试。原排序累计续搜至 10,000 节点仍为 21 胜，低牌压埋顺序额外搜 5,000 或 10,000 节点均为 22 胜，新增同一个 seed 2912。三种重试策略的累计报告节点分别为 45,376、41,509、55,956。报告计数在预算触发后还包含出队但未展开的牌面。23 份胜局轨迹通过回放并精确重跑。见 `reports/solver_retry_holdout_2901_2925/comparison.json` 与同目录 `run.py`。

### 第二批独立发牌的重试预算复核

按同样设置运行 seed 2926–2950。首轮仍为 21/25，四局触发重试。原排序续搜新增 0 局，换排序额外搜 5,000 节点新增 seed 2938、2946，10,000 节点再新增 seed 2940。26 份轨迹均精确重跑。

合并两组 50 局后，首轮、原排序续搜、换排序 5,000、换排序 10,000 依次解出 42、42、45、46 局。三种重试策略累计报告节点为 95,152、85,205、102,705。保留现有桌面重试设置。明细见 `reports/solver_retry_holdout_2926_2950/comparison.json`。

### 核对 seed 2940 的重试与实际展开

低牌压埋顺序在 5,000 节点档生成 4,999 个后继，实际开始展开 3,205 次，报告 `explored_nodes` 为 4,497。10,000 档生成 5,229 个后继，在 3,232 次展开后获得 141 步解法。初始状态占一个存储条目，5,000 档还有已出队、未展开的牌面。真实 Tk 窗口触发「换排序重试」，保存并精确重跑了相同的 141 步，最终显示 52/52。见 `reports/solver_retry_budget_2940/verification.json`。

### 用内置展开计数复测两批发牌

相同的 50 个发牌上逐局重跑后，49 份胜局轨迹逐字节一致。首轮、原排序续搜、换排序 5,000、换排序 10,000 的实际展开分别为 51,629、87,070、75,491、92,519 次，对应生成 96,466、136,466、131,383、151,613 个后继。胜局数保持 42、42、45、46。明细见 `reports/solver_retry_native_expansion_2901_2950/verification.json`。

### 实验展开统计与旧清单复现

固定验证的端到端实验启用 `--include-expanded-nodes`，三局平均展开 2,465.67 次。整轮复现自动恢复该选项，文本和 JSON 报告、数据、轨迹与权重全部匹配。同次复核也成功复现缺少该选项的旧清单。见 `reports/experiment_expanded_nodes/verification.json`。

### seed 27 增量的第二批独立实战

保持训练 seed 71、211、509 的原三对 checkpoint，使用新发牌 seed 2951–3000，沿用组合评分、实际坐标、500 步上限和归堆至少 8 张时从 32 步延长至 64 步的选择性回退。每份 checkpoint 均通过完整的留出划分检查。等量重复对照和新增覆盖分别为 17/150、15/150 胜。按发牌，新组获胜次数更多、对照更多和两方相同的局数分别为 5、6、39。32 份胜局回放通过，每个 checkpoint 抽一份，共六份精确重跑。详见 `reports/policy_seed_27_incremental/holdout_2951_3000/primary_verification.json`。

同批发牌的固定 32 步为 14 对 12 胜，固定 64 步为 18 对 15 胜。六份 checkpoint 各自在 32 步获得的胜局都保留在 64 步档。两档共 59 份轨迹通过回放，按 checkpoint 和档位各抽一份，共 12 份精确复现动作和回退数。明细见 `reports/policy_seed_27_incremental/holdout_2951_3000/fixed_verification.json`。

### 合并两个独立留出区间

合并 seed 2851–2900 与 2951–3000 的 18 份配对报告。每档共有 100 个不同发牌，每个发牌三个 checkpoint 对，两组各 300 次游玩。

| 回退方式 | 等量重复组 | 新增 seed 27 组 | 新组更多的发牌 | 对照更多的发牌 | 相同 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 选择性 32 至 64 | 36 | 32 | 12 | 15 | 73 |
| 固定 32 | 27 | 25 | 12 | 13 | 75 |
| 固定 64 | 37 | 34 | 13 | 15 | 72 |

两批的 191 份胜局已回放，保留现行训练默认。汇总见 `reports/policy_seed_27_incremental/holdout_100_deal_comparison.json`。

### 搬移后核验配对报告与胜局

把两档真实配对及其两份 checkpoint 整体复制到新目录，再从另一工作目录核验。报告分别通过 3 个和 4 个文件条目，三份胜局的牌面与配置均一致。副本中改写一份同等大小的 checkpoint 并移除一份胜局后，分别报告摘要差异和文件缺失。禁用 Python 第三方包时仍可核验。详见 `reports/policy_archive_verification/portable_archive_verification.json`。

对搬移后的两档加 `--reproduce-wins`，三份胜局全部以归档中的 checkpoint 重现相同动作、步数和回退数。改坏的副本在文件核验阶段报告错误。详见 `reports/policy_archive_verification/reproduction_verification.json`。

直接从 `sweep.json` 核验两档也通过，改写副本中一档的胜局摘要后，仅该档报告差异。对两档使用 `--verify-archives` 汇总时，两个来源各记录通过的文件数；传入已改坏的档案则保留已有汇总。详见 `reports/policy_archive_verification/`。

### 终端提示重试与桌面轨迹核对

终端 `h` 使用默认顺序与 5,000 节点。seed 2007 首轮用完预算后，`h+` 保留默认顺序并将累计预算增加到 10,000，终端提示第 30 个动作。续搜得到的 103 步与 `reports/gui_search_continuation_smoke/seed_002007.json` 一致。seed 2940 的 `h2` 另起低牌压埋优先搜索，建议动作 14，与 `reports/solver_retry_budget_2940/gui_alternate_solution.json` 的第一步一致。两次实测按提示落子后，保存并恢复的记录都只有所选一步。

对两个 seed 分别把 `h`、`h2`、`h+` 各请求两次。每局只执行三次搜索，成对请求给出的建议或预算内未找到信息完全一致。

### 换排序重试的中间预算

使用独立发牌 seed 3001–3025，首轮默认排序、对称搜索、深度 200、预算 5,000。首轮解出 16 局，其余 9 局全部到达节点上限。原排序继续到累计 10,000 仍为 16 胜。对这 9 局分别从同一牌面使用低牌压埋优先重搜。

| 重试预算 | 胜局数（25 局） | 相对上一档新增发牌 | 两阶段合计实际展开 |
| ---: | ---: | --- | ---: |
| 5,000 | 18 | 3019、3024 | 71,006 |
| 6,000 | 19 | 3012 | 75,577 |
| 7,500 | 20 | 3008 | 81,749 |
| 10,000 | 21 | 3005 | 91,819 |

30 份胜局轨迹均通过回放，重跑得到相同动作、节点计数与结束状态。报告累计展开包含首轮，复现校验产生的开销单独排除。详见 `reports/solver_alternate_mid_budget_3001_3025/results/comparison.json`，同目录的上级 `run.py` 可重跑给定范围。

保持配置复核独立的 seed 3026–3050。首轮 18 胜，原排序续搜新增 seed 3041。换排序 5,000、6,000、7,500、10,000 依次得到 21、21、22、22 胜，由 6,000 提至 7,500 时新增 seed 3041。四档分别实际展开 56,945、59,420、62,543、68,108 次。33 份胜局轨迹全部回放并精确重跑。详见 `reports/solver_alternate_mid_budget_3026_3050/comparison.json`。

两批共 50 个不同发牌，首轮 34 胜，原排序续搜 35 胜。累计展开分别为 80,672 和 145,896 次。两个报告共 63 份胜局经 `merge.py` 验证摘要、回放并从头精确重跑。同一发牌在多个换排序预算档获胜时，19 份更高预算的轨迹与其最低胜局档动作一致。

| 换排序预算 | 胜局数（50 局） | 两阶段合计实际展开 | 相对 10,000 少展开 | 未保留的胜局 seed |
| ---: | ---: | ---: | ---: | --- |
| 5,000 | 39 | 127,951 | 31,976 | 3005、3008、3012、3041 |
| 6,000 | 40 | 134,997 | 24,930 | 3005、3008、3041 |
| 7,500 | 42 | 144,292 | 15,635 | 3005 |
| 10,000 | 43 | 159,927 | 0 | 无 |

7,500 档少展开约 9.8%，10,000 档多解出 seed 3005。保留交互入口的 10,000 节点。合并结论、来源报告摘要和逐档差异见 `reports/solver_alternate_mid_budget_3001_3025/combined.json`，同目录 `merge.py` 可重建。

### 用批量入口复现并归档

用 `compare_solver_retries.py --priority-retry-budgets 6000 7500 10000` 复算同 50 局。164 个阶段的动作、结束原因和四项节点或队列计数与两份原始报告一致，包含 97 次阶段胜局。额外加 `--save-traces` 后，97 份胜局均可独立核验。模型对照另在 seed 905 归档带 22 步前缀的回退胜局，重跑的动作和节点与报告一致。

把 50 局归档搬移到另外的目录，由第三方包禁用的进程核验，97 份文件全部通过。改写一份轨迹但保持大小、移除另一份并改动汇总后，核验分别报告三处问题，另外 95 份轨迹仍通过。详见 `reports/solver_alternate_mid_budget_cli_traces_3001_3050/archive_verification.json` 和 `reports/solver_retry_trace_model_905/verification.json`。

### 已观察胜局的存储节点边界

从原 50 局挑出 5,000 档未解出且 10,000 档解出的四局，按固定清单重跑。结合实际生成数与初始牌面的一个存储条目，在边界上下各重跑一次。seed 3012、3008、3041、3005 的胜局上限分别为 5,147、6,206、6,384、9,712。四局在少一个节点时均达到上限，边界处的胜局动作、生成、展开、报告出队和最大队列计数均精确复现。由于四局按原报告的结果挑选，这组数据用于核对求解计数与预算关系。详见 `reports/solver_retry_shortlist/boundaries/boundaries.json`。

### 独立复核 7,500 至 10,000 档

对 seed 3051–3075 运行同样的首轮，解出 20 局，单次默认排序 10,000 解出 21 局。换排序 5,000、7,500、9,000、10,000 四档分别得到 22、23、23、23 胜。后三档保留完全相同的胜局，实际展开分别为 54,533、57,156、58,883 次。52 份阶段胜局按摘要核验、回放并精确重跑。

三批共 75 局，换排序 5,000、7,500、10,000 依次解出 61、65、66 局，实际展开分别为 178,149、198,825、218,810 次。7,500 档比 10,000 少展开 19,985 次（9.1%），两档差异为 seed 3005 一局。详见 `reports/solver_retry_holdout_3051_3075/combined_3001_3075.json`。

### 多预算对照复用搜索队列

取 75 局中触发换排序的 21 局，在每局原有的四个预算上依次继续同一个搜索。84 个阶段的路径、结束原因、展开、生成、报告出队和最大队列数与独立运行的归档完全一致。四档分开搜索共展开 320,929 次，复用队列共展开 102,058 次，减少 68.2%。累计生成从 449,706 降至 140,373。计数仅含换排序阶段。原报告摘要与逐阶段记录见 `reports/solver_retry_shared_queue/verification.json`。

用正式入口的 `--reuse-priority-search` 重跑 seed 3001–3050，97 份胜局文件逐字节一致，换排序阶段的展开量从 244,479 降到 79,255。新批次 seed 3076–3100 同时运行独立搜索与复用队列，8 局触发换排序，五档共 40 个阶段完全匹配。实际展开由 197,679 降到 50,436（74.5%），45 份同字节胜局全部通过回放和精确重跑。该批分开运行一次的整批用时为 34.0 秒和 19.5 秒，均含文件输出。详见 `reports/solver_retry_shared_queue/holdout_3076_3100/verification.json`。

### 整份批量报告重跑

`verify_solver_retries.py --reproduce-all-searches` 重跑了复用队列报告的 90 个阶段，其中失败阶段占 45 个。seed 3001–3050 未导出轨迹的报告重现 164 个阶段。历史 seed 901–950 带模型报告重现 132 个求解阶段，按已保存的动作和计数核对。回退阶段使用原报告中的落子前缀。用 `--output` 生成的两份成功记录均核对来源大小和摘要。单独改写 seed 905 副本的首轮失败原因后，核验退出码为 1，保存的结果列明首轮差异和通过的其余三个阶段。见 `reports/solver_retry_verification_receipts/`。

### 安全归堆的实际牌面与存档验证

从 25 份已验证解法均匀取步并包括各自终点，共 358 个牌面。逐条检查 522 个安全归堆动作的合法性和条件，108 个牌面比普通批量归堆保留更多牌。seed 3001 第 40 步归堆 12 张，安全归堆移动 1 张，普通批量移动 2 张。终端和实际桌面窗口分别执行安全归堆并撤销、重做，最终存档逐字节一致，可跨界面恢复。相关测试存档与结果见 `reports/safe_home/`。

### 安全归堆作为一次性搜索前缀

在独立发牌 seed 3101–3125，对照从原牌面直接搜与先执行安全归堆再搜。两方均使用对称搜索、5,000 节点和深度 200。13 局有实际前缀，共 17 步。两方解出同样的 18 局，累计展开 38,241 和 38,248 次，在有前缀的牌局上为 13,612 和 13,619 次。一局的完整动作路径改变。36 份胜局按记录的起点回放与精确重跑。详见 `reports/solver_safe_home_prefix/holdout_3101_3125/comparison.json`。

沿这批的 18 条基线胜局，在第 32–70 步各取首个可一次安全归堆至少两张的牌面，15 条满足条件。原牌面与安全归堆后均解出 15 局，后者共提前归堆 50 张，实际展开由 1,127 降为 1,077。30 份完整路径均使用各自的续搜起点精确重跑。样本来自已获胜路径中归堆动作集中的牌面。详见 `reports/solver_safe_home_prefix/midgame_3101_3125/comparison.json`。

对独立发牌 seed 3126–3150 使用相同开局配置。13 局有实际前缀，累计 17 个动作，双方在同样的 21 局获胜，实际展开 24,057 和 24,040 次。42 份轨迹全部精确重跑。两批开局共 50 局，双方获胜发牌均为 39 个，累计展开 62,298 和 62,288 次，39 对胜局中有一对的动作序列不同。合并时核对 78 份轨迹的大小、SHA-256 和完整回放。详见 `reports/solver_safe_home_prefix/combined_3101_3150.json`。

### 整轮实验进度与产物复现

使用 seed 56、CPU 和 `--validation-split 0` 核对单局实验流程。运行 `experiment.py --progress` 后，标准错误流的八条事件按序到达，首条在进程退出前可读。根据生成的清单完整重跑，监督数据、求解轨迹、模型权重及规范化报告全部匹配。详见 `reports/solver_progress/experiment/verification.json`。

在 seed 56–60 上以 CPU 训练一轮，使用默认验证集划分，并为每条监督样本生成至多一条对比记录。四局解出，实验清单的八份产物均通过摘要校验。`experiment_manifest.py --reproduce-search --progress` 在退出前输出核验开始信息，并按清单顺序报告四条重跑，全部精确复现。开启进度前后，标准输出的 JSON 逐字节一致。详见 `reports/solver_progress/manifest/verification.json`。

### 固定发牌清单贯通求解、报告与整轮实验

按 2007、56、3101、15 的非连续顺序，用 5,000 节点、对称搜索跑 benchmark、综合报告和完整实验。三局胜局相同，benchmark 与完整实验的胜局文件逐字节一致。综合报告的平均实际展开为 2,151，与 benchmark 的逐局记录一致。完整实验在 CPU 训练一轮并生成对比记录，随后移除试跑清单副本。依据嵌入的发牌顺序整轮重跑，监督和对比数据、轨迹、权重与报告均一致。之前的连续范围实验也成功复现。详见 `reports/fixed_seed_batch/experiment_verification.json`。

在同一发牌清单上，用两个已保存的 CPU checkpoint 对照 8 步回退，以及共享一次游玩的 0、8 步两个档。两种模式均逐发牌报告完成，首条在退出前可读。按输出文件比较，开启进度前后的单档报告、双档报告及索引共四份 JSON 均逐字节相同。详见 `reports/fixed_seed_batch/paired_progress_verification.json`。

### 批量对照归档的发布与核验记录

以固定四局验证旧格式兼容。求解对照的五条胜局全部重新回放和精确重跑。模型对照的四份 JSON 与旧归档逐字节相同。模拟第二个回退档报告或索引发布失败后，已发布报告中的胜局分别精确重跑 1 条和 3 条。详见 `reports/atomic_comparison_writes/solver_verification.json` 和 `reports/atomic_comparison_writes/policy/verification.json`。

用 `verify_policy_comparison.py --output` 核验已搬移的模型归档。单报告与两档索引分别重跑 1 条和 3 条胜局。三份核验记录的来源和分档摘要均与对应文件匹配，命令标准输出与默认模式一致。故障归档返回 1，记录保留逐档问题。详见 `reports/policy_verification_records/verification.json`。

真实单报告中重跑 100 条游玩记录时，`--progress` 输出 153 条阶段和逐局事件。两档扫描整批重跑、只重跑胜局、只检查归档分别输出 32、15、12 条。四种试跑的首条标准错误流事件均在退出前可读，启用前后标准输出和核验记录逐字节一致。详见 `reports/policy_verification_progress/audit.json`。

把 5.58 的六份报告按现行格式汇总后，`--verify-summary` 从另一工作目录复查六份来源的原始字节摘要并重算 300 次配对。单独改写总体与逐发牌结果、等长改写来源报告均返回退出码 1，并定位到相应差异。详见 `reports/policy_summary_verification/audit.json`。

试用 5.58 归档副本的 15 个硬链接作为汇总或核验输出，命令均拒绝写入并保留文件身份及内容。覆盖来源报告、扫描索引、checkpoint、胜局 trace，以及只记录旧路径的 checkpoint。用独立路径重建的六份报告汇总与历史文件逐字节一致，seed 90、96 两条胜局均精确重跑。见 `reports/policy_archive_hardlink_protection/verification.json`。
