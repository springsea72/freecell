# 空当接龙

这是一个 Python 空当接龙项目，包含可玩的命令行与 Tkinter 界面、统一规则模型、启发式求解器，以及用于收集数据、训练和评估策略模型的离线工具。

- [项目交接文档](docs/project_handoff.md)：当前状态、代码结构、已完成工作、已知问题和下一步。
- [AI 实验记录](docs/ai_experiment_notes.md)：重要实验结果及其局限。

以下命令均在项目目录中执行，无需使用个人电脑上的绝对路径。

## 环境与运行

- Python 3.10 或更高版本。普通游戏、求解和数据工具使用标准库。
- GUI 需要 Tkinter。没有 Tkinter 时，仍可运行命令行游戏、求解器和非 GUI 工具，常规测试会跳过 GUI 模块。真实窗口测试还需要图形会话。
- 模型训练与推理需要可选的 PyTorch；CPU 可用，--device auto 会按当前安装情况选择设备。GPU 环境需按该机器的硬件与 PyTorch 官方安装方式配置。

~~~powershell
python -m unittest discover -s tests
python main.py
python main.py --seed 56
python gui.py
python gui.py --seed 56
~~~

GUI 显示当前发牌 seed，可用「按 seed 开局」重现同一局。点击「走牌提示」或按 `F1` 会在当前牌局上后台搜索，找到完整解法时给出第一步。牌桌上用金色实线框标明要移动的牌，用蓝色虚线框标明目标位置，玩家可以自行拖动。「停止」可以取消求解或结束播放。GUI 也支持撤销、调节播放速度，以及保存和加载已验证的解法 trace。

「走牌提示」和「求解播放」找到的完整解法可以互相复用。停止播放后，只要仍在该解法的搜索起点，或通过撤销回到完全相同的牌面，就可以直接显示第一步提示或重新播放。导出的 trace 保留原搜索设置和起点。

在发牌起点可点击「两阶段求解」。首轮用 3,750 节点，未解出时从启发式排名第二的对称不等价后继用 1,250 节点续搜。找到解法即从第 0 步播放。分支胜局可用「跳到续搜起点」查看第一步后的牌面，也可保存完整轨迹。走牌后该按钮停用，全部撤销回到发牌起点后可再次使用。 [150 局桌面验收](docs/ai_experiment_notes.md#桌面两阶段入口的-150-局验收)

发牌起点也可点击「末段分流求解」。首轮使用 3,750 节点，根据末段归堆进展选择续搜原队列或搜索启发式分支。解出后从第 0 步播放，回放区显示实际路径的搜索预算和深度，支持保存 trace。分支胜局可跳到第 1 步查看分支起点。 [桌面末段分流验收](docs/ai_experiment_notes.md#桌面的末段归堆分流求解)

末段分流预算耗尽后，可以点「默认重搜 10,000 节点」或「低牌重搜 10,000 节点」。两种方式都从发牌起点重新搜索。达到该上限后，可按原排序续搜至累计 12,500 节点。 [桌面重试验收](docs/ai_experiment_notes.md#桌面末段分流的手动重试)

求解或回放期间按 `Esc` 等同于「停止」。已落子的牌面保留，可以继续手动游玩。

「重玩此局」恢复当前 seed 的初始牌面。「随机开局」会换一个发牌。未完成牌局有未保存改动时，重玩、随机开局或按 seed 开局可以先保存再切换、直接切换或取消。将已保存的回合全部撤销后，也会提示确认。

也可以先点击要移动的牌，再点击目标列、空当或归堆。点击选牌或拖牌时，浅绿色虚线标出当前可以选择的落点。若所选牌组超过目标列容量，状态区会显示该列当前可接收的张数。点同一组选中的牌或按 `Esc` 可以取消选择。连续牌组从要移动的第一张牌点起。

双击列底或空当里可归堆的单张牌，可将它直接移到对应花色的归堆。该动作可单步撤销和重做。

点击「撤销」或在牌桌主窗口按 `Ctrl+Z` 可以撤销上一个回合，点击「重做」或按 `Ctrl+Y` 可以恢复已撤销的回合。右键执行普通批量归堆，点击「安全归堆」或按 `Ctrl+H` 只移动两种异色花色的上一点数均已归堆的牌。两种操作都将整组移动记为一个回合，可一次撤销和重做。走出新的动作后，已撤销的回合会清除。

桌面和终端都会显示当前归堆张数。走牌、恢复存档和撤销后可直接看到进度变化。

安全归堆可用于手动游玩。在 50 个新发牌上，先执行安全归堆再用相同预算求解时，两组都解出同样的 39 局，搜索展开只差 10 次。中段和开局的对照见 [安全归堆作为一次性搜索前缀](docs/ai_experiment_notes.md#安全归堆作为一次性搜索前缀)。

播放时可点「暂停/继续」。暂停后可单步或退一步。「跳到步号」在播放和暂停时都可用，确认后停在选定位置，取消则恢复原先的播放状态。步号 0 对应本次播放的起点，当前步号与总步数显示在求解设置旁。暂停处可以保存为牌局存档，之后恢复为可手动游玩的牌面。播放过程中使用「撤销」或有可恢复回合时使用「重做」，会先停止播放。

播放自然结束后，牌局仍在该段终点时也可以用「跳到步号」回看。撤销最后一个播放回合再重做，恢复终点后可继续回看。

步号旁可点击或拖动回放进度条。定位到新位置会暂停并显示该步的牌面。播放结束后也可定位回看，进度条会随自动播放和单步同步更新。

勾选「加载解法后暂停」再打开 trace，会在第 0 步等待。可以先跳到要看的位置，也可以点「暂停/继续」开始播放。

打开记录了中途续搜起点的 trace 后，可点「跳到续搜起点」直接定位到当时的牌面。跳转后会暂停，可以保存该步的牌局或继续播放。完整播放后仍可用同一按钮回看起点。

打开含有效单步干预记录的策略 trace 后，可点「跳到干预前」暂停在该动作之前。点「单步」会执行记录的干预动作。干预前后的牌面都可以保存，完整播放后也可以回看这一步。

桌面播放搜索解法时，状态区单独显示 trace 的节点上限、深度和排序。回看完整解法时仍可查看。旧轨迹只显示可确认的字段，桌面求解的默认设置仍显示在播放控件旁。

播放策略 trace 时，同一区域显示步数预算、回退预算、评分方式以及有效的干预步号。有追加回退预算时也显示初始上限、最终上限和归堆门槛。

在桌面主窗口按 `Ctrl+G` 可打开步号输入框，`Ctrl+P` 暂停或继续播放。暂停时可用 `Ctrl+←` 退一步、`Ctrl+→` 走一步，焦点在两个滑块上时也可使用。`Ctrl+S` 打开与「保存牌局」相同的文件对话框。

`Ctrl+O` 打开「恢复牌局」，`Ctrl+Shift+O` 打开「加载 trace」。两个入口与相应按钮使用同样的核验和确认流程。

缩小窗口时，牌桌会缩短，底部操作区仍可使用。牌列超出画布时，可以用鼠标滚轮或右侧滚动条查看。提示会滚到高亮位置，两个高亮框放不下时优先显示要拖的牌。拖牌时，把鼠标停在牌桌上沿或下沿也会滚动。在牌桌外松开会取消拖动。

桌面文件操作单独成一行，播放速度与步号放在同一行。窗口最小宽度以当前系统字体和完整牌桌的宽度为准。

播放中调整间隔会立即用于下一步。暂停时可先调整间隔，继续播放时采用新值。

用「保存牌局」和「恢复牌局」可以中断并继续手动游玩。恢复会重建牌面与撤销记录，包括一次右键操作带来的多张归堆。打开存档或解法时，程序先核验文件。未完成牌局如果有未保存改动，可以把当前牌局另存后再打开，也可以直接打开或取消。

先保存再打开时，当前牌局须保存到与待打开文件不同的位置。选择同一个文件的硬链接或符号链接时，窗口会提示另选路径并保留当前牌局。

重复保存本局时，对话框会带出上一次成功保存的目录和文件名。从桌面恢复存档或用 `gui.py --resume` 启动时，首次保存以实际打开的存档为建议路径。

保存和恢复对话框共用最近成功使用的牌局目录。开新局后，会在该目录建议新 seed 对应的文件名。

加载和保存 trace 也会共用最近成功使用的解法目录。用 `gui.py --trace` 启动时，首次对话框从打开的解法所在目录开始。

加载的解法通过回放核验后，可用「另存 trace」复制当时读入的完整文件。播放、暂停和播完回看时都可另存，副本保留搜索起点、策略干预等记录。须选择独立文件，原路径及其硬链接或符号链接都会被拒绝。桌面求解得到的解法仍用「保存 trace」导出。

关闭窗口时，如果当前路径和上次保存或恢复的路径有差异，可以保存后关闭、直接关闭或取消。撤销存档中的所有回合也会触发提示。取消选择文件或写入失败时，窗口会保留当前牌局。

终端版用 `a` 批量归堆、`s` 安全归堆、`h` 查看走牌提示、`h+` 加预算、`h2` 换排序、`hs` 请求两阶段提示、`ht` 请求末段分流提示、`u` 撤销、`d` 重做、`r` 重玩当前发牌、`w` 保存、`q` 退出。安全归堆只移动已经无需作为接牌目标的牌，整组记为一个回合。`h` 使用默认顺序和 5,000 节点。`h+` 可接着未完成的默认搜索，将总上限增加到 10,000。`h2` 用低牌压埋优先顺序从当前牌面搜索，最多 10,000 节点。同一轮输入中重复同一种提示会复用已计算的结果。

`hs` 和 `ht` 都在发牌起点可用。`hs` 沿用 3,750＋1,250 节点的固定两阶段方案。`ht` 根据首轮最后 250 次展开中的归堆进展，选择把原队列续搜到 5,000 节点或用 1,250 节点搜索启发式分支。解出后显示完整胜局的第一步，输入显示的编号即可落子。求解期间按 `Ctrl+C` 可取消本次提示并继续输入。走牌后可通过撤销或重玩回到发牌起点。

`ht` 耗尽节点预算时会列出当前还可尝试的 `h+` 和 `h2`，每种重试上限为 10,000 节点。`h+` 有普通 `h` 留下的队列时继续该队列，其余情况从当前牌面重新搜索。尝试完成后，该命令会从建议中移除，重复输入可查看缓存的结果。取消的尝试仍可重新运行。 [终端重试验收](docs/ai_experiment_notes.md#交互终端的末段分流重试提示)

`h+` 或 `h2` 用完 10,000 节点时，分别用 `h++` 或 `h2+` 接着各自的队列搜到累计 12,500 节点。两种排序可交替尝试。落子、撤销和换牌会清除当前提示的续搜队列。追加阶段按 `Ctrl+C` 取消后，可先重新输入对应的 `h+` 或 `h2`，再继续该排序。 [追加续搜验收](docs/ai_experiment_notes.md#桌面和终端的-12500-节点续搜)

批量归堆作为一个回合撤销和重做。走出新的一步或重玩后，已撤销的回合会清除。存档保存当前路径，恢复后可以撤销并重做路径中的回合。尚未获胜且已有操作时，输入 `y` 确认重玩。交互式终端获胜后可以撤销、重玩或退出，从管道读取命令时会在胜利后自动结束。终端版与桌面版共用牌局存档。

终端的牌列标为 0–7，空当标为 0–3，同一编号会出现在动作描述里。动作列表和走牌提示会显示要移动的牌，连续牌组会显示首牌和张数。落子时输入「可选动作」列表最左侧的动作编号。输入无效编号会留在当前选择，已算出的提示可以直接再看。

~~~powershell
python main.py --seed 56 --save-session game.json
python main.py --resume game.json --save-session game.json
python gui.py --resume game.json
~~~

按 `w` 可以先保存当前牌面再继续游玩。有 `--save-session` 时，回车使用该路径。仅指定 `--resume` 时，回车使用已打开的存档路径。可输入其他路径来另存。保存牌局或从解法导出牌局时，会自动创建需要的上级目录。

交互式终端在退出时遇到保存失败，可以输入另一个路径保存当前牌面。管道运行遇到保存失败时返回退出码 `1`。

## 常用命令

求解、保存并验证一局：

~~~powershell
python autoplay.py --seed 1 --max-nodes 5000 --max-depth 200 --save-trace traces/seed_000001.json
python replay.py traces/seed_000001.json
python gui.py --trace traces/seed_000001.json
~~~

Tkinter 的走牌提示和求解播放都使用对称搜索，默认预算为 5,000 节点、深度 200。对称搜索合并只交换了牌列或空当位置的局面。`autoplay.py`、`benchmark.py`、`report.py` 和 `experiment.py` 可以通过 `--collapse-symmetries` 启用相同搜索。trace 中的动作仍使用原牌局坐标。

在终端加 `--staged-initial` 可从初始牌面试用两阶段搜索。首轮用 3,750 节点和深度 200。首轮未解出时，按启发式排序挑出第二个对称不等价的后继，再用 1,250 节点和深度 199。该选项使用默认排序和对称去重，总预算为 5,000 节点。

```bash
python autoplay.py --seed 3618 --staged-initial --save-trace traces/seed_003618_staged.json
python replay.py traces/seed_003618_staged.json --reproduce-search
```

输出中的 `expanded_nodes` 是最后一次搜索的展开数，`total_expanded_nodes` 是两阶段的累计展开数。分支胜局的 trace 包含完整走法，重跑从首步落子后的牌面开始。求解命令与交互提示均已在 150 个归档发牌上逐局核对。[验收与复现命令](docs/ai_experiment_notes.md#终端两阶段入口的-150-局验收)

加 `--tail-progress-routed` 可从初始牌面试用末段归堆分流。首轮用 3,750 节点。首轮未解时，最后 250 次展开若刷新归堆峰值便沿原队列续搜至总上限 5,000，否则执行 1,250 节点的启发式分支。该入口使用默认排序与对称去重，使用 Python 标准依赖即可运行。

~~~powershell
python autoplay.py --seed 4088 --tail-progress-routed --save-trace traces/seed_004088_tail.json
python replay.py traces/seed_004088_tail.json --reproduce-search
~~~

`first_peak_expansion` 显示首轮首次达到峰值的展开序号，`route` 显示实际分流。续搜的胜局轨迹从原发牌重跑，分支胜局轨迹从首步后的牌面重跑。 [末段分流终端验收](docs/ai_experiment_notes.md#末段归堆分流的终端入口)

用 `--fusion-tail-routed` 和两批配对的核验记录试用融合分流。首轮使用 3,750 节点。未解出时，若在最近 2,500 次展开内首次达到正归堆峰值，则沿原队列追加 1,250 节点。其余走融合第一类的动作组合代表，同样给 1,250 节点。

~~~powershell
python autoplay.py --seed 4809 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json --save-trace traces/seed_004809_fusion.json
python replay.py traces/seed_004809_fusion.json --reproduce-search --check-search-counts
~~~

首轮解出和原队列续搜可以只用 Python 标准依赖。进入融合首步分支时才加载 PyTorch 和两份本地冻结权重 `reports/initial_fallback_ablation_123/original_value/policy.pt`、`reports/initial_opening_value_frozen_4401_4450/shared_encoder/policy.pt`。权重遵循仓库的本地文件约定，重新克隆后需要从既有实验目录恢复。命令用 SHA-256 核对权重，胜局 trace 用 `search_start_step` 记录实际搜索起点。 [融合分流终端验收](docs/ai_experiment_notes.md#融合分流的终端入口) · [PyTorch 依赖](requirements-ml.txt)

用 `--fusion-two-stage` 可在同一分流下试用两档冻结估值。触发首步分支时，最多八个候选各探测 20 节点，估值前两名各续到累计 50 节点，然后把剩余预算给其中估值最高的队列。输出的 `opening_nodes_allocated` 是首步分支分配的总预算，`selected_opening_nodes` 是所选队列的累计上限。胜局 trace 用后者复现。

~~~powershell
python autoplay.py --seed 5734 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --save-trace traces/seed_005734_two_stage.json
python replay.py traces/seed_005734_two_stage.json --reproduce-search --check-search-counts
~~~

[两级筛选终端验收](docs/ai_experiment_notes.md#两档冻结估值的命令行入口)

用 `--opening-first-probe-readout` 可在两级筛选中试用已验证的 74 局成对读出。参数接收拟合验收记录。20 节点的晋级由该读出评分，50 节点的最终选择沿用冻结评分。终端输出所用评分和读出 SHA-256，可与任一种现有模型补搜以及原队列续搜组合。 [首档读出终端验收](docs/ai_experiment_notes.md#首档成对读出的终端试用入口)

~~~powershell
python autoplay.py --seed 7297 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --opening-first-probe-readout reports/matched_opening_pause_value_folds_4651_7200/verification.json --save-trace traces/seed_007297_pairwise.json
python replay.py traces/seed_007297_pairwise.json --reproduce-search --check-search-counts
~~~

用 `--split-opening-retry` 可在两级筛选的失败模型分支追加一次补搜。先给已选队列追加 700 节点，未解时给融合首步 550 节点。两个首步相同就沿原队列追加全部 1,250 节点。终端报告每阶段的首步、累计上限、当次分配和实际展开量，胜局 trace 用获胜阶段的首步和累计上限复现。 [终端拆分补搜验收](docs/ai_experiment_notes.md#固定拆分补搜的终端入口)

~~~powershell
python autoplay.py --seed 6347 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --split-opening-retry --save-trace traces/seed_006347_split.json
python replay.py traces/seed_006347_split.json --reproduce-search --check-search-counts
~~~

用 `--resume-selected-opening-700` 可在模型分支耗尽后沿所选队列追加 700 节点。两个首步相同时，沿同一队列追加全部 1,250 节点。它可与任一原队列续搜选项同用，并与 `--split-opening-retry` 二选一。 [700 节点终端验收](docs/ai_experiment_notes.md#所选队列-700-节点续搜的终端入口)

~~~powershell
python autoplay.py --seed 6828 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --resume-selected-opening-700 --extend-original-queue-on-progress --save-trace traces/seed_006828_selected_700.json
python replay.py traces/seed_006828_selected_700.json --reproduce-search --check-search-counts
~~~

用 `--extend-original-queue` 可在两级筛选的原始队列用完 5,000 节点时继续追加 1,250 节点。终端显示是否触发、累计上限和实际追加展开量，胜局从第 0 步按 6,250 节点复现。可同时传入 `--split-opening-retry`，让两条补搜路线各自处理对应的失败分支。 [终端原始队列续搜验收](docs/ai_experiment_notes.md#原始队列续搜的终端入口)

~~~powershell
python autoplay.py --seed 6530 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --extend-original-queue --save-trace traces/seed_006530_extended.json
python replay.py traces/seed_006530_extended.json --reproduce-search --check-search-counts
~~~

用 `--extend-original-queue-on-progress` 可按归堆进展选择是否追加原始队列。用完 5,000 节点时，如果当前正归堆峰值在最近 2,000 次展开内首次达到，或待展开前 20 个位置中有一个归堆数至少为峰值减一且还有牌可归堆，就续搜到 6,250。终端报告这两个信号、是否触发和实际追加展开量。可与 `--split-opening-retry` 同用。 [条件续搜的终端验收](docs/ai_experiment_notes.md#原始队列条件续搜的终端入口)

~~~powershell
python autoplay.py --seed 6637 --fusion-two-stage reports/opening_tail_window_holdout_4951_5000/verification.json --extend-original-queue-on-progress --save-trace traces/seed_006637_progress.json
python replay.py traces/seed_006637_progress.json --reproduce-search --check-search-counts
~~~

预留 seed 5751–5800 上，两个命令行入口各解出 39 局。累计 200 局，两级筛选解出 154 局，融合首步解出 152 局，两级筛选少展开 4,284 个节点。两种策略各有独有胜局。 [命令行独立对照](docs/ai_experiment_notes.md#两个融合命令的独立-50-局对照)

回查这 200 局里的 23 个首步分支，802 个合法首步分别在 1,080 和 1,250 节点上限内搜索。两个上限都在同样的 11 局找到可解首步。两级筛选漏掉的 7 局中，有 5 局的可解首步在八候选内但未晋级。 [全首步回查](docs/ai_experiment_notes.md#两级筛选的全首步回查)

在同一批 23 局里固定八候选、第二档和总预算，冻结首档、学习首档、两者的等权名次融合分别解出 4、5、4 局。学习首档补回两局并少解一局，进入预留的 50 局对照。 [首档排序回顾](docs/ai_experiment_notes.md#三种首档排序的归档对照)

预留 seed 5801–5850 上，两档冻结解出 35 局，学习首档与现行融合首步各解出 34 局。两档冻结将三局的可解首步送进第二档，学习首档覆盖其中一局。命令行和桌面两级筛选继续使用两档冻结。 [学习首档独立验证](docs/ai_experiment_notes.md#学习首档的独立-50-局验证)

在 35 个归档触发局上，首档用单个暂停牌面、前 3 个牌面均值、前 5 个牌面均值分别解出 6、5、5 局。前 5 个均值多让一局的胜步晋级，首档估值牌面数为单牌面的五倍。 [队列均值对照](docs/ai_experiment_notes.md#首档暂停队列的多牌面估值)

固定首档和晋级队列后，第二档用单牌面、前 3 个均值、前 5 个均值分别解出 6、6、4 局。前 3 个均值补回 5844，少解 5812，现有两档冻结继续使用单牌面。 [第二档队列均值对照](docs/ai_experiment_notes.md#第二档暂停队列的多牌面估值)

固定 1,250 节点总分配，晋级队列各续到 50、100 或 150 节点再选，在 35 个归档触发局上分别解出 6、2、2 局。现有两级筛选继续在 50 节点处选择。 [晋级队列预算对照](docs/ai_experiment_notes.md#晋级队列的续探测预算)

在预留 seed 5851–5900 上，两个命令行入口解出同一批 39 局。累计 300 局，两级筛选解出 228 局，现行融合首步解出 225 局，两级筛选合计少展开 6,927 个节点。 [现有命令行的独立复测](docs/ai_experiment_notes.md#两个融合命令的独立复测)

累计 300 局中的 43 个首步触发局已生成 688 份暂停牌面及续搜标签。新增训练组与历史回顾组按发牌隔离，分别有 104、45 对同局正反候选。 [暂停估值标签扩充](docs/ai_experiment_notes.md#扩充暂停估值的发牌标签)

合并后的 61 局按发牌做四折，平衡二分类折外解出 8 局，成对排序解出 6 局。20 局历史回顾中，扩充训练首档解出 2 局，原学习首档解出 1 局，冻结首档解出 3 局。 [扩充训练与回顾](docs/ai_experiment_notes.md#扩充训练后的首档读出)

预留的 5901–5950 中，融合首步、两档冻结和扩充训练首档都解出相同的 34 局。两种筛选都在 5918、5926 的候选池找到可解首步，均在首档漏掉。命令行和桌面继续使用两档冻结。 [扩充首档独立验证](docs/ai_experiment_notes.md#扩充首档的独立-50-局验证)

全首步回查覆盖这批触发筛选的 7 局、两档预算下的 480 次搜索。只有 5918 和 5926 在 1,080 节点内可解，两种估值下的最佳可解首步均排第三。 [全首步回查](docs/ai_experiment_notes.md#扩充首档独立验证的全首步回查)

在 5601–5950 的 50 个历史触发局中，两个晋级位解出 7 局，三个晋级位解出 5 局。三晋级让 5918、5926 的胜步进入第二档，最终均选择了另一条队列。现有入口保留两个晋级位。 [晋级位数量对照](docs/ai_experiment_notes.md#两个与三个晋级位的固定预算对照)

固定晋级名单及最终预算后，两晋级使用 50 节点评分解出 7 局，换成 20 节点评分或两者均值均解出 6 局。命令行和桌面继续使用 50 节点评分。 [晋级后的最终评分对照](docs/ai_experiment_notes.md#固定晋级名单的最终评分对照)

用实际晋级队列的 50 节点牌面按发牌做四折成对训练。两晋级的成对评分折外解出 4 局，冻结评分解出 7 局。三晋级对应 2 局和 5 局。现有入口继续使用两晋级与冻结评分。 [最终选择的四折成对训练](docs/ai_experiment_notes.md#最终选择的四折成对训练)

预留 5951–6000 的终端实跑中，融合首步解出 38 局，两档冻结解出 37 局。累计 400 局，两档冻结解出 299 局，融合首步解出 297 局。独立批次的唯一差异是 5976，同一首步在 1,250 节点内解出，在 1,080 节点内未解出。 [两个命令的独立复测与 400 局汇总](docs/ai_experiment_notes.md#两个融合命令的独立复测与-400-局汇总)

在 57 个历史触发局上，20/50、15/35、10/30 三种探测分别解出 7、6、8 局。10/30 让 5976 获得 1,160 节点，该首步实际需要 1,157 节点。现有入口继续使用 20/50，10/30 进入独立验证。 [缩短探测的固定预算对照](docs/ai_experiment_notes.md#缩短两档探测的固定预算对照)

预留 6001–6050 中，融合首步、20/50 和 10/30 解出完全相同的 40 局。6025 在两种探测的候选池中都有胜步，两种探测均未让胜步晋级。现有入口继续使用 20/50。 [短探测独立复测](docs/ai_experiment_notes.md#短探测的独立-50-局复测)

最近两批的 10 个分支触发局中，全部合法首步在 1,250 节点内能解出 4 局。5951 和 6025 均有足够预算且胜步在候选池，两个探测方案都在晋级时漏掉。 [短探测的全首步回查](docs/ai_experiment_notes.md#短探测两批触发局的全首步回查)

在 60 个历史触发局中，冻结评分晋级解出 7 局，队首优先级晋级解出 2 局，两种信号各选一条解出 4 局。现有入口继续用冻结评分晋级。 [首档晋级信号对照](docs/ai_experiment_notes.md#首档冻结评分与队首优先级)

固定这 60 局已选的首步和预算后，融合首步采用默认排序解出 5 局，低牌压埋优先解出 4 局。两级筛选已选队列对应 7 局和 0 局。首选分支继续采用默认排序。 [固定首步搜索排序对照](docs/ai_experiment_notes.md#固定首步的搜索排序对照)

预留 6051–6100 中，现行两级筛选解出 42 局。5 个未解的模型分支按同一融合首步重试，默认和低牌压埋优先均未补回胜局。现有入口和重试选项维持原配置。 [首步重试独立验证](docs/ai_experiment_notes.md#两级筛选失败后的首步重试)

全首步回查发现，这 5 局中有 4 局可用默认排序在 1,250 节点内解出，胜步均不在融合代表所在的对称类。6074 的两级筛选已经选中胜步，需要至少 1,145 节点，比原上限多 65 个。 [重试局全首步回查](docs/ai_experiment_notes.md#首步重试失败局的全首步回查)

在预留 6101–6150 上，原两级筛选解出 39 局。6 个失败分支中，追加 1,250 节点继续已选队列补回 6131，从融合首步等额重搜没有新增胜局。 [已选队列的等预算补搜](docs/ai_experiment_notes.md#继续已选队列的等预算独立验证)

第二批 6151–6200 的两种补搜均补回 6151 和 6182。合并两批共 100 局，两级筛选单独解出 77 局，继续已选队列为 80 局，从融合首步重搜为 79 局。两种补搜分别额外展开 9,032 和 7,980 个节点。 [两批配对](docs/ai_experiment_notes.md#已选首步续搜的第二批独立复测)

回查两种补搜都耗尽预算的 8 局，在 1,250 和 2,330 节点内分别有 3 局和 4 局存在可解首步。每个可解局的候选名单都含胜步，这些胜步均未晋级。 [全首步回查](docs/ai_experiment_notes.md#两种补搜都耗尽预算的全首步回查)

在 11 个历史失败分支上，按暂停估值或原候选顺序选择未晋级队列，各追加 1,250 节点，均只补回 6129。原已选队列续搜在同批补回 3 局。 [未晋级队列校准](docs/ai_experiment_notes.md#未晋级首步队列的历史校准)

未晋级规则在 6201–6250 的独立复测中未补回新胜局。原两级筛选解出 41 局，触发补搜的 5 局中，四种补搜都耗尽预算。 [未晋级队列独立对照](docs/ai_experiment_notes.md#未晋级队列的独立对照)

逐条续搜 16 个触发局的 88 条未晋级队列，在 5 局找到胜步。独立批次中，6233 的候选胜步被两条规则漏过，6235 的胜步都在候选名单外，另 3 局在累计 1,270 节点内无合法首步可解。 [未晋级队列覆盖回查](docs/ai_experiment_notes.md#未晋级队列的覆盖回查)

在 16 个历史触发局使用同一追加预算，35 节点二次探测未补回胜局。50 节点方案和原暂停估值规则都只补回 6129，合计少展开 790 个节点。 [二次探测校准](docs/ai_experiment_notes.md#未晋级队列的二次探测校准)

固定 50 节点方案在 6251–6300 的独立对照中未补回胜局。9 个触发局中，融合首步重搜补回 6283，继续原已选队列补回 6288。 [固定二次探测独立对照](docs/ai_experiment_notes.md#固定-50-节点二次探测的独立对照)

回查四批 25 个触发局后，把追加预算按已选队列 700、融合首步 550 分配，重现了已选队列全额续搜的 4 个胜局，合计少展开 3,132 个节点。两种全额补搜已知的 5 个胜局全部保住时，实测胜路要求的固定预算至少为 1,534 节点。 [两路补搜的预算拆分](docs/ai_experiment_notes.md#两个首步的补搜预算拆分)

固定 700/550 在 6301–6350 补回唯一触发局 6347，与已选队列全额续搜均为 44/50。该局在续搜阶段就获胜，两种方案均额外展开 28 个节点。 [固定拆分独立对照](docs/ai_experiment_notes.md#固定-700550-拆分的独立对照)

合并 6301–6400 两批，固定 700/550 与已选队列全额续搜均解出 80/100，融合首步全额重搜解出 79/100。4 个触发局中，6399 走完两阶段，固定拆分较已选队列全额续搜合计少展开 187 个节点。 [固定拆分两批汇总](docs/ai_experiment_notes.md#固定拆分的第二批独立对照)

在新预留的 6401–6450 上，两条终端命令均解出 35/50，拆分触发 6 次，额外展开 6,100 个节点。合并三批后，原两级筛选解出 114/150，固定拆分解出 115/150，唯一新增胜局为 6347。 [终端第三批独立对照](docs/ai_experiment_notes.md#固定拆分的终端独立-50-局对照)

三批中有 26 局沿原初始队列续搜至 5,000 节点仍未解出。历史回查中，追加 500 节点补回 6384，追加 1,250 节点还补回 6427。两局的最低累计上限为 5,080 和 6,235，已精确重跑。 [原始队列追加预算校准](docs/ai_experiment_notes.md#原始队列的追加预算校准)

在独立的 6451–6500 上，原两级筛选解出 37/50，700/550 补回 6471，解出 38/50。按失败路线组合补搜也解出 38/50，其中原初始队列追加 1,250 节点触发 9 次，额外展开 9,898 个节点，未补回新胜局。 [按失败路线补搜的独立对照](docs/ai_experiment_notes.md#按失败路线补搜的独立-50-局对照)

在 6501–6550 的独立复测里，原两级筛选和 700/550 均解出 36/50。按失败路线组合补回 6530、6541，解出 38/50。合并两批后，原两级筛选解出 73/100，700/550 解出 74/100，组合解出 76/100。原始队列延长共触发 18 次，额外展开 16,855 个节点。 [第二批复测及百局汇总](docs/ai_experiment_notes.md#按失败路线补搜的第二批复测)

在 6301–6550 的历史 44 个原始队列暂停局中，按归堆进展筛选后只续搜 18 局，保住四个已知胜局，比全部续搜少展开 27,034 个节点。 [原始队列续搜条件回查](docs/ai_experiment_notes.md#原始队列续搜条件的历史回查)

在独立的 6551–6600 上，两级筛选解出 39/50。每次继续原始队列和按固定条件续搜均补回 6564，解出 40/50。规则跳过 7 个暂停局中的 4 个，少展开 5,230 个节点。 [原始队列续搜条件的独立对照](docs/ai_experiment_notes.md#原始队列续搜条件的独立-50-局对照)

在 6601–6650 的复测中，两种续搜均补回 6637、6640。合并两批，原两级筛选解出 75/100，两种续搜均解出 78/100。规则续搜 6 局，跳过的 7 局在完整续搜下均未解出，合计少展开 8,919 个节点。 [原始队列续搜条件的百局汇总](docs/ai_experiment_notes.md#原始队列续搜条件的第二批复测)

同一百局做了三轮配对计时。在 13 个原队列暂停局上，条件续搜比完整续搜每批少用约 0.28 秒 CPU 时间。整批 100 局的差值在各轮有正有负。采集暂停信号的单局配对开销中位数为 0.94 毫秒。 [条件续搜的 CPU 配对计时](docs/ai_experiment_notes.md#原始队列条件续搜的-cpu-配对计时)

条件续搜现在只采集队列头部，最多取 20 个有效待展开位置。52 个暂停配对的处理时间中位数从 0.961 毫秒降到 0.359 毫秒。57 个暂停局的队列顺序、续搜判定和结果均与完整快照一致。 [限量暂停快照验收](docs/ai_experiment_notes.md#原始队列暂停快照的限量采样)

两级筛选的常规首步评分只采集一个有效队列头，最终晋级队列续搜时关闭探测观察器。21 个归档分支的评分、晋级和搜索结果逐项一致，5764 和 5887 的胜局轨迹也已用终端精确复现。 [首步探测快照验收](docs/ai_experiment_notes.md#两级筛选的首步探测快照优化)

在独立的 6651–6700，原两级筛选解出 40/50。完整或有条件的原队列续搜与 `700/550` 组合后均补回 6696，解出 41/50。条件方案跳过三个完整续搜也未解出的原队列，少展开 2,762 个节点。 [组合补搜的独立终端对照](docs/ai_experiment_notes.md#两条补搜路线组合的独立终端对照)

在 6701–6750 复测中，两种组合均靠拆分补搜救回 6723 和 6730，从 39/50 提升到 41/50。合并两批，原两级筛选解出 79/100，两种组合均解出 82/100。条件组合保留同一组胜局，比完整组合少展开 4,035 个节点。 [第二批复测及百局汇总](docs/ai_experiment_notes.md#两条补搜路线组合的第二批复测)

历史回查 6301–6750 的 41 个模型分支补搜局。只续所选队列 700 节点保留了 `700/550` 的 4 个新增胜局，少展开 8,443 个节点。只续 1,250 节点额外救回 6604，比拆分多展开 3,162 个节点。按优先保留胜局的规则，冻结 1,250 节点方案参加下一批独立对照。 [历史配对与冻结方案](docs/ai_experiment_notes.md#拆分补搜与所选队列预算的历史对照)

独立的 6751–6800 中，原两级筛选和三种补搜方案均解出 36/50。四次模型分支补搜均耗尽预算，700 节点方案比拆分少展开 1,551 个节点，1,250 节点方案多展开 521 个节点。 [冻结预算的独立对照](docs/ai_experiment_notes.md#所选队列补搜预算的独立-50-局对照)

复测 6801–6850 后，两批合计基线解出 71/100，三种补搜均靠所选队列救回 6828，解出 72/100。只续 700 比拆分少展开 3,314 个节点，只续 1,250 多展开 1,650 个节点。完整原队列续搜还解出了条件方案跳过的 6827。 [第二批复测及百局汇总](docs/ai_experiment_notes.md#所选队列补搜预算的第二批复测)

回查 6301–6850 的 87 个原队列暂停局，现有条件保留了完整续搜 9 个胜局中的 8 个，漏掉的是 6827。该局最小获胜上限为 5,549。将峰值时窗放宽至 3,000、仍检查前 20 个位置，可补回 6827，较现有条件多展开 27,271 个节点。该方案已为 6851–6900 冻结。 [原队列漏判回查](docs/ai_experiment_notes.md#原队列漏判与续搜条件放宽)

6851–6900 的独立对照中，原两级筛选和三种原队列续搜方案均解出同样的 34 局。3,000 / 前 20 比现有条件多触发 6882，多展开 953 个节点，未解出该局。 [放宽条件的独立对照](docs/ai_experiment_notes.md#放宽原队列续搜条件的独立对照)

在 6901–6950 实跑三个终端方案，基线解出 38/50，两种补搜均解出 40/50。6928 由原队列续搜救回，6934 由同首步全预算复用救回。只续 700 保留了相同胜局，比拆分少展开 937 个节点。 [700 节点终端选项的独立对照](docs/ai_experiment_notes.md#所选队列-700-节点终端选项的独立对照)

合并三批 150 局做六轮配对计时。模型已加载时，只续 700 与拆分均解出同样的 112 局，且只续 700 的整批实际用时每轮都更短，配对中位差为 0.190 秒。在触发模型补搜的 14 局上，配对实际用时中位差为 0.303 秒。 [150 局配对计时](docs/ai_experiment_notes.md#两种模型补搜的-150-局配对计时)

回查 100 个原队列暂停局时，保持现有触发续到 6,250，补充触发只续到 5,600，可补回 6827 并保留完整续搜的全部 10 个胜局。相比放宽条件后统一续到 6,250，少展开 15,347 个节点。该方案已为 6951–7000 冻结。 [短续搜预算回查](docs/ai_experiment_notes.md#原队列补充触发的短续搜预算)

6951–7000 的独立对照中，基线解出 35/50，四种原队列续搜方案均靠 6975 提升到 36/50。5,600 在三个补充触发局比统一续到 6,250 少展开 2,089 个节点，三个局均未解出。 [5,600 短续搜的独立对照](docs/ai_experiment_notes.md#原队列-5600-短续搜的独立对照)

7001–7050 复测后，两批共 100 局中基线解出 74 局，四种续搜均解出同样的 76 局。5,600 比放宽条件后统一续到 6,250 少展开 2,643 个节点，较现有条件多展开 2,454，获得的胜局相同。 [第二批及百局汇总](docs/ai_experiment_notes.md#原队列-5600-短续搜的第二批复测)

回查 6901–7050 的 17 个模型分支失败局，1,250 和 2,330 节点分别在 5 局和 7 局找到可解首步。2,330 档有 5 局的可解首步进了八候选但未晋级，只有 6934 能沿基线已选首步获胜。 [两档全首步回查](docs/ai_experiment_notes.md#69017050-模型分支的两档全首步回查)

按最终队列实际分到的 1,080 节点补测后，八候选含可解首步的有 6932、7007、7041 三局。冻结、学习和等权融合三种首档排序都只让 6932 的可解首步晋级，随后均漏选。首档继续使用冻结评分。 [固定预算下的首档排序复查](docs/ai_experiment_notes.md#固定预算下的首档排序复查)

预留 7051–7100 的最终评分对照中，冻结、学习和等权融合均解出同样的 38 局。学习及融合只在 7054 改选，少展开 407 个节点，该局仍未解出。两级筛选保留现有最终评分。 [最终评分的独立对照](docs/ai_experiment_notes.md#最终价值评分的独立-50-局对照)

在 6901–7100 的 21 个失败模型分支上，按现行 700／1,250 追加规则继续已选队列补回 6934。同额改续另一条晋级队列少展开 1,259 个节点，但未补回胜局。6932 的另一条晋级队列至少需要从 50 追加 949 个保留节点。 [两条晋级队列的等额补搜](docs/ai_experiment_notes.md#两条晋级队列的等额追加对照)

在同一批失败分支上，将固定 1,250 节点改为已选队列 300、另一晋级队列 950，补回 6932 并保留 6934。较现行 700／550 拆分少展开 27 个节点，较只续 700 多展开 5,012 个。这个分配按历史临界值选定，已冻结供独立验证。 [拆分补搜回查](docs/ai_experiment_notes.md#另一晋级队列的-300950-拆分回查)

在预留 7101–7150 上，基线解出 37/50，三个补搜方案均补回 7114、7141，解出 39/50。300／950 比现行拆分少展开 42 个节点，比只续 700 多展开 570 个，现行入口保留。 [拆分补搜独立对照](docs/ai_experiment_notes.md#另一晋级队列拆分的独立-50-局对照)

7151–7200 复测后，两批共 100 局，基线解出 73 局，三个补搜方案均解出相同的 76 局。300／950 较现行拆分少展开 161 个节点，较只续 700 多展开 1,981 个，保留作历史实验。 [拆分补搜百局复测](docs/ai_experiment_notes.md#另一晋级队列拆分的百局复测)

回查上述 100 局中的 13 个模型分支，按实际最终上限 1,080 搜索 453 个合法首步。9 局存在可解首步，8 局在八候选中已有可解首步，只有基线已解的两局将它送进晋级名单。已归档八候选的 208 份暂停牌面和对应胜负标签。 [同预算开局标签](docs/ai_experiment_notes.md#实际最终预算的全首步标签)

合并成 74 个发牌后，冻结首档、平衡二分类、同局成对排序的折外实搜分别解出 8、6、8 局。成对排序与冻结各有三局独有胜局，已冻结成对排序读出供独立验证。 [按发牌四折对照](docs/ai_experiment_notes.md#扩充到-74-局的首档价值四折对照)

在预留 7201–7250 上，冻结首档、61 局学习读出和 74 局成对读出均解出同样的 38 局。只有 7236 触发模型分支，两份学习读出均改选并少展开 12 个节点。 [首档读出的独立对照](docs/ai_experiment_notes.md#扩充首档价值读出的独立-50-局对照)

7251–7300 复测中，74 局成对读出独自解出 7297。两批合计冻结和 61 局读出解出同样的 75 局，74 局读出解出 76 局，保留全部基线胜局并少展开 539 个节点。 [首档读出的百局复测](docs/ai_experiment_notes.md#扩充首档价值读出的百局复测)

7301–7350 的三种评分均解出同样的 37 局。三批合计冻结和 61 局读出各解出 112 局，74 局成对读出解出 113 局并较冻结少展开 669 个节点。 [首档读出的 150 局确认](docs/ai_experiment_notes.md#扩充首档价值读出的-150-局独立确认)

7351–7400 的真实终端对照中，两种设置解出同样的 43 局。合并此前 150 局后，冻结首档解出 155 局，成对读出解出 156 局并少展开 424 个节点。 [终端独立对照](docs/ai_experiment_notes.md#首档成对读出的终端独立对照)

7401–7450 的两种终端设置解出同样的 34 局。合计 250 局，冻结首档解出 189 局，成对读出解出 190 局并少展开 221 个节点，唯一新增胜局仍为 7297。 [250 局终端复测](docs/ai_experiment_notes.md#首档成对读出的-250-局终端复测)

回查 7351–7450 的 13 个模型分支，在实际 1,080 节点上限下搜索 448 个合法首步。5 局有可解首步，两种设置都只解出 7401。7438、7441 的可解首步都在八候选内，均止于晋级。 [全首步回查](docs/ai_experiment_notes.md#终端两批复测的全首步回查)

在 7201–7450 的 24 个历史模型分支上，成对读出增加第三个晋级位后补回 7423，保留原有三局胜局，分支少展开 833 个节点。成对读出的三晋级配置进入独立验证。 [两种评分与晋级位数交叉对照](docs/ai_experiment_notes.md#两种首档与两个或三个晋级位的交叉对照)

在预留 7451–7500 上，冻结两晋级、成对两晋级与成对三晋级均解出相同的 39 局。成对三晋级较成对两晋级少展开 169 个节点，较冻结两晋级多展开 286 个节点。 [成对三晋级的独立对照](docs/ai_experiment_notes.md#成对三晋级的独立-50-局对照)

加入 7501–7550 后，百局中冻结两晋级解出 76 局，两种成对配置解出相同的 75 局。冻结独有胜局为 7547。成对三晋级比成对两晋级少展开 227 个节点，继续保留为实验配置。 [成对三晋级的独立百局复测](docs/ai_experiment_notes.md#成对三晋级的独立百局复测)

固定成对晋级名单回查 35 局后，两晋级沿用 20 节点名次补回 7547，保留现有 4 局胜局，分支少展开 1,724 个节点。两晋级配置将用预留发牌独立复测。 [固定成对晋级名单的最终评分](docs/ai_experiment_notes.md#固定成对晋级名单的最终评分)

在预留 7551–7600，现有成对两晋级解出 39 局，冻结两晋级解出 38 局，沿用首档名次的候选解出 37 局。现有成对设置在 7551、7570 的同批晋级名单中选中了可解队列。 [最终名次的独立对照](docs/ai_experiment_notes.md#成对两晋级沿用首档名次的独立-50-局)

回查 7201–7600 的 42 个模型分支，归档实际晋级队列的 142 份暂停牌面和固定预算标签，其中 9 局提供 23 个同局胜负对。 [晋级队列标签](docs/ai_experiment_notes.md#实际晋级队列的-50-节点暂停标签)

合并 92 局后，四折拟合的最终读出在成对首档下解出 13 局，与冻结终选持平，新增 7547、损失 7401。下一步用预留发牌独立评估这项取舍。 [最终读出四折验证](docs/ai_experiment_notes.md#合并-92-局的最终价值读出四折验证)

预留 7601–7650 的三种配置解出相同的 40 局。两局触发模型分支，锁定的 92 局读出与现有成对设置选中相同首步，均展开 60,784 个节点。 [最终读出的独立对照](docs/ai_experiment_notes.md#锁定最终价值读出的独立-50-局)

加入 7651–7700 后，三种设置解出同样的 79/100 局。锁定读出在 7 个模型分支中改选 3 局，较现有成对设置少展开 165 个节点，继续保留为实验配置。 [最终读出的独立百局复测](docs/ai_experiment_notes.md#锁定最终价值读出的独立百局复测)

回查 7551–7700 的 14 个模型分支，在 481 个合法首步里找到 57 个可解坐标，共覆盖 9 局。7595、7698 的八候选覆盖了可解首步所属的对称类，类内实际入围坐标均未解。 [最终读出复测的全首步回查](docs/ai_experiment_notes.md#最终读出复测的全首步回查)

固定八个候选类，在 27 局历史模型分支上改变类内代表。按冻结动作排序与取最早合法坐标选出同一组首步。两者都让冻结首档补回 7595，同时让成对首档丢掉 7695。 [固定候选类的代表对照](docs/ai_experiment_notes.md#固定候选类的代表对照)

独立发牌 7701–7750 有 6 局进入模型分支。取最早合法坐标后，冻结首档和成对首档各自保留原来的 37 和 36 局胜局，整批分别多展开 290 和 86 个节点。 [类内代表的独立 50 局对照](docs/ai_experiment_notes.md#类内代表的独立-50-局对照)

合并 7701–7800 的两批独立对照后，冻结首档和成对首档各自保留原来的 76 和 75 局胜局。更换类内代表分别多展开 290 和 200 个节点。后续回查这百局中进入模型分支的 9 局。 [类内代表的独立百局复测](docs/ai_experiment_notes.md#类内代表的独立百局复测)

回查这 9 局的 309 个合法首步后，找到 48 个预算内可解坐标，覆盖 5 局。现有代表下，两种首档都漏晋级了 7709、7715、7717 的可解首步。 [类内代表复测的全首步回查](docs/ai_experiment_notes.md#类内代表复测的全首步回查)

在固定 1,080 节点最终上限的 36 局历史对照里，冻结首档让三条队列晋级至 35 节点后由 5 胜增至 6 胜，保住所有基线胜局并少展开 490 个节点。下一批独立发牌验证这项安排。 [固定最终上限的晋级安排对照](docs/ai_experiment_notes.md#固定最终上限的晋级安排对照)

独立发牌 7801–7850 中，三晋级至 35 节点与两组现有对照解出了相同的 35 局。三晋级相对冻结对照多展开 289 个节点，5 个模型分支只有 7833 的八候选中存在预算内可解首步。 [固定末档上限的三晋级独立对照](docs/ai_experiment_notes.md#固定末档上限的三晋级独立对照)

合并 7801–7900 后，三组仍解出相同的 68 局。三晋级相对冻结对照少展开 112 个节点，成对首档比三晋级再少展开 817 个节点。后续转向复查终选信号。 [固定末档上限的三晋级独立百局复测](docs/ai_experiment_notes.md#固定末档上限的三晋级独立百局复测)

固定 49 局的实际晋级名单后，冻结首档用队列前三牌面均分终选，由 6 胜增至 7 胜，补回 7568 并少展开 451 个节点。下一批独立发牌验证这项终选规则。 [固定晋级名单的前三牌面终选对照](docs/ai_experiment_notes.md#固定晋级名单的前三牌面终选对照)

独立发牌 7901–7950 中，前三牌面均分与冻结单牌面终选均解出相同的 40 局，都展开 77,229 个节点。均分的终选估值覆盖 42 个牌面，单牌面规则覆盖 14 个。 [前三牌面均分终选的独立对照](docs/ai_experiment_notes.md#前三牌面均分终选的独立-50-局对照)

合并 7901–8000 后，前三牌面均分与冻结单牌面仍解出相同的 81 局，均分少展开 3 个节点，终选估值牌面数由 32 增至 96。后续回查晋级前漏掉的可解首步。 [前三牌面均分终选的独立百局复测](docs/ai_experiment_notes.md#前三牌面均分终选的独立百局复测)

全首步回查在 16 个模型分支的 562 个合法坐标中找到 56 个可解首步，覆盖 8 局。7913 和 7963 的八候选含可解首步所属的对称类，三组采用的类内坐标均未解出。 [前三牌面均分独立百局的全首步回查](docs/ai_experiment_notes.md#前三牌面均分独立百局的全首步回查)

固定首步后的列序和空当顺序，让 7963 的入围坐标 16 解出，但使可解发牌从 8 局降到 7 局，并使 7901 原先选中的两条胜路失效。将固定布局保留在实验归档。 [首步后等价布局实搜](docs/ai_experiment_notes.md#首步后等价布局实搜)

20 节点晋级时用前三牌面均分，补回 7996、丢失 7901，原始布局下的两组仍各解出 4 个模型分支。 [前三牌面均分的首档晋级对照](docs/ai_experiment_notes.md#前三牌面均分的首档晋级对照)

保留单牌面首名并按两种首名是否一致补第二个晋级位，保住四个原有胜局，并让 7996 的可解首步晋级。该局的 50 节点终选仍选中了未解首步。 [保留单牌面首名的两晋级回查](docs/ai_experiment_notes.md#保留单牌面首名的两晋级回查)

固定这两条晋级队列后，50 节点前三牌面均分仍解出相同四局，7996 继续选了坐标 5。终选估值由 32 个牌面增至 96 个，实际少展开 5 个节点。 [固定两晋级队列的终选均分回查](docs/ai_experiment_notes.md#固定两晋级队列的终选均分回查)

8001–8050 独立对照中，现行规则、保留单牌面首名的晋级规则及首档分歧终选均解出同样的 34 局。分歧终选改选两局，两局仍未解出，两个候选均收束在实验归档。 [两晋级和首档分歧终选的独立 50 局](docs/ai_experiment_notes.md#两晋级和首档分歧终选的独立-50-局)

对独立 50 局的 306 个合法首步逐一回查，累计 1,080 节点能解出 3 局，1,250 节点能解出 4 局。新增的 8011 和已有胜步的 8029、8036 都漏在实际晋级。 [独立 50 局的全首步两档回查](docs/ai_experiment_notes.md#独立-50-局的全首步两档回查)

在合并的 25 个历史模型分支上，四条晋级补回 8029 和 8036，也在终选丢掉三个原有胜局。三条和四条晋级各解出 4 局，原两条晋级解出 5 局。 [两批模型分支的等预算晋级回查](docs/ai_experiment_notes.md#两批模型分支的等预算晋级回查)

固定四条晋级队列后，30 节点前三牌面均分找回 7901、7969，丢失 8029。相对两晋级基线，均分补回 8036、丢失 7988，两组均解出 5 局。 [四条晋级至 30 节点的终选均分回查](docs/ai_experiment_notes.md#四条晋级至-30-节点的终选均分回查)

四晋级终选标签保存了 296 个真实的 30 节点暂停牌面。拟合候选和回顾分区按发牌隔离，分别包含 40 和 26 个同局胜负对。 [四晋级终选的 30 节点暂停标签](docs/ai_experiment_notes.md#四晋级终选的-30-节点暂停标签)

冻结编码器的线性终选读出折外解出 6 局，和单牌面持平；回顾集解出 4 局，前三牌面均分解出 5 局。学习读出找回的胜局与冻结评分互补。 [四晋级终选的线性读出四折对照](docs/ai_experiment_notes.md#四晋级终选的线性读出四折对照)

单牌面加学习读出的等权名次和在 25 局回顾中保住四晋级单牌面的 4 个胜局，并补回 7988。49 局折外仍比单牌面少解 1 局，下一批将独立检验。 [四晋级终选的等权名次和](docs/ai_experiment_notes.md#四晋级终选的等权名次和)

8051–8100 的独立实跑中，现行两晋级、四晋级单牌面和四晋级名次和均解出同样的 34 局。8065 与 8088 的可解首步已经晋级，三组均在终选漏掉。 [四晋级名次和的独立 50 局](docs/ai_experiment_notes.md#四晋级名次和的独立-50-局)

名次和首名并列时优先学习读出，在历史回查中补回 8088，并保住全部折外与回顾胜局。 [四晋级名次和首名并列回查](docs/ai_experiment_notes.md#四晋级名次和首名并列回查)

8101–8150 的独立对照中，四晋级名次和沿用原候选顺序，解出 36 局并补回 8122。现行两晋级和同分时读出优先均解出相同的 35 局。 [四晋级同分规则的独立 50 局](docs/ai_experiment_notes.md#四晋级同分规则的独立-50-局)

8151–8200 的复测中，三组解出相同的 37 局。两批合计，现行两晋级、四晋级原候选顺序、四晋级同分读出优先分别解出 72、73、72 局。唯一的胜负差异仍为 8122。 [四晋级同分规则的独立百局](docs/ai_experiment_notes.md#四晋级同分规则的独立百局)

桌面启动时传入同一份核验记录，即可在初始牌面选择「融合分流求解」或「两级筛选」。两种策略均在后台运行，可用「停止」取消。两级首步分支显示已分配预算，播放信息和保存的 trace 记录所选队列的累计上限。首步分支的胜局可以「跳到续搜起点」来到第 1 步。 [融合分流桌面验收](docs/ai_experiment_notes.md#融合分流的桌面入口) · [两级筛选桌面验收](docs/ai_experiment_notes.md#两档冻结估值的桌面入口)

可在桌面启动时加 `--opening-first-probe-readout` 试用已核验的首档成对评分。打开 `7297` 后，点「两级筛选（成对读出）」即可复现 95 步胜局。省略参数时，「两级筛选」使用冻结评分。 [成对读出桌面验收](docs/ai_experiment_notes.md#首档成对读出的桌面试用入口)

~~~powershell
python gui.py --seed 7297 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json --opening-first-probe-readout reports/matched_opening_pause_value_folds_4651_7200/verification.json
~~~

同一桌面会话中的两个融合按钮共用已加载的冻结模型。只有走到模型分支时才加载模型，每次进入分支都核对权重摘要，各次求解分别创建动作评分器。 [桌面模型加载与计时](docs/ai_experiment_notes.md#桌面会话复用冻结模型)

两种融合策略走原队列且用完 5,000 节点时，「默认续搜 10,000 节点」从暂停处继续到累计 10,000 节点。「低牌重搜 10,000 节点」从发牌起点搜索。若耗尽的是首步分支，两种重试均从发牌起点开始。 [桌面原队列重试验收](docs/ai_experiment_notes.md#桌面融合分流复用原队列重试)

「两级筛选」保有耗尽的 5,000 节点原始队列时，也会显示「原队列续搜 6,250 节点」。可先追加 1,250 节点，仍未解出时可沿同一队列继续至 10,000 节点。窗口显示累计上限和新增展开量，胜局从第 0 步回放。 [实际窗口验收](docs/ai_experiment_notes.md#原始队列续搜的桌面入口)

勾选「按进展自动续搜」再点「两级筛选」，即可按与终端相同的归堆信号自动续到 6,250 节点。该选项初始关闭。窗口会说明触发原因，或提示停在 5,000 节点。停下后仍可手动续搜。 [自动续搜的实际窗口验收](docs/ai_experiment_notes.md#原始队列条件续搜的桌面入口)

「两级筛选」耗尽已选首步分支的预算且保有队列时，会出现「续搜已选首步」。点击后可为该首步追加一次 1,250 节点并查看累计上限。用下面的 `6131` 可验证从累计 1,080 续到 2,330 节点，获胜 trace 保留发牌和所选首步。 [实际窗口验收](docs/ai_experiment_notes.md#从桌面续搜已选首步)

同一处也可选「拆分补搜 700/550」。先给原队列追加 700 节点，未解时给融合首步分配 550 节点。两个首步相同时，给原队列追加全部 1,250 节点。窗口显示各段预算，胜局从实际获胜的首步开始回放。点击停止或换牌可取消补搜。 [拆分补搜窗口验收](docs/ai_experiment_notes.md#固定拆分补搜的桌面入口)

在发牌起点，「模型补搜」可选「手动」「自动 700」或「自动 700/550」，初始为手动。选中「自动 700」再点「两级筛选」，模型分支耗尽时沿所选队列追加 700 节点，首步相同时追加全部 1,250 节点。「按进展自动续搜」可独立开启。用 seed `6828` 可体验模型分支自动补搜，用 `6696` 可体验原队列按进展续搜。 [桌面补搜模式验收](docs/ai_experiment_notes.md#所选队列-700-节点续搜的桌面入口)

~~~powershell
python gui.py --seed 6131 --fusion-tail-routed reports/opening_tail_window_holdout_4951_5000/verification.json
~~~

可用 `--foundation-routed` 从发牌试用冻结的归堆阈值规则。传入校准核验记录和对应的 `--model` checkpoint，搜索前会校验两者。首轮用 3,750 节点。未解出时，峰值达到 30 张便续搜原队列至总上限 5,000 节点，否则给模型选出的第二个对称不等价后继 1,250 节点。只有实际进入模型分支时才需要 [可选 PyTorch 依赖](requirements-ml.txt) 并加载模型权重。

~~~powershell
python autoplay.py --seed 3692 --foundation-routed reports/initial_fallback_foundation_calibration_3751_3850/verification.json --model reports/initial_fallback_ablation_123/original_no_value/policy.pt --save-trace traces/seed_003692_routed.json
python replay.py traces/seed_003692_routed.json --reproduce-search
~~~

`route` 显示实际分流，`peak_foundation_cards` 显示首轮展开牌面中的归堆峰值。胜局可用现有 trace 命令独立重跑。模型分支从首步后的牌面重跑，首轮胜局和原队列续搜从发牌重跑。 [终端验收发牌](docs/ai_experiment_notes.md#冻结阈值的终端入口)

采集替代求解轨迹时，可在 `autoplay.py` 或 `benchmark.py` 加上 `--search-priority buried-first`，把低牌压埋分数提前。生成的 trace 会记录该优先级，重跑求解时会使用同一设置。固定 50 局中的求解覆盖和新增牌面见 [排序对照](docs/ai_experiment_notes.md#低牌压埋优先的-50-局配对验证)。

桌面普通求解或走牌提示达到节点上限时，「默认续搜 10,000 节点」接着暂停队列继续，「低牌重搜 10,000 节点」从当前牌面重新搜索，优先考虑被压埋的低牌。状态栏会注明在续搜还是重搜，续搜显示累计上限。若一种重试仍未找到解，牌面不变时可以再试另一种。

某个排序用完 10,000 节点时，其按钮会显示「默认续搜 12,500 节点」或「低牌续搜 12,500 节点」。另一排序的按钮会显示它当前可用的搜索方式和上限。重试可用时，`Shift+F1` 对应默认排序按钮，`Ctrl+F1` 对应低牌压埋优先按钮。保存的解法 trace 会记录实际预算和排序。 [桌面重试预算验收](docs/ai_experiment_notes.md#桌面重试的预算和队列提示)

从中途存档恢复后，同样可以追加续搜。撤销和重做会清除刚才牌面的队列。桌面保存的解法 trace 包含存档里的已有动作，重新加载后可用「跳到续搜起点」回到搜索开始前的牌面。 [中途存档样例与核验命令](docs/ai_experiment_notes.md#从中途存档恢复追加续搜)

走牌提示达到预算上限且还有重试可用时，再按 `F1` 会重新显示重试提示，并保留当前搜索进度与可用重试。落子或换局后会按新牌面搜索。

在发牌 seed 3001–3075 上，换排序的 7,500 和 10,000 节点档分别解出 65 和 66 局。逐档的实际展开量和胜局差异见 [换排序重试的中间预算](docs/ai_experiment_notes.md#换排序重试的中间预算)。

节点上限按搜索保存的牌面条目计数，包含初始牌面。`explored_nodes` 也会计入预算触发后从队列取出即跳过展开的牌面。`expanded_nodes` 统计实际开始枚举动作的牌面，桌面求解状态和 `autoplay.py` 均会显示。

批量测试加 `benchmark.py --include-expanded-nodes`，可在文本或 CSV 末列查看逐局计数，摘要会给出平均展开量。加 `--progress` 可从标准错误流看逐局进度，标准输出可单独保存为 CSV。

`benchmark.py --seed-file benchmarks/paired_seeds.txt` 可复用固定发牌清单。每行一个 seed，允许空行与 `#` 注释，按文件顺序运行。

综合报告和实验可加 `--include-expanded-nodes`，在求解部分查看平均展开量。实验清单会记录该选项，整轮复现沿用原报告范围。

`report.py --progress` 会把逐局求解、基线策略游玩和所选模型游玩的进度输出到标准错误流，标准输出可以独立读取为 JSON。

`report.py --seed-file benchmarks/paired_seeds.txt` 可用与批量求解相同的发牌清单，求解和各策略游玩都按清单顺序运行。

运行 `experiment.py` 时也可加 `--progress`，从标准错误流查看求解、数据构建、训练、报告评估和写出清单的进度。标准输出保留实验摘要。

`experiment.py --seed-file benchmarks/paired_seeds.txt` 使用清单中的发牌顺序，也可用 `--seeds` 直接指定顺序。实验清单会嵌入实际使用的 seed，复现只需清单和其中引用的产物。

新保存的求解器 trace 会记录实际搜索模式，`replay.py` 会在验证结果旁显示它。

要用记录中的发牌 seed、预算和模式重新求解并比较动作序列，可运行：

~~~powershell
python replay.py traces/seed_000001.json --reproduce-search
~~~

`verified: True` 表示保存的动作可以回放到胜局。`same_path: True` 表示重新求解得到了相同动作序列。旧 trace 仍可用默认命令回放。

需要同时核对搜索计数时，给 `--reproduce-search` 加 `--check-search-counts`。命令会逐项显示记录值和重跑值，核对探索节点数、生成节点数及最大队列。动作和三项计数都一致时返回成功。缺少计数字段、计数格式无效或与重跑不符时返回退出码 `1`。同时指定 `--save-session` 时，核对通过后才写入存档。

~~~powershell
python replay.py reports/midgame_extended_retry/trace_004291.json --reproduce-search --check-search-counts
~~~

`benchmarks.verify_tracked_search_traces` 可以按指定 Git 提交逐份重跑归档中的搜索 trace，并生成带原始指纹、路径和计数结果的报告。 [批量核验结果与复跑命令](docs/ai_experiment_notes.md#批量复核-git-跟踪的搜索-trace)

损坏或格式不符的 trace 会在桌面版显示错误，并保留当前牌局。终端核验失败时返回退出码 `1`。

如果误用 `--resume` 打开解法 trace，程序会提示用 `replay.py` 回放，或在桌面选择「加载 trace」。如果把牌局存档传给 `replay.py`，程序会提示用 `main.py --resume` 或 `gui.py --resume` 继续游玩。

桌面选错「恢复牌局」或「加载 trace」时，会提示对应入口，并保留当前牌面和回合记录。

保存解法时，程序先在同目录写完临时文件，再替换目标。目标文件被占用导致保存失败时，原先的解法文件会保留。

若 trace 记录了 `search_start_step`，重跑时会先走完这段动作前缀，再从该牌面使用记录的节点上限、深度和排序继续搜索。完整回放仍从原发牌开始。

手动走牌或恢复存档后使用「求解播放」，找到解法即可保存包含已有操作和求解后续的完整 trace。`search_start_step` 按实际移动次数计数，批量归堆中的每次移动都计一步。

离线求解也能从同一存档继续，生成包含完整路径的 trace。`--save-trace` 须使用独立于 `--resume` 存档的文件，指向同一存档的链接也会被识别。

~~~powershell
python autoplay.py --resume game.json --max-nodes 5000 --collapse-symmetries --save-trace traces/resumed.json
python replay.py traces/resumed.json --reproduce-search
~~~

也可以把已验证解法中的任意一步导出为牌局。`--at-step 0` 保存原发牌，省略步号会保存完整路径。导出的每次移动可单独撤销。

~~~powershell
python replay.py traces/resumed.json --at-step 16 --save-session game-at-step-16.json
python main.py --resume game-at-step-16.json
~~~

桌面可以用 `python gui.py --trace traces/resumed.json --at-step 16` 直接打开并暂停在第 16 步，然后前进、后退或继续播放。

两个命令的 `--at-step` 均可使用 `search-start` 或 `before-intervention`。`search-start` 采用记录的续搜起点，普通解法从第 0 步开始。`before-intervention` 需要与路径相符的干预记录，定位到该动作之前。

~~~powershell
python gui.py --trace traces/resumed.json --at-step search-start
python replay.py traces/intervention.json --at-step before-intervention --save-session before-intervention.json
~~~

在固定的独立牌局上做配对评估，记录两种搜索的逐局结果和已验证胜局 trace：

~~~powershell
python compare_solver.py --output-dir reports/solver_paired
~~~

默认使用 `benchmarks/paired_seeds.txt`，每局预算为 5,000 节点、深度 200。每次运行使用新的输出目录，避免把上一轮的轨迹混入结果。

`comparison.json` 在完整写入后原子发布。已生成的胜局 trace 可独立回放。

`compare_solver_retries.py` 对照单次搜索与共享总节点上限的分阶段搜索。默认先搜索 5,000 节点，未解出时改用低牌压埋优先顺序再搜 5,000 节点。可加 `--model models/policy.pt`，同时评估从模型轨迹末尾回退四步的牌面续搜。报告保存动作、生成与实际展开节点数、搜索耗时及额外推理耗时。

~~~powershell
python compare_solver_retries.py --seed-start 901 --seed-count 50 --output-dir reports/solver_retries
~~~

可用 `--priority-retry-budgets 6000 7500 10000` 加入三个换排序预算档。额外档共用首轮，每档分别将其预算加在首轮上限之后。报告按档给出胜局、发牌 seed 和实际展开量。

较长的批量对照可加 `--progress`。每完成一个发牌的搜索，标准错误流会显示已完成数量和 seed。

跑多个换排序预算时，可以加 `--reuse-priority-search`，按预算从小到大延续同一次搜索。每档记录该档的动作和节点结果，耗时是换排序搜索累计运行到该档所用的时间。在独立 25 局上，复用队列减少了换排序阶段 74.5% 的实际展开，45 份胜局文件逐字节一致。

要复跑固定发牌，可使用 `--seed-file benchmarks/paired_seeds.txt` 代替 `--seed-start` 与 `--seed-count`。清单每行一个 seed，支持空行和 `#` 注释，报告按清单顺序记录。

添加 `--save-traces` 可将各求解阶段的胜局写到输出目录的 `traces/`，报告记录相对路径、大小和 SHA-256。模型回退续搜的胜局会包含走到起点的前缀，`replay.py --reproduce-search` 可从记录的续搜位置重跑。

整个输出目录可一起搬移，`verify_solver_retries.py` 会核对报告汇总、轨迹摘要、牌面回放和搜索设置。加 `--reproduce-search` 会精确比较各阶段的动作与节点计数。回退续搜使用归档中的前缀，重跑只需标准库。

要连同未获胜的阶段一起重跑，使用 `--reproduce-all-searches`。它会复核失败阶段的结束原因和节点计数，并列出未复现的发牌 seed 与阶段。未导出轨迹的旧报告也可使用该选项，从逐局记录里的搜索设置和动作复核已保存的字段。加 `--output` 可把核验模式、结果与来源报告摘要存成独立 JSON。

核验时可加 `--progress`，让标准错误流逐局显示完成数量，便于同时读取标准输出的 JSON。

~~~powershell
python compare_solver_retries.py --seed-start 3001 --seed-count 5 --priority-retry-budgets 6000 7500 10000 --save-traces --output-dir reports/solver_retry_archive
python verify_solver_retries.py --report reports/solver_retry_archive/comparison.json --reproduce-search
python verify_solver_retries.py --report reports/solver_retry_archive/comparison.json --reproduce-all-searches --output reports/solver_retry_archive/verification.json
~~~

要在同一批决策牌面比较两个等归堆的合法后继，可运行：

~~~powershell
python compare_successors.py --seed-start 751 --seed-count 50 --selection-seed 751800 --probe-max-nodes 500 2000 5000 --output-dir reports/successors_reproduced
~~~

各档预算使用同样的候选动作。报告记录起始发牌、到达决策牌面的动作前缀、两侧求解结果和可完整回放的续走路径。预算内未找到解的后继标为 `unknown`。

给 `compare_successors.py` 加上 `--model models/policy.pt` 可从模型未获胜的游玩轨迹取样，优先选临近结束的决策牌面。来源策略固定为 CPU 组合评分、零回退，可用 `--source-max-steps` 限制落子数。报告保留源轨迹和 checkpoint 的 SHA-256。

`--max-pairs` 设置单份报告的决策对数上限，默认为 50。采样在有候选的发牌之间轮换。固定模型、发牌范围和 `--selection-seed` 后，可提高 `--max-pairs`，继续检查同一批轨迹中更早的决策。

`build_successor_positives.py --report <对照报告> --max-nodes 5000 --output-dir <新目录>` 可把同一预算下只有备选动作找到解的决策导出为监督正例。可多次传入 `--report`，并以 `--known-dataset` 排除已知胜局动作。输出包含去重后的 `positives.jsonl` 和每条样本的完整胜局轨迹。

批量评估求解器并构建监督样本：

~~~powershell
python benchmark.py --seed-start 1 --seed-count 10 --max-nodes 5000 --max-depth 200 --save-solved-traces traces
python dataset_builder.py --trace-dir traces --output datasets/policy.jsonl
python policy_baseline.py --dataset datasets/policy.jsonl --policy heuristic
~~~

监督数据按胜局导出，负采样对比和离线基线逐行读取。监督与对比文件在整批完成后替换目标文件，方便使用同一路径重试。

`dataset_builder.py` 可重复传入 `--trace`，把不同目录下的轨迹合并到一个数据集。每条样本会保留轨迹摘要和已记录的搜索设置，同一发牌 seed 的不同路径也能区分。

核验监督或对比样本中的轨迹引用：

~~~powershell
python audit_dataset.py --dataset datasets/policy.jsonl --trace-dir traces
~~~

审计会回放给定的胜局轨迹，再逐行核对摘要、搜索设置、步号和所选动作。旧数据里缺少摘要的行计入 `untracked_rows`。同一批轨迹分散在多个目录时，可以重复传入 `--trace`。

加 `--verify-state` 可按步号重建动作前的牌面，并核对样本中的牌列、空当和归堆。牌面有差异的行计入 `state_mismatch`。

用同一牌局的多条胜局轨迹生成对比数据时，可在 `comparison_dataset_builder.py` 加上 `--exclude-known-winning-actions`，排除同一发牌 seed、同一牌面上已有胜局证据的候选动作。

`analyze_action_overlap.py --first <数据集 A> --second <数据集 B>` 可统计两组胜局的共享牌面、不同获胜动作，以及合并后默认启发式负采样产生的冲突。

`match_trace_datasets.py --primary <基准 JSONL> --alternative <替代 JSONL> --output-dir <新目录>` 生成逐发牌 seed 等量的两份监督数据和一份共用对比数据。输出的 `manifest.json` 记录逐 seed 行数、牌面覆盖、对比样本数和输出文件的 SHA-256。

当替代数据完全来自新增发牌 seed 时，可加 `--match-total-rows` 做覆盖对照。重复组用已有训练行补足相同样本量，新增组使用新牌局的训练行，两组共用来自已有牌局的对比样本。

`--match-progress-actions` 会按归堆张数、动作类型和搬牌张数逐条匹配新增发牌，每条既有记录最多抽取一次。清单保留按 `--selection-seed` 抽取的匹配关系和未能配平的记录。

用 `--common-comparison-input <原比较 JSONL>` 可以复用两组共用的一份比较数据。程序检查只在候选组出现的发牌和已知获胜动作，再按原字节保存该文件及其 SHA-256。

可在训练前核验配平清单里的单组输入。监督和公共比较的路径按清单所在目录定位，校验 SHA-256 和记录数。

~~~powershell
python matched_training_inputs.py --manifest reports/matched/manifest.json --arm candidate
~~~

`train_policy.py` 可以直接使用同一清单。它会在加载过程中核对两份输入的 SHA-256 和记录数，并在 checkpoint 中记录清单指纹及所选组。

~~~powershell
python train_policy.py --matched-manifest reports/matched/manifest.json --matched-arm candidate --comparison-loss-weight 0.1 --output models/matched_candidate.pt
~~~

等量构建后的训练参数和两组独立牌局结果见 [多轨迹训练对照](docs/ai_experiment_notes.md#差异更大的多轨迹训练)。

同一牌面有多个经回放验证的获胜动作时，可构建等量训练对照。

~~~powershell
python build_winning_action_sets.py --report reports/source/comparison.json --known-dataset datasets/policy.jsonl --comparison-dataset datasets/pairs.jsonl --output-dir reports/action_set_training
~~~

可多次传入 `--report`。输出的 `single_action.jsonl` 和 `multiple_actions.jsonl` 使用相同的牌面和参考动作，后者附有 `winning_alternatives` 和每条附加动作的胜局来源。在训练和离线评估中，选择其中任一已验证动作都计为正确。进度监督会继续使用参考动作。审计时用重复的 `--trace` 一并传入基础数据引用的轨迹和本次导出轨迹。

可用 `--reference shortest` 从每个牌面已保存的胜局证据中选择剩余步数最少的参考动作，并使用对应轨迹生成进度标签。剩余步数相同的动作按输入报告顺序选择。

`train_policy.py --winning-set-loss-weight 0.5` 在多动作行上让参考动作损失和获胜动作总概率损失各占一半。取值 `0` 时只使用参考动作损失，默认值 `1` 使用获胜动作总概率损失。单动作行始终使用参考动作损失。训练摘要和 checkpoint 记录所用权重。

训练和评估策略模型：

~~~powershell
python -m pip install -r requirements-ml.txt
python train_policy.py --dataset datasets/policy.jsonl --output models/policy.pt --epochs 3 --device cpu
python learned_policy_eval.py --model models/policy.pt --dataset datasets/policy.jsonl --device cpu
python learned_policy_eval.py --model models/policy.pt --seed-start 1 --seed-count 10 --device cpu
~~~

直接游玩评估可加 `--collapse-symmetries`，将只交换了列或空当的位置视为同一个已访问牌面。输出的 `visited_identity` 会记录所用方式。

直接游玩可用 `--max-backtracks 16` 做有限回退。评估器会用同一份合法动作列表评分和选步；遇到死路时，回到前一个牌面并按已有的候选动作排序继续尝试。已经撤回的落子仍计入 `--max-steps`，保存的胜局只包含可从初始牌面回放的动作。

在 `learned_policy_eval.py` 或 `compare_policy.py` 中使用 `--max-backtracks 32 --extend-backtracks 64 8`，可在遇到死路、用完初始 32 步回退且当前至少归堆 8 张时，把上限一次性提高到 64 步。游玩继续使用已经保存的牌面、候选动作和访问记录。报告和胜局 trace 的 `max_backtracks` 记录总上限，`backtrack_extension` 记录初始上限与归堆门槛。

`learned_policy_eval.py` 直接游玩默认用 `--scoring combined`，将模型评分与启发式调整相加。`--scoring model` 只使用模型分数，`--scoring heuristic` 只使用同一套启发式调整，可直接运行且无需提供 `--model`。用 `--format json` 可导出逐局结果。

独立游玩时，`policy_player.py` 和 `learned_policy_eval.py` 都支持 `--progress`，逐局在标准错误流显示已完成数量和 seed。游玩结果可从标准输出单独保存。

`policy_player.py` 和 `learned_policy_eval.py` 都可用 `--seed-file benchmarks/paired_seeds.txt` 按文件顺序游玩，便于与 benchmark、综合报告及实验对照。

用 `--save-won-traces <目录>` 保存的策略胜局会同时记录回退上限、实际回退数、落子上限、实际落子数和已访问牌面判定方式。`replay.py` 会显示这些信息。

用生成该胜局时的 checkpoint，可以按 trace 中的设置重新运行策略。

~~~powershell
python replay.py traces/seed_001504.json --reproduce-policy --model models/policy.pt
~~~

命令核对完整动作序列、实际落子和回退数。`same_path: True` 和 `same_policy_counts: True` 同时出现表示复现成功。纯启发式轨迹直接使用 `--reproduce-policy` 即可。重跑默认使用 CPU，也可用 `--device` 指定设备。

新保存的模型胜局会记录 `policy_play.checkpoint_sha256`，重跑会在加载模型前核对它。旧轨迹仍按记录的动作和计数核对结果。

同一条 `replay.py` 命令可同时使用 `--reproduce-policy` 和 `--save-session`。存档须使用独立于输入 trace 和模型 checkpoint 的路径。同一路径的不同写法，以及指向同一输入文件的链接，都会在写入前被拒绝。

首次分歧诊断可用 `--save-swapped-wins <新目录>` 把交换一步获得的胜局按 `control`、`candidate` 分目录保存。这类零回退 trace 还记录干预步号和走法，步号从 1 开始。用同一条 `replay.py --reproduce-policy` 命令和匹配的 checkpoint 可精确重跑。 [seed 117 示例](docs/ai_experiment_notes.md#导出并重现单步交换胜局)

对照两个 checkpoint 时，可以用相同的发牌、评分方式和回退预算运行配对评估。

~~~powershell
python compare_policy.py --control-model models/control.pt --candidate-model models/candidate.pt --seed-start 1351 --seed-count 50 --max-backtracks 32 --require-holdout --output-dir reports/policy_compare_1351_1400
~~~

也可用 `--seed-file <文件>` 按文件中的发牌顺序评估。`comparison.json` 记录两份模型的 SHA-256、设置、逐局结果和配对胜局数。模型和胜局轨迹有相对报告目录的引用，轨迹另外记录大小及 SHA-256。`--require-holdout` 要求两份 checkpoint 都记录监督训练、验证、对比和价值数据的发牌列表，任何列表与评估发牌重叠都会在开局前报错。使用旧 checkpoint 时，可以按需省略这个参数，报告仍会列出已知重叠和缺少的字段。

`compare_policy.py --progress` 在同一个发牌的两侧模型和全部指定回退档都跑完后，从标准错误流报告一条进度。

单预算报告和各回退预算报告在完整写入后原子发布。所有分档报告发布后才会写出多预算索引 `sweep.json`。已发布的分档报告可独立核验。

可用 `verify_policy_comparison.py` 核验新档案中的模型摘要、胜局文件和逐局回放。搬移时保留报告相对模型和轨迹的位置。这个命令使用标准库。

~~~powershell
python verify_policy_comparison.py --report reports/policy_compare/comparison.json
~~~

加 `--reproduce-wins` 会在核验后使用归档中的 checkpoint 重跑每份胜局，核对动作序列、落子数和回退数。重跑需要 PyTorch，默认使用 CPU。

使用 `--reproduce-all-games` 可按报告中保存的评分、访问牌面判定、步数和回退预算重跑双方的每局游玩。它核对胜负、结束原因、落子、回退、归堆和访问计数，并对胜局再核对完整动作。`game_reproduction` 给出重跑匹配数和逐局差异。

`paired_win_statistics` 记录发牌数、只有一方获胜的发牌数、候选减基线的胜率差和双侧精确 McNemar p 值。p 值以当前两份 checkpoint 在独立发牌上的配对为单位。跨训练种子或回退预算重复使用同一发牌时，应按原发牌追踪这些结果。 [McNemar 精确条件检验](https://link.springer.com/article/10.1186/1471-2288-13-91)

`summarize_policy_comparisons.py` 可重复传入 `--comparison` 来汇总基线和候选定义相同的多份报告。每组给出两方总胜局和以 `paired_observations` 为分母的胜率。`mean_deal_win_rate_difference` 先对每个发牌计算差异，再给各发牌等权计算平均值。

`sources` 中的 `report_size_bytes` 和 `report_sha256` 对应计算汇总时读取的来源报告原始字节。发布前会复查来源摘要，发现改动时返回退出码 `1` 并保留已有汇总。

用 `python summarize_policy_comparisons.py --verify-summary reports/policy_by_deal.json` 核对来源摘要并重新计算各组的逐发牌和总体结果。相对来源路径从工作目录解析，也可用 `--source-root <目录>` 指定当初的基准目录。加 `--verify-archives` 可同时检查模型和胜局轨迹。核验结果以 JSON 输出，旧汇总缺少来源摘要时会列出对应报告。

汇总带摘要的新档案时可加 `--verify-archives`，核验模型与胜局后才写入结果。输入核验失败时保留已有汇总文件。

配对汇总和核验记录须使用独立于扫描索引、来源报告、checkpoint 及胜局 trace 的输出路径。即使输出路径写法不同，命令也会在发布前拒绝指向同一输入文件的硬链接或符号链接。

用同一批发牌对照多个训练随机 seed 的完整示例见 [5.58 跨训练随机 seed 复核](docs/ai_experiment_notes.md#跨训练随机-seed-复核)。该例将 100 个不同发牌的 300 次配对汇总为逐发牌报告。

~~~powershell
python summarize_policy_comparisons.py --comparison reports/policy_compare_run_a/comparison.json --comparison reports/policy_compare_run_b/comparison.json --output reports/policy_by_deal.json
~~~

对于采用组合评分、实际坐标和零回退的归档，`python -B -m benchmarks.policy_first_divergence --report reports/policy_compare/comparison.json --all-deals` 可以重跑原始路径，并在双方首次选择不同时各交换一步。其后继续由各自模型选步，保留访问历史和原步数上限。用 `--seeds` 加发牌编号可只检查指定牌局。结果包含走法名次、完整路径和配对汇总。 [六份归档的诊断](docs/ai_experiment_notes.md#六份标准归档的单步交换复核)

取得首次分歧诊断汇总后，可用 `python -m benchmarks.policy_divergence_search` 对已归档的两个分歧后继分别续搜。`--group 123 51` 选择训练 seed 123、发牌从 51 开始的归档组。`--compare-total-budgets` 比较直接搜索与双分支平分。`--staged-against <固定总预算报告>` 使用同一批牌面复核两阶段方案。`--alternate-against <两阶段报告>` 在相同总预算下复用首轮设置，失败后从共同牌面以低牌压埋优先重搜。各模式保存可按记录起点精确重跑的胜局 trace。 [完整命令和换排序结果](docs/ai_experiment_notes.md#共同牌面的换排序对照)

多个归档组的换排序报告可交给 `python -m benchmarks.summarize_divergence_search` 汇总，得到各组的四种方案表现、直接搜索的配对差异，以及发牌和共同牌面的复用次数。 [六组对照和复现命令](docs/ai_experiment_notes.md#三对模型的固定总预算复核)

`python -m benchmarks.compare_heuristic_branches` 接收固定总预算报告，从同一批牌面用启发式选出对称不等价的后继，每支搜索 2,500 节点。报告给出与模型选步、直接搜索的逐条配对，并单列直接搜索失败后的补救覆盖。 [启发式对照和复现命令](docs/ai_experiment_notes.md#启发式双分支对照)

`python -m benchmarks.search_all_divergent_successors --comparison <启发式双分支报告> --output-dir <新目录>` 对其中直接搜索未解出的牌面逐一搜索合法后继。每条走法保留实际坐标及搜索结果，报告同时统计对称类和两种选步覆盖的可解分支。 [全后继结果](docs/ai_experiment_notes.md#直接搜索失败牌面的全后继复核)

`python -m benchmarks.rank_divergent_successors --successors <全后继报告> --output-dir <新目录>` 用原归档的固定 checkpoint 重新评分，核对发牌划分，并按已有的实际坐标后继结果比较仅模型评分、组合评分和纯启发式。 [评分结果与复现命令](docs/ai_experiment_notes.md#固定模型评分的双分支覆盖)

`python -m benchmarks.compare_initial_branches --archive <首次分歧汇总> --seed-start 3501 --seed-count 50 --output-dir <新目录>` 从初始牌面运行等预算的直接搜索和双分支搜索。报告同时提供全体发牌和直接搜索失败子集的逐局配对。 [50 局对照与复现命令](docs/ai_experiment_notes.md#新发牌的初始牌面双分支对照)

`python -m benchmarks.compare_staged_initial_branches --comparison <初始牌面报告> --output-dir <新目录>` 使用同一批发牌先直接搜索 2,500 节点，失败后给两个初始后继各 1,250 节点。报告逐局对照原 5,000 节点直接搜索的覆盖和实际展开。 [两阶段结果与复现命令](docs/ai_experiment_notes.md#初始牌面先直接搜索再开分支)

同一命令加 `--single-branch`，首轮改用 3,750 节点，失败后给一个初始后继 1,250 节点。报告分别计算只选第一名和只选第二名的覆盖与开销。 [单分支结果与复现命令](docs/ai_experiment_notes.md#初始牌面两阶段单分支对照)

同样的单分支设置已按发牌复核四批，共 200 局。第四批继续使用预先固定的启发式第二名和两组模型第二名，与 5,000 节点直接搜索逐局配对。 [第四批复核与四批汇总](docs/ai_experiment_notes.md#第四批新发牌复核)

`python -m benchmarks.search_all_initial_fallbacks` 对首轮未解出的发牌搜索所有合法首步，并按实际坐标保存胜局轨迹。报告给出每种固定选步的遗漏，以及同一对称类中胜负有差异的后继。 [全后继诊断与复现命令](docs/ai_experiment_notes.md#初始牌面首轮失败的全后继诊断)

选步训练可从隔离的发牌采集首步证据，构造每局等量的比较样本，再分别训练原比较数据与等量替换数据上的 v4 模型。模型清单记录 checkpoint 摘要、训练参数和为后续评估预留的发牌。 [四组配平训练与复现命令](docs/ai_experiment_notes.md#首步比较与价值损失的四组配平训练)

在新发牌 seed 4301–4350 的等预算对照中，价值损失权重为 0 和 0.1 的两个冻结模型均解出同一组 36 局，启发式第二名解出 37 局。 [独立对照与复跑命令](docs/ai_experiment_notes.md#价值损失首步选步的独立-50-局复核)

该批首轮未解出的 15 局共搜索 527 个合法首步，50 个获胜首步分布在 7 局。诊断保留每个实际坐标的搜索结果，并记录三种评分在对称去重前后的名次。 [全首步诊断与复跑命令](docs/ai_experiment_notes.md#价值损失独立批次的全首步诊断)

同一批后继中，冻结模型的状态价值输出把获胜坐标排在同局失败坐标之前的比例为 71.6%，动作组合评分为 35.5%。两种评分固定取去重后的第二名时，各补回 1 局。 [状态价值诊断与复跑命令](docs/ai_experiment_notes.md#后继状态价值与动作组合评分的对照)

在独立的 seed 4351–4400 上，后继状态价值取第一或第二个对称不等价后继均解出 38 局。直接搜索和动作组合评分第二名各解出 39 局，分别单独解出 4352 和 4357。 [后继状态价值的独立对照与复跑命令](docs/ai_experiment_notes.md#后继状态价值选步的独立-50-局复核)

同批首轮未解的 12 局共搜索 403 个合法首步。1,250 节点内的 14 个获胜首步集中在 3 局，两种评分均保留了这 3 局的获胜对称代表。 [全首步诊断与复跑命令](docs/ai_experiment_notes.md#后继状态价值独立批次的全首步诊断)

两批诊断的 64 个获胜首步至少需要 683 个保留节点。930 个合法首步各给 625 节点完整复查，均未解出。1,000 和 1,250 节点的单分支分别最多补回 4 局和 10 局。 [两批首步的最低获胜节点上限](docs/ai_experiment_notes.md#两批首步的最低获胜节点上限)

训练专用发牌的 414 个首步后继已转换为状态价值样本，直接监督实际落子后能否在 1,250 节点内解出。四个验证折按发牌隔离。 [固定预算的后继价值样本与构建命令](docs/ai_experiment_notes.md#固定预算的后继状态价值数据)

在这四个验证折上，只更新价值头的后继价值误差最低。同时更新共享编码器会改变动作评分，动作组合排序在 12 个留出发牌中有 1 局改选第二个代表。 [四折训练对照与复跑命令](docs/ai_experiment_notes.md#固定预算价值监督的四折训练对照)

在预留 seed 4401–4450 上，更新共享编码器后的后继价值第一名解出 38 局，原冻结模型的同名次解出 37 局，5,000 节点直接搜索解出 36 局。两份模型的动作组合评分第二名选步完全相同。 [冻结模型的 50 局对照与复跑命令](docs/ai_experiment_notes.md#固定预算价值训练后的独立-50-局对照)

在后续 seed 4451–4500 上，原样复用冻结权重。直接搜索解出 38 局，更新共享编码器后的后继价值第一、第二名各解出 36、37 局。两批合计，这三个方案各解出 74 局，补回的发牌各不相同。 [独立复核与两批配对汇总](docs/ai_experiment_notes.md#固定预算价值选步的第二批复核)

两批首轮未解的 28 局逐一搜索了 970 个合法首步，找出 7 局的 32 个获胜首步。固定选步方案漏过其中 3 局，直接搜索补回的另两局在 1,250 节点内没有获胜首步。 [两批全首步回查与复跑命令](docs/ai_experiment_notes.md#冻结价值模型两批发牌的全首步回查)

这 32 个获胜首步至少需要 962 个保留节点，两条直接搜索补回路径分别只需在首轮上限之外再保留 76 和 14 个节点。在已观察发牌上，先续搜 100 节点、未解再给后继价值第二名 1,150 节点，共解出 76/100 局。 [最低获胜预算与分配回查](docs/ai_experiment_notes.md#冻结价值选步的最低获胜预算与分配回查)

在独立 seed 4501–4550 上，100 节点原队列续搜未补回发牌。启发式第二名与后继价值第二名在两种分配下各自解出同一组 37 局和 34 局。 [短续搜分配的独立复核](docs/ai_experiment_notes.md#短续搜加单首步的独立-50-局对照)

在该批首轮未解的 16 局上逐一搜索 559 个首步，1,150 节点覆盖 6 局，1,250 节点覆盖 8 局。4536 沿原队列需要累计 4,147 节点，另有四个首步能在短分支预算内解出。 [两档预算的全首步回查](docs/ai_experiment_notes.md#短续搜批次的两档预算全首步回查)

在独立 seed 4551–4600 上，把动作组合与后继价值的对称类名次相加，再取第二类。两种代表选法均解出 36 局，三种单独选步各解出 34 局。 [对称类融合排序的独立对照](docs/ai_experiment_notes.md#融合对称类排名的独立-50-局对照)

原样复核 seed 4601–4650 时，两种融合方案均只解出首轮的 30 局。两批合计各解出 66 局，直接搜索解出 69 局，后继价值第二名解出 65 局。 [融合排序复核与 100 局配对](docs/ai_experiment_notes.md#融合对称类排名的第二批复核)

回查融合第二类出现并列的 14 局，按动作名次打破并列命中 4 局，按后继价值名次命中 3 局，两者合计覆盖 6 局。4638 的漏解来自选中的对称类。 [并列对称类和实际坐标回查](docs/ai_experiment_notes.md#融合第二类并列的坐标回查)

在预定 seed 4651–4700 上，融合第二类的三种并列规则均解出首轮的 39 局。直接搜索及三种单独排序各解出 40 局，后者各自通过不同首步补回同一局。 [三种融合并列规则的独立对照](docs/ai_experiment_notes.md#三种融合并列规则的独立-50-局对照)

回查该批首轮未解的 11 局，在 382 个合法首步中找到 2 局的 30 个胜步。4687 的融合第一类四个坐标均能解出，4693 需沿原队列续搜到累计 4,594 节点。 [融合并列对照的全首步回查](docs/ai_experiment_notes.md#融合并列对照的全首步回查)

在独立 seed 4701–4750 上，融合第一类和第二类各解出 37 局。第一类独有 4745，第二类独有 4742，第一类累计少展开 671 个节点。 [融合第一、第二类的独立对照](docs/ai_experiment_notes.md#融合第一与第二类的独立-50-局对照)

穷举该批首轮未解的 520 个合法首步，1,250 节点预算内有 3 局可补回。五种双分支分配最多补回 1 局，4742 和 4745 的对应融合分支分别需要 1,010 和 1,037 节点。 [全首步回查与双分支预算](docs/ai_experiment_notes.md#融合前两类的全首步回查与双分支预算)

在 4551–4750 的四批历史对照中，前两批选出固定融合第二类，解出 66/100 局。回顾后两批时，该方案解出 76/100 局，固定第一类和按后继价值名次选类各解出 77/100。 [融合前两类的单分支选类回查](docs/ai_experiment_notes.md#融合前两类的单分支选类回查)

在预留 seed 4751–4800 上，固定融合前两类、后继价值优先选类和三种独立排名均解出首轮的 38 局，直接搜索另解出 4772。 [单分支选类的独立验证](docs/ai_experiment_notes.md#单分支选类的独立-50-局验证)

回查这批首轮未解的 418 个合法首步，只有 4772 和 4783 存在 1,250 节点内的胜步。4772 的融合第一类有一个可解坐标，4783 的可解类排第九。 [选类验证批次的全首步回查](docs/ai_experiment_notes.md#选类验证批次的全首步回查)

在 4651–4800 的三批历史结果上，首轮末段归堆峰值规则配合融合第一类共解出 117/150 局，始终续搜和始终选融合第一类各解出 115 局。 [末段归堆与暂停队列的预算分流回查](docs/ai_experiment_notes.md#末段归堆与暂停队列的预算分流回查)

在预留 seed 4801–4850 上，末段归堆分流未触发续搜，四种两阶段方案均解出 35 局且独有 4809，直接搜索解出 35 局且独有 4848。 [末段分流与融合首步的独立验证](docs/ai_experiment_notes.md#末段分流与融合首步的独立-50-局验证)

回查该批首轮未解的 550 个合法首步，找到 3 局的 16 个可解首步。队列中近峰且可立即归堆的信号在回查中同时保住 4809 和 4848，解出 36/50 局。 [末段分流批次的全首步及队列回查](docs/ai_experiment_notes.md#末段分流批次的全首步及队列回查)

在预留 seed 4851–4900 上，近峰归堆信号新增四次续搜，四局均未解出。加入信号前后的分流均解出 36/50 局，直接搜索解出 38/50 局。 [近峰归堆信号的独立验证](docs/ai_experiment_notes.md#近峰归堆信号的独立-50-局验证)

穷举该批 561 个合法首步，找到 4 局的 49 个可解首步。它们与原队列补回的 4 局互不重叠，给出了改进选步和分流各自的空间。 [近峰归堆批次的全首步与续搜临界](docs/ai_experiment_notes.md#近峰归堆批次的全首步与续搜临界)

归堆峰值时间窗口的历史校准选出 2,500 次展开窗口。它在前 150 局解出 118 局，在后 100 局回顾中解出 73 局，两部分分别比 250 次窗口多解一局和两局。 [末段窗口的五批历史回查](docs/ai_experiment_notes.md#末段窗口的五批历史回查)

在独立 seed 4901–4950 上，2,500 和 250 次窗口解出相同的 36 局。扩窗改走原队列的七局均未解出，合计多展开 2,706 个节点。 [末段窗口的独立验证](docs/ai_experiment_notes.md#末段窗口的独立-50-局验证)

两批独立共 100 局中，2,500 次窗口解出 77 局，250 次窗口解出 76 局。按胜局数优先的约定，选定 2,500 作为融合分流窗口。 [末段窗口复核及百局配对](docs/ai_experiment_notes.md#末段窗口第二批复核与-100-局配对)

第二批首轮未解的 11 局中，穷举 381 个首步后找到 3 局的 20 个获胜坐标。两条原队列胜路与 4992 的固定融合首步若用统一追加额度拆分，合计至少需要 1,862 个节点。 [全首步与临界预算回查](docs/ai_experiment_notes.md#第二批末段窗口的全首步与临界预算回查)

在 350 局既有结果上回查给末段窗口增加归堆峰值门槛。前 150 局选出 14 张，后 200 局用该门槛解出 149 局，现行 2,500 次窗口解出 150 局。终端和桌面继续沿用现行窗口。 [归堆峰值门槛回查](docs/ai_experiment_notes.md#末段窗口叠加归堆峰值门槛的回查)

在 97 局首轮未解的旧发牌上比较追加 125 和 250 节点的探测。选出的 125 节点方案在后 200 局保留现行窗口的 150 个胜局，多展开 197 个节点。 [两档短探测回查](docs/ai_experiment_notes.md#融合分流的两档短探测回查)

14 张门槛加 250 节点探测在预留 seed 5001–5050 与现行窗口解出同一组 39 局，少展开 1,621 个节点。 [组合规则独立验证](docs/ai_experiment_notes.md#归堆门槛与短探测组合的独立-50-局验证)

同批 12 局首轮未解牌面共 416 个合法首步。1,000 和 1,250 节点各找到 15 和 32 个获胜坐标。5010 的固定融合首步至少需要 1,016 节点；同局有四个替代首步在 1,000 节点内解出。 [两档全首步与临界预算回查](docs/ai_experiment_notes.md#组合规则独立批次的两档全首步回查)

seed 4651–5050 中，109 局首轮未解发牌的 3,785 个合法首步已补齐两档结果，并将训练候选与回顾发牌分文件保存。 [数据清单与复跑命令](docs/ai_experiment_notes.md#全部合法首步的两档预算标签)

按发牌隔离的四折对照中，新价值评分在两档都追平冻结融合首步的获胜坐标数。固定后回顾时，1,000 节点评分用到短探测分支会漏掉 4992，1,250 节点评分解出 5 局，原冻结后继价值解出 6 局。现行选步继续采用冻结融合。 [两档价值评分的四折与回顾](docs/ai_experiment_notes.md#两档预算后继价值的发牌四折验证)

两批独立发牌 seed 5001–5100 中，现行窗口解出 78 局，14 张门槛加短探测解出 75 局。回查三局差异发现，固定融合首步分别需要 1,157 和 1,230 节点，另一局须沿原队列续搜至累计 4,706。 [独立百局配对](docs/ai_experiment_notes.md#组合分流的第二批独立验证与百局配对) · [全首步与临界预算](docs/ai_experiment_notes.md#第二批组合分流的两档全首步与临界预算)

在预留 seed 5101–5150 的 11 局原队列预算耗尽发牌中，1,250 节点融合首步重试没有补胜，10,000 节点默认重搜补回 3 局。离线复用原队列保留相同结果，少重复展开 42,749 个节点。 [原队列失败后的重试对照](docs/ai_experiment_notes.md#融合分流原队列未解后的手动重试对照)

在独立 seed 5151–5200 中，默认重试复用原队列少重复展开 36,475 个节点。仍未解的牌局中，默认续至 12,500 与低牌压埋优先重搜各有独有胜局。 [独立重试对照](docs/ai_experiment_notes.md#原队列续搜与换排序的独立-50-局对照)

六种重试顺序在两批旧发牌中各自解出同一组胜局。第一批直接换排序最省展开，第二批先续到 10,250 最省。在独立 seed 5201–5250 上，三种预先固定的顺序都补回同样两局，达到 38/50，直接换排序最省展开。桌面保留玩家手动顺序。 [短续搜与换排序校准](docs/ai_experiment_notes.md#短续搜与换排序的顺序校准) · [独立验证](docs/ai_experiment_notes.md#三种重试顺序的独立-50-局验证)

在预留 seed 5251–5300 上，融合分流和前三档重试共解出 39 局。最后将低牌压埋优先的暂停队列从 10,000 续到 12,500，三个触发牌局共追加展开 7,313 个节点，胜局仍为 39 局。 [最后一档重试的独立验证](docs/ai_experiment_notes.md#低牌队列追加一档的独立-50-局验证)

回查该批最终未解的 11 局，在 379 个合法首步中找到了 5265、5268 的 7 个获胜坐标。两局最靠前的获胜融合代表分别排第 11 和第 5。 [未解牌局的首步回查](docs/ai_experiment_notes.md#两种队列重试后未解牌局的全首步回查)

同样用 1,250 节点，在新发牌 seed 5301–5350 上比较单首步和最多八个候选的短探测。两种方案解出相同的 36 局。在触发首步分支的九局中，短探测共少展开 2,220 个节点。 [首步短探测的独立对照](docs/ai_experiment_notes.md#八候选短探测的独立-50-局对照)

对已归档的 71 局首轮失利牌局，八候选在剩余预算内覆盖 7 局。按暂停牌面的冻结状态价值选队列解出 2 局，按归堆峰值解出 1 局，按原后继价值名次未解出。 [三种续搜选择的回顾](docs/ai_experiment_notes.md#八候选探测后的三种续搜选择)

在预留 seed 5351–5400 上，暂停牌面估值、归堆峰值和现行融合首步解出相同的 40 局。三局触发首步分支，名单内的 24 个坐标在累计 900 节点内均未解出。 [暂停牌面估值的独立验证](docs/ai_experiment_notes.md#暂停牌面状态价值的独立-50-局对照)

回查最近两批触发首步分支的 12 局，逐个试搜 415 个合法首步。900 节点档均未解，1,250 节点档在 5309 和 5340 各找到一个胜步，两步都在八候选名单内。 [两档预算的全首步回查](docs/ai_experiment_notes.md#八候选两批独立对照的全首步回查)

在预留 seed 5401–5450 上，每条先探测 20 或 50 节点与现行融合首步均解出相同的 39 局。单列回看中，20 节点探测后续搜解出了 5340。 [两档短探测的独立对照](docs/ai_experiment_notes.md#每条探测-20-与-50-节点的独立对照)

原样复测另外两个 50 局批次后，150 局中 20 节点探测解出 123 局，50 节点探测与现行融合首步各解出 122 局。20 节点方案独有 5528，5458 的可解候选仍未被选中。 [两次复测与 150 局汇总](docs/ai_experiment_notes.md#两档短探测的两次复测与-150-局汇总)

预留 seed 5551–5600 上，先探测八条至 20 节点、再续两条至 50 节点，与三条基线解出相同的 36 局。历史回顾实跑解出 5458 和 5528。 [两级短探测的独立对照](docs/ai_experiment_notes.md#两级短探测的独立-50-局对照)

暂停牌面监督数据记录 872 条候选队列在 20、50 节点时的牌面，各自匹配同队列续至 1,080 节点的胜负。训练候选 38 局、回顾 71 局按发牌分开。 [暂停牌面的预算监督标签](docs/ai_experiment_notes.md#暂停牌面的-1080-节点监督标签)

按发牌四折比较二分类和同局成对排序后，冻结成对排序训练的两档线性输出。71 局回顾中，学习输出把首档前两名覆盖从 5 局提高到 8 局，实际续搜解出 2 局，原冻结估值解出 3 局。 [暂停价值的四折和回顾](docs/ai_experiment_notes.md#暂停价值输出的四折验证与回顾)

预留 seed 5601–5650 的四种估值搭配中，20 节点档用学习价值的两组均补回 5616，整批解出 37 局。只替换 50 节点档、两档冻结与现行融合首步均解出 36 局。 [四种估值搭配的独立实跑](docs/ai_experiment_notes.md#两档暂停价值搭配的独立-50-局对照)

原样复测 seed 5651–5700 后，100 局中仅 20 节点档用学习价值的方案解出 77 局，两档冻结解出 76 局，现行融合首步解出 75 局。学习首档独有的收益是补回 5616。 [冻结权重复测与百局汇总](docs/ai_experiment_notes.md#两档暂停估值复测与百局汇总)

同一百局的六轮配对实测中，学习首档相对现行融合首步的 CPU 时间中位增量为 0.172 秒，墙钟时间中位增量为 0.144 秒。1,800 次搜索的走法和展开量均匹配归档。 [暂停价值计时与复现命令](docs/ai_experiment_notes.md#暂停价值方案的百局端到端计时)

预留 seed 5701–5750 上，两档冻结解出 39 局，现行融合首步与学习首档各解出 38 局。累计 150 局，两种两级方案各解出 115 局，比现行融合首步多两局。两档冻结比学习首档合计少展开 508 个节点。 [三方案独立复核](docs/ai_experiment_notes.md#两级筛选的第三批独立对照)

`python -m benchmarks.compare_initial_fallback_ranks` 用两份冻结的原比较模型，在新发牌上对照第二名和第三名。两个名次均采用 3,750＋1,250 节点预算，并与 5,000 节点直接搜索及启发式第二名配对。 [第三名后继的新发牌验证](docs/ai_experiment_notes.md#第三名后继的新发牌验证)

追加预算实验比较原队列续搜、低牌压埋优先重搜和单分支搜索。归堆达到 30 张时续搜的规则已在预留 50 局上独立核验，该批未触发续搜。 [追加预算对照](docs/ai_experiment_notes.md#首轮失败后追加预算的三种用法) · [归堆阈值验证](docs/ai_experiment_notes.md#冻结归堆阈值的独立-50-局验证)

在两批独立发牌 seed 3851–3950 上，同为 5,000 节点总上限，直接搜索与冻结规则各解出 69 局，启发式两阶段解出 72 局。冻结规则在其中 1 局触发续搜。 [三种方案的 100 局配对对照](docs/ai_experiment_notes.md#三种固定预算方案的-100-局配对对照)

在其中 31 个模型分流发牌上，加入价值监督后有 5 局改选首步。两份冻结模型均补回 seed 3889，完整 100 局的胜局发牌相同。 [模型分支的价值监督对照](docs/ai_experiment_notes.md#冻结分流中的价值监督对照)

对两个模型均未补回的 30 局逐一搜索合法首步。在相同分支预算下，12 局共有 77 个首步能解出，固定启发式第二名补回了其中 3 局。 [合法首步与排序名次](docs/ai_experiment_notes.md#两份冻结模型共同漏过的合法首步)

对新发牌 seed 3951–4000 比较两份模型固定第二名和第七名。四个模型方案和启发式两阶段解出同样的 41 局，直接搜索另解出 3957。 [新发牌的第二名与第七名对照](docs/ai_experiment_notes.md#第二名与第七名的独立-50-局对照)

在已验收的 150 局上重分配追加预算。先续搜 250 或 500 节点的两种安排分别解出 109 和 110 局，启发式两阶段解出 113 局。两种安排均未补回 3957。 [原队列续搜与启发式分支的预算对照](docs/ai_experiment_notes.md#原队列续搜与启发式分支的预算分配)

对其中五个追加阶段胜局逐档复核保留节点上限。3957 沿原队列首次解出需要累计保留 4,482 个节点，四条获胜的启发式分支均需要超过 1,000 个保留节点。 [七条获胜路径的最低节点上限](docs/ai_experiment_notes.md#追加阶段的最低保留节点上限)

在新发牌 seed 4001–4050 上，首轮 3,500 加分支 1,500 解出 35 局，标准启发式分配解出 36 局，直接搜索解出 37 局。 [更早切换分支的独立 50 局对照](docs/ai_experiment_notes.md#更早切换分支的独立-50-局对照)

已验收的 200 局中，56 次同预算换成低牌压埋优先重搜均未解出。合计直接搜索解出 148 局，标准启发式两阶段解出 149 局。 [固定预算换排序重搜对照](docs/ai_experiment_notes.md#固定预算换排序重搜的-200-局对照)

这 56 局的首轮回放显示，2 个续搜独有胜局均在最后 250 次展开刷新归堆峰值，3 个启发式分支独有胜局均未刷新。 [首轮进展与追加路径](docs/ai_experiment_notes.md#首轮末段归堆进展与追加路径)

在两批独立发牌 seed 4051–4150 上，末段刷新峰值才续搜的固定规则解出 68 局，默认排序直接搜索解出 70 局，标准启发式两阶段解出 65 局。 [末段归堆进展的百局验证](docs/ai_experiment_notes.md#末段归堆进展分流的第二批与百局汇总)

同一批 100 局可重跑三种入口的配对计时，查看整批和逐局耗时。 [百局计时结果与复现命令](docs/ai_experiment_notes.md#三种发牌求解的百局计时)

后续 50 个独立发牌中，末段分流解出 34 局。对剩余 16 局，默认排序全额重试补回 9 局，低牌压埋优先全额重试补回 3 局，固定双排序分配补回 6 局。 [独立重试对照](docs/ai_experiment_notes.md#在新发牌上复核双排序重试)

默认排序和低牌压埋优先都按牌列计算并缓存同一套评分。每次新搜索创建自己的缓存，续搜沿用原缓存。可在两批共 48 个未解发牌上复跑全额重试的性能分析和配对计时。 [牌列评分缓存的验收与复现](docs/ai_experiment_notes.md#两种重试的牌列评分缓存)

另在 20 局默认 10,000 节点仍未解的牌局上，换排序时试验共享列评分缓存。未命中减半，六轮重搜的经过时间中位数从 8.96 秒变为 9.05 秒。现行求解继续使用各自的缓存。 [换排序缓存计时](docs/ai_experiment_notes.md#换排序的列评分缓存配对计时)

求解器按成功执行的动作更新牌面键，标准搜索复用已校验的动作，枚举列尾牌组时逐张检查新增的相邻牌。基于同一批 48 局的对照逐局校验完整走法和节点计数。 [增量牌面键](docs/ai_experiment_notes.md#按动作更新单步牌面键) [移动校验复用](docs/ai_experiment_notes.md#复用标准求解已校验的动作) [列尾牌组计时与复现](docs/ai_experiment_notes.md#逐张检查列尾可移动牌组)

在独立的 50 局发牌上，三项优化共减少 29.11% 的本机整批 CPU 时间，400 次搜索的完整结果均一致。用 `benchmarks.measure_retry_scoring` 的 `--seed-start` 和 `--seed-count` 可复跑这一对照。 [50 局明细与复现命令](docs/ai_experiment_notes.md#三次搜索优化的独立-50-局对照)

在随后 50 局的实验中，当前版从 10,000 节点增至 12,500 节点，任一排序能解出的发牌从 45 局增至 46 局。12,500 节点的整批 CPU 时间仍比旧版 10,000 节点少 15.57%。 [追加预算明细与复现命令](docs/ai_experiment_notes.md#在独立-50-局比较-10000-与-12500-节点)

Git 检出 `reports/` 中已跟踪的 JSON 时保留原始字节。旧归档中按 CRLF 记录的轨迹固定按 CRLF 检出，核验仍使用文件的实际字节数与 SHA-256。

`initial_branch_search.solve_foundation_routed_initial` 可运行冻结的两阶段规则。首轮同时采集归堆峰值和保留续搜队列，随后只执行选中的追加路径。调用方传入合法动作评分器。 [单路径执行验收](docs/ai_experiment_notes.md#冻结阈值的单路径执行)

`python -m benchmarks.time_initial_branch_search --confirmation <三批汇总> --output-dir <新目录>` 在同一批发牌上重跑四种主方案，轮换计时顺序，并校验每次搜索的走法和节点计数。 [CPU 计时结果与复现命令](docs/ai_experiment_notes.md#三批发牌的-cpu-计时)

用 `--backtrack-budgets 0 16 32 64` 可同时比较多档严格递增的固定回退上限。`sweep.json` 列出各档摘要和报告路径，每档的 `backtracks_<上限>/comparison.json` 和胜局 trace 沿用单档格式。选择性回退用 `--max-backtracks` 配合 `--extend-backtracks` 单独运行。

核验整个回退扫描时，使用 `verify_policy_comparison.py --sweep <sweep.json>`。命令会核对各档报告的设置、发牌、模型和摘要，并逐档给出文件与回放结果。可选择 `--reproduce-wins` 或 `--reproduce-all-games`。

单报告和扫描索引核验都可加 `--output <记录.json>`。记录含来源和已读分档报告的字节数与 SHA-256、核验模式、重跑请求的设备及完整结果。发现归档不一致时也会写下具体问题，并返回退出码 `1`。

加 `--progress` 可从标准错误流查看核验发牌数、模型重跑进度及当前回退预算。标准输出的 JSON 和 `--output` 记录可单独读取。

要分析模型在死路附近的选择，可采集未获胜牌局末尾的候选分数、牌面和结构诊断。`--window-size` 指定每局最多保留的记录数。

~~~powershell
python failure_dataset_builder.py --model models/policy.pt --seed-start 2251 --seed-count 3 --device cpu --window-size 12 --output reports/failure_windows.jsonl --manifest reports/failure_windows_manifest.json
python failure_report.py --failure-manifest reports/failure_windows_manifest.json --format json
python loop_comparison_dataset_builder.py --failure-manifest reports/failure_windows_manifest.json --output reports/loop_comparisons.jsonl
python degradation_comparison_dataset_builder.py --failure-manifest reports/failure_windows_manifest.json --output reports/degradation_comparisons.jsonl
~~~

失败窗口逐局写入，报告和对比逐行读取窗口。采集和对比生成各自在成功后替换目标文件。循环对比使用实际选中并走到新牌面的动作，以及此前因后继已访问而跳过的候选动作。用旧版采集的失败窗口生成对比时，请先按原牌局和模型重新采集查重证据。报告的 `rows_without_evidence` 会统计缺少该字段的输入行。

可选的 `--manifest` 会写出模型和窗口数据的 SHA-256、发牌 seed 顺序、运行参数和采集计数。引用路径相对于清单所在目录，Windows 跨盘符的引用使用绝对路径。

失败报告和两个对比生成工具都可用 `--failure-manifest` 边读边校验原始窗口的 SHA-256，匹配后才输出结果。也可用 `--failure-dataset` 直接读取 JSONL。

可以根据清单重新采集窗口。程序校验 checkpoint，并在新的窗口 SHA-256 和采集计数都匹配后替换输出。checkpoint 移动后可用 `--model` 指定新位置。

~~~powershell
python reproduce_failure_dataset.py --manifest reports/failure_windows_manifest.json --output reports/reproduced_failure_windows.jsonl
~~~

`report.py` 和 `experiment.py` 的模型游玩部分支持 `--model-max-steps`、`--model-max-backtracks` 和 `--model-collapse-symmetries`。两者也可用 `--model-max-backtracks 32 --model-extend-backtracks 64 8` 启用选择性回退。文本和 JSON 报告记录预算、启用时的延长条件、实际回退总数和已访问牌面判定方式。`experiment.py` 也会把对应的运行参数保存到 manifest。求解器的牌面判定由 `--collapse-symmetries` 控制。

新的实验清单记录监督、辅助输入、checkpoint、报告和轨迹的大小及 SHA-256。核验命令按清单目录解析这些文件，并列出内容变化或缺失的项目。

`runtime` 记录当次运行的 Python、操作系统和架构、实际设备，以及 PyTorch 版本、线程数和 CUDA 构建版本。

启动实验前会检查附加比较、价值输入和验证列表。附加输入可位于输出目录，只要本次生成的文件路径与它们不同。报告和 checkpoint 各自在写完后替换目标。

~~~powershell
python experiment_manifest.py --manifest reports/my_experiment/manifest.json
~~~

在同一命令上加 `--reproduce-search`，核验文件后会按记录设置重跑清单里的全部求解轨迹。结果列出逐条路径是否相同，任一条未能重现时返回退出码 `1`。

加 `--progress` 可在标准错误流看到开始核验及逐条重跑进度，标准输出仍可直接读取为 JSON。

加 `--arguments-for <新输出目录>` 可查看重建实验所需的 `experiment_arguments` 参数数组。附加比较、价值数据和验证发牌列表通过清单中的文件引用定位。实验内生成的比较由重跑重新构建。

固定发牌实验的参数数组包含按顺序展开的 `--seeds`。以连续范围启动的实验仍用 `--seed-start` 和 `--seed-count` 重建。

也可以重新运行整个实验并对比产物。复现目录由命令新建，`reproduction.json` 记录数据和轨迹摘要、模型权重以及报告的比对结果。报告比对略过用时和模型路径。

复现报告还会列出两次运行的环境差异。旧清单缺少环境记录时，`runtime.differences` 为 `null`。环境差异供诊断，是否匹配由产物检查决定。

清单记录了 PyTorch 线程数时，可加 `--match-torch-threads`，在复现期间采用该线程数。复现退出后会恢复调用进程原先的线程设置。

~~~powershell
python reproduce_experiment.py --manifest reports/my_experiment/manifest.json --output-dir reports/my_experiment_reproduced
~~~

复现时加 `--progress`，可从标准错误流查看原产物核验、重跑、重建产物核验及比对进度。标准输出可直接读取为 JSON。

`train_policy.py` 和 `experiment.py` 支持可选的 comparison 和 value JSONL。训练默认按发牌 seed 留出验证集，该批 seed 的辅助样本也会被排除。只有一个发牌 seed 时，请使用 `--validation-split 0`。固定牌局对照与复现参数见 [AI 实验记录](docs/ai_experiment_notes.md)。

`train_policy.py` 与 `experiment.py` 都支持 `--validation-seed-file <文件>`，每行写一个 seed，支持 `#` 注释。配对训练可使用同一文件，验证发牌的监督、比较和价值记录都会从训练中排除。

提供价值数据且存在留出状态时，训练会记录 `value_validation`，包括唯一状态数、模型误差、训练标签均值和归堆张数线性基线的误差。误差用 RMSE 表示，基线只使用价值训练数据拟合。结果保存在训练摘要、checkpoint 和实验 manifest 中。

## 代码入口

| 范围 | 主要文件 |
| --- | --- |
| 规则与交互 | game_model.py、main.py、gui.py |
| 搜索与回放 | solver.py、autoplay.py、trace_io.py、replay.py、benchmark.py、compare_solver_retries.py、compare_successors.py |
| 监督数据与基线 | dataset_builder.py、comparison_dataset_builder.py、policy_baseline.py、policy_player.py |
| 模型与实验 | policy_features.py、learned_policy.py、train_policy.py、learned_policy_eval.py、compare_policy.py、experiment.py、report.py |
| 搜索观察与标签 | solver_observer.py、solver_preference_pipeline.py、solver_outcome_label_builder.py、solver_value_dataset_builder.py 及对应转换和报告工具 |
| 测试 | tests/，使用标准库 unittest |

模型只在当前合法动作中选择，实际移动仍由 FreeCellGame.apply_move() 执行。求解器有节点与深度上限，不能保证每局解出。

`experiments/`、`reports/`、`models/`、`traces/`、`datasets/` 和生成的 JSONL 等文件已被 Git 忽略。它们可能存在于本机，但不会随仓库推送；接手者需要按交接文档重新生成所需实验数据。当前未接入强化学习、自对弈或 GUI 模型播放。
