# gui.py
import argparse
import random
import sys
import threading
import tkinter as tk
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue

from artifact_integrity import atomic_output, same_file_path
from console_io import configure_console_encoding
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing, load_opening_first_probe_readout
from game_model import FreeCellGame, Card, Move, MoveType
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TOP_PENDING, FoundationRoutedResult, OpeningBranchResult, solve_staged_initial,
    solve_tail_progress_initial,
)
from opening_retry import (
    EXTENDED_INITIAL_QUEUE_NODES, RESTART_FUSION, RESUME_SELECTED, SPLIT_RETRY_SHARES, OriginalQueueProgress,
    original_queue_progress, resume_selected_opening_retry, split_opening_retry,
)
from session_io import SESSION_FORMAT, Turn, load_session, save_session, session_moves
from solver import (
    BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_EXTENDED_MAX_NODES, INTERACTIVE_RETRY_MAX_NODES,
    INTERACTIVE_SOLVE_MAX_DEPTH, INTERACTIVE_SOLVE_MAX_NODES, SolveResult, solve,
    solve_with_continuation,
)
from tkinter import filedialog, messagebox, simpledialog
from trace_io import (
    TRACE_STEP_METAVAR, moves_from_trace, parse_trace, parse_trace_step, resolve_trace_step, save_trace,
    trace_policy_intervention, trace_search_start_step, verify_trace,
)


CARD_WIDTH = 60
CARD_HEIGHT = 80
CANVAS_WIDTH = 1000
CANVAS_HEIGHT = 600
SPACING_X = 80
SPACING_Y = 27
BOARD_LEFT = 20
HOME_LEFT = 400
SLOT_TOP = 20
START_Y = 100
BOARD_PADDING = 12
BG_COLOR = "#357960"
SELECTION_OUTLINE = "#c5ef9b"
GUI_SOLVE_MAX_NODES = INTERACTIVE_SOLVE_MAX_NODES
GUI_RETRY_MAX_NODES = INTERACTIVE_RETRY_MAX_NODES
GUI_EXTENDED_MAX_NODES = INTERACTIVE_EXTENDED_MAX_NODES
GUI_ALTERNATE_RETRY_PRIORITY = BURIED_FIRST_SEARCH_PRIORITY
GUI_RETRY_PRIORITIES = (DEFAULT_SEARCH_PRIORITY, GUI_ALTERNATE_RETRY_PRIORITY)
GUI_SOLVE_MAX_DEPTH = INTERACTIVE_SOLVE_MAX_DEPTH
GUI_COLLAPSE_SYMMETRIES = True
SOLVE_POLL_INTERVAL_MS = 25
PLAYBACK_INTERVAL_MS = 200
DRAG_SCROLL_MARGIN = 28
DRAG_SCROLL_INTERVAL_MS = 80
DRAG_DISTANCE = 4
FUSION_SOLVE_LABELS = {"fusion_tail": "融合分流求解", "fusion_two_stage": "两级筛选"}
PAIRWISE_TWO_STAGE_LABEL = "两级筛选（成对读出）"
SELECTED_OPENING_RETRY_LABEL = "续搜已选首步"
SPLIT_RETRY_LABEL = f"拆分补搜 {SPLIT_RETRY_SHARES[0]}/{SPLIT_RETRY_SHARES[1]}"
ORIGINAL_QUEUE_RETRY_LABEL = f"原队列续搜 {EXTENDED_INITIAL_QUEUE_NODES:,} 节点"
ORIGINAL_QUEUE_AUTO_LABEL = "按进展自动续搜"
MANUAL_OPENING_MODE = "手动"
SHORT_OPENING_MODE = f"自动 {SPLIT_RETRY_SHARES[0]}"
SPLIT_OPENING_MODE = f"自动 {SPLIT_RETRY_SHARES[0]}/{SPLIT_RETRY_SHARES[1]}"
OPENING_RETRY_LABELS = {SHORT_OPENING_MODE: f"所选队列补搜 {SPLIT_RETRY_SHARES[0]}", SPLIT_OPENING_MODE: SPLIT_RETRY_LABEL}
OPENING_RETRY_STAGES = {RESUME_SELECTED: "已选续搜", RESTART_FUSION: "融合重搜"}


@dataclass(frozen=True)
class SelectedOpeningRetry:
    seed: int
    state_key: tuple
    branch: OpeningBranchResult
    other_expanded: int

    @property
    def move(self):
        return self.branch.opening_move

    @property
    def continuation(self):
        return self.branch.continuation

    @property
    def max_nodes(self):
        return self.branch.selected_limit + FALLBACK_NODES


@dataclass(frozen=True)
class OpeningRetryProgress:
    method: str
    limit: int
    additional: int


@dataclass(frozen=True)
class OriginalQueueRetry:
    seed: int
    state_key: tuple
    routed: FoundationRoutedResult


@dataclass(frozen=True)
class RoutedOriginalQueueProgress:
    routed: FoundationRoutedResult
    progress: OriginalQueueProgress


@dataclass(frozen=True)
class PlayableTrace:
    source: Path
    contents: bytes
    seed: int
    moves: list[Move]
    search_start_step: int
    intervention_step: int | None
    details: str


def load_playable_trace(path) -> PlayableTrace:
    source = Path(path).absolute()
    contents = source.read_bytes()
    trace = parse_trace(contents.decode("utf-8"))
    if trace.get("format") == SESSION_FORMAT:
        raise ValueError("这是牌局存档。请使用「恢复牌局」，或用 gui.py --resume 打开。")
    if not verify_trace(trace):
        raise ValueError("trace 验证失败")
    moves = moves_from_trace(trace)
    try:
        intervention = trace_policy_intervention(trace)
    except ValueError:
        intervention = None
    intervention_step = intervention[0] if intervention is not None else None
    if "policy_play" in trace:
        details = format_trace_policy_details(trace["policy_play"], intervention_step)
    else:
        details = format_trace_search_details(trace)
    return PlayableTrace(
        source, contents, trace["seed"], moves, trace_search_start_step(trace, len(moves)), intervention_step, details,
    )


def format_trace_search_details(trace):
    details = []
    max_nodes, max_depth = trace.get("max_nodes"), trace.get("max_depth")
    has_nodes = type(max_nodes) is int and max_nodes > 0
    has_depth = type(max_depth) is int and max_depth >= 0
    if has_nodes:
        details.append(f"上限 {max_nodes:,} 节点")
    if has_depth:
        details.append(f"深度 {max_depth}")

    priority = trace.get("search_priority")
    if "search_priority" not in trace and has_nodes and has_depth and type(trace.get("collapse_symmetries")) is bool:
        priority = DEFAULT_SEARCH_PRIORITY
    if priority == DEFAULT_SEARCH_PRIORITY:
        details.append("默认排序")
    elif priority == BURIED_FIRST_SEARCH_PRIORITY:
        details.append("低牌压埋优先")
    return "解法搜索 · " + " · ".join(details) if details else "解法未记录搜索参数"


def format_trace_policy_details(play, intervention_step):
    if not isinstance(play, dict):
        return "策略解法未记录游玩参数"
    details = []
    max_steps, max_backtracks = play.get("max_steps"), play.get("max_backtracks")
    has_step_limit = type(max_steps) is int and max_steps >= 0
    has_backtrack_limit = type(max_backtracks) is int and max_backtracks >= 0
    if has_step_limit:
        details.append(f"上限 {max_steps:,} 步")
    if has_backtrack_limit:
        backtrack_details = f"回退上限 {max_backtracks:,} 步"
        extension = play.get("backtrack_extension")
        if isinstance(extension, dict):
            initial = extension.get("initial_max_backtracks")
            threshold = extension.get("min_home_cards")
            if type(initial) is int and 0 <= initial < max_backtracks and type(threshold) is int and 0 <= threshold <= 52:
                backtrack_details = f"回退上限 {initial:,}→{max_backtracks:,} 步（归堆至少 {threshold} 张时扩展）"
        details.append(backtrack_details)

    scoring = play.get("scoring")
    if "scoring" not in play and has_step_limit and has_backtrack_limit and play.get("visited_identity") in ("exact", "symmetric"):
        scoring = "combined"
    for mode, label in (("combined", "组合评分"), ("model", "仅模型评分"), ("heuristic", "仅启发式评分")):
        if scoring == mode:
            details.append(label)
            break
    if intervention_step is not None:
        details.append(f"第 {intervention_step} 步干预")
    return "策略游玩 · " + " · ".join(details) if details else "策略解法未记录游玩参数"


@dataclass(frozen=True)
class SelectedCards:
    cards: tuple[Card, ...]
    from_index: int
    from_free_cell: bool


@dataclass(frozen=True)
class CachedSolution:
    state_key: tuple
    result: SolveResult
    max_nodes: int
    search_priority: str


class GameGUI:
    def __init__(self, root, *, seed=None, session=None, session_path=None, fusion_routing=None):
        self.root = root
        self.fusion_routing = fusion_routing
        self.root.title("空当接龙 FreeCell")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # 主体框架
        self.main_frame = tk.Frame(root)
        self.main_frame.grid(row=0, column=0, sticky="nsew")

        # 游戏画布
        self.canvas = tk.Canvas(
            self.main_frame, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, bg=BG_COLOR, highlightthickness=0,
        )
        scrollbar = tk.Scrollbar(self.main_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 初始化游戏逻辑和界面状态
        if session is None:
            self.current_seed = self.new_game_seed() if seed is None else seed
            self.game = FreeCellGame(seed=self.current_seed)
            history = []
        else:
            self.current_seed, self.game, history = session
        self.clear_saved_solve()
        self.pending_solve_seed = None
        self.pending_solve_start_key = None
        self.card_widgets = {}  # Card对象 → Canvas对象
        self.pressed_selection = None
        self.start_pos = None
        self.press_point = None
        self.click_selection = None
        self.drag_pointer = None
        self.drag_scroll_after_id = None
        self.history = list(history)
        self.redo_history = []
        self.saved_session_moves = self._current_turn_moves()
        self.session_directory = None
        self._remember_session_path(session_path)
        self.trace_directory = None
        self.loaded_trace = None
        self.playback_moves = []
        self.playback_index = 0
        self.playback_search_start_step = 0
        self.playback_intervention_step = None
        self.playback_trace_details = ""
        self.playback_running = False
        self.playback_paused = False
        self.completed_playback_turn = None
        self.solve_running = False
        self.solve_cancel_event = None
        self.solve_poll_id = None
        self.retry_hint = None
        self.retry_priorities = ()
        self.retry_continuations = {}
        self.selected_opening_retry = None
        self.original_queue_retry = None
        self.playback_after_id = None
        self.playback_generation = 0
        self.status_var = tk.StringVar(value="牌局已恢复" if session is not None else "空闲")
        self.hint_move = None
        self.cached_solution = None
        self.playback_speed_var = tk.IntVar(value=PLAYBACK_INTERVAL_MS)
        self.seed_var = tk.StringVar(value=str(self.current_seed))
        self.home_progress_var = tk.StringVar()
        self.playback_position_var = tk.StringVar()
        self.playback_progress_var = tk.IntVar(value=0)
        self.trace_details_var = tk.StringVar()
        self.pause_loaded_trace_var = tk.BooleanVar(value=False)

        deal_controls = tk.Frame(self.root)
        deal_controls.grid(row=1, column=0, pady=8)
        tk.Label(deal_controls, text="牌局 seed").pack(side=tk.LEFT, padx=4)
        tk.Label(deal_controls, textvariable=self.seed_var).pack(side=tk.LEFT, padx=4)
        self.restart_button = tk.Button(deal_controls, text="随机开局", command=self.restart_game)
        self.restart_button.pack(side=tk.LEFT, padx=4)
        self.replay_deal_button = tk.Button(deal_controls, text="重玩此局", command=self.replay_current_deal)
        self.replay_deal_button.pack(side=tk.LEFT, padx=4)
        tk.Button(deal_controls, text="按 seed 开局", command=self.start_seeded_game).pack(side=tk.LEFT, padx=4)
        self.undo_button = tk.Button(deal_controls, text="撤销", command=self.undo)
        self.undo_button.pack(side=tk.LEFT, padx=4)
        self.redo_button = tk.Button(deal_controls, text="重做", command=self.redo)
        self.redo_button.pack(side=tk.LEFT, padx=4)
        self.safe_home_button = tk.Button(
            deal_controls, text="安全归堆", command=self.move_safe_cards_home,
        )
        self.safe_home_button.pack(side=tk.LEFT, padx=4)
        tk.Label(deal_controls, textvariable=self.home_progress_var).pack(side=tk.LEFT, padx=4)
        self.staged_solve_button = tk.Button(deal_controls, text="两阶段求解", command=self.solve_staged_and_play)
        self.staged_solve_button.pack(side=tk.LEFT, padx=4)
        self.tail_progress_button = tk.Button(deal_controls, text="末段分流求解", command=self.solve_tail_progress_and_play)
        self.tail_progress_button.pack(side=tk.LEFT, padx=4)
        self.fusion_tail_button = None
        self.fusion_two_stage_button = None
        self.original_queue_auto_check = None
        self.original_queue_auto_var = tk.BooleanVar(master=self.root, value=False)
        self.opening_retry_menu = None
        self.opening_retry_var = tk.StringVar(master=self.root, value=MANUAL_OPENING_MODE)
        if self.fusion_routing is not None:
            self.fusion_tail_button = tk.Button(
                deal_controls, text=FUSION_SOLVE_LABELS["fusion_tail"], command=self.solve_fusion_tail_and_play,
            )
            self.fusion_tail_button.pack(side=tk.LEFT, padx=4)
            self.fusion_two_stage_button = tk.Button(
                deal_controls, text=self._fusion_solve_label("fusion_two_stage"),
                command=self.solve_fusion_two_stage_and_play,
            )
            self.fusion_two_stage_button.pack(side=tk.LEFT, padx=4)
            self.original_queue_auto_check = tk.Checkbutton(
                deal_controls, text=ORIGINAL_QUEUE_AUTO_LABEL, variable=self.original_queue_auto_var,
            )
            self.original_queue_auto_check.pack(side=tk.LEFT, padx=4)
            tk.Label(deal_controls, text="模型补搜").pack(side=tk.LEFT, padx=(4, 0))
            self.opening_retry_menu = tk.OptionMenu(
                deal_controls, self.opening_retry_var, MANUAL_OPENING_MODE, SHORT_OPENING_MODE, SPLIT_OPENING_MODE,
            )
            self.opening_retry_menu.config(width=12)
            self.opening_retry_menu.pack(side=tk.LEFT, padx=4)

        self.playback_controls_frame = tk.Frame(self.root)
        self.playback_controls_frame.grid(row=2, column=0, pady=4)
        self.solve_button = tk.Button(self.playback_controls_frame, text="求解播放", command=self.solve_and_play)
        self.solve_button.pack(side=tk.LEFT, padx=4)
        self.hint_button = tk.Button(self.playback_controls_frame, text="走牌提示", command=self.request_hint)
        self.hint_button.pack(side=tk.LEFT, padx=4)
        # Measure the toolbar with both budget labels before restoring the idle controls.
        self.retry_button = tk.Button(
            self.playback_controls_frame, text=f"默认续搜 {GUI_EXTENDED_MAX_NODES:,} 节点", command=self.retry_search,
        )
        self.retry_button.pack(side=tk.LEFT, padx=4)
        self.alternate_retry_button = tk.Button(
            self.playback_controls_frame, text=f"低牌续搜 {GUI_EXTENDED_MAX_NODES:,} 节点",
            command=self.retry_search_with_alternate_priority,
        )
        self.alternate_retry_button.pack(side=tk.LEFT, padx=4)
        self.selected_opening_retry_button = None
        self.split_opening_retry_button = None
        self.original_queue_retry_button = None
        if self.fusion_routing is not None:
            self.original_queue_retry_button = tk.Button(
                self.playback_controls_frame, text=ORIGINAL_QUEUE_RETRY_LABEL, command=self.retry_original_queue,
            )
            self.selected_opening_retry_button = tk.Button(
                self.playback_controls_frame, text=SELECTED_OPENING_RETRY_LABEL, command=self.retry_selected_opening,
            )
            self.selected_opening_retry_button.pack(side=tk.LEFT, padx=4)
            self.split_opening_retry_button = tk.Button(
                self.playback_controls_frame, text=SPLIT_RETRY_LABEL, command=self.retry_split_opening,
            )
            self.split_opening_retry_button.pack(side=tk.LEFT, padx=4)
        self.pause_button = tk.Button(self.playback_controls_frame, text="暂停/继续", command=self.toggle_playback_pause)
        self.pause_button.pack(side=tk.LEFT, padx=4)
        self.step_button = tk.Button(self.playback_controls_frame, text="单步", command=self.step_playback_once)
        self.step_button.pack(side=tk.LEFT, padx=4)
        self.back_step_button = tk.Button(self.playback_controls_frame, text="退一步", command=self.step_playback_back)
        self.back_step_button.pack(side=tk.LEFT, padx=4)
        self.seek_step_button = tk.Button(self.playback_controls_frame, text="跳到步号", command=self.choose_playback_step)
        self.seek_step_button.pack(side=tk.LEFT, padx=4)
        self.stop_button = tk.Button(self.playback_controls_frame, text="停止", command=self.stop_playback)
        self.stop_button.pack(side=tk.LEFT, padx=4)

        file_controls = tk.Frame(self.root)
        file_controls.grid(row=3, column=0, pady=4)
        self.save_trace_button = tk.Button(file_controls, text="保存 trace", command=self.save_current_trace)
        self.save_trace_button.pack(side=tk.LEFT, padx=4)
        self.load_trace_button = tk.Button(file_controls, text="加载 trace", command=self.load_trace_and_play)
        self.load_trace_button.pack(side=tk.LEFT, padx=4)
        self.search_start_button = tk.Button(file_controls, text="跳到续搜起点", command=self.jump_to_search_start)
        self.search_start_button.pack(side=tk.LEFT, padx=4)
        self.intervention_button = tk.Button(file_controls, text="跳到干预前", command=self.jump_before_intervention)
        self.intervention_button.pack(side=tk.LEFT, padx=4)
        self.save_session_button = tk.Button(file_controls, text="保存牌局", command=self.save_current_session)
        self.save_session_button.pack(side=tk.LEFT, padx=4)
        self.load_session_button = tk.Button(file_controls, text="恢复牌局", command=self.open_session)
        self.load_session_button.pack(side=tk.LEFT, padx=4)
        self.status_label = tk.Label(
            self.root, textvariable=self.status_var, justify=tk.LEFT, padx=0, borderwidth=0,
        )
        self.status_label.grid(row=4, column=0, sticky="ew", padx=BOARD_PADDING)
        self.trace_details_label = tk.Label(self.root, textvariable=self.trace_details_var, anchor="w", justify=tk.LEFT)
        self.trace_details_label.grid(row=5, column=0, sticky="ew", padx=BOARD_PADDING)
        self.trace_details_label.grid_remove()
        self.playback_info_frame = tk.Frame(self.root)
        self.playback_info_frame.grid(row=6, column=0)
        self.params_label = tk.Label(
            self.playback_info_frame,
            text=f"默认 {GUI_SOLVE_MAX_NODES:,} 节点 · 深度 {GUI_SOLVE_MAX_DEPTH}",
        )
        self.params_label.pack(side=tk.LEFT, padx=4)
        self.pause_loaded_trace_checkbox = tk.Checkbutton(
            self.playback_info_frame, text="加载解法后暂停", variable=self.pause_loaded_trace_var,
        )
        self.pause_loaded_trace_checkbox.pack(side=tk.LEFT, padx=4)
        self.playback_position_label = tk.Label(self.playback_info_frame, textvariable=self.playback_position_var)
        self.playback_position_label.pack(side=tk.LEFT, padx=4)
        self.playback_progress_scale = tk.Scale(
            self.playback_info_frame, from_=0, to=1, orient=tk.HORIZONTAL, length=148, showvalue=False,
            variable=self.playback_progress_var, command=self.seek_with_playback_scale,
        )
        self.playback_progress_scale.pack(side=tk.LEFT, padx=4)
        self.playback_progress_scale.bind("<Button-1>", self.click_playback_scale)
        self.speed_scale = tk.Scale(
            self.playback_info_frame,
            from_=50,
            to=1000,
            resolution=50,
            orient=tk.HORIZONTAL,
            label="播放间隔(ms)",
            variable=self.playback_speed_var,
            command=self.change_playback_speed,
        )
        self.speed_scale.pack(side=tk.LEFT, padx=4)
        # 绑定鼠标和键盘事件
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<MouseWheel>", self._scroll_mousewheel)
        self.canvas.bind("<Button-4>", lambda event: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind("<Button-5>", lambda event: self.canvas.yview_scroll(1, "units"))
        self.canvas.bind("<Configure>", self._update_scroll_region)
        self.root.bind("<Configure>", self._wrap_status, add="+")
        self.root.bind("<Control-z>", self.undo, add="+")
        self.root.bind("<Control-y>", self.redo, add="+")
        self.root.bind("<Control-h>", self.move_safe_cards_home, add="+")
        self.root.bind("<F1>", self.request_hint, add="+")
        self.root.bind("<Shift-F1>", self.retry_search, add="+")
        self.root.bind("<Control-F1>", self.retry_search_with_alternate_priority, add="+")
        self.root.bind("<Control-s>", self.save_current_session, add="+")
        self.root.bind("<Control-o>", self.open_session, add="+")
        self.root.bind("<Control-Shift-O>", self.load_trace_and_play, add="+")
        self.root.bind("<Control-g>", self.choose_playback_step, add="+")
        self.root.bind("<Control-p>", self.toggle_playback_pause, add="+")
        self.root.bind("<Control-Left>", self.step_playback_back, add="+")
        self.root.bind("<Control-Right>", self.step_playback_once, add="+")
        for scale in (self.playback_progress_scale, self.speed_scale):
            scale.bind("<Control-Left>", self.step_playback_back)
            scale.bind("<Control-Right>", self.step_playback_once)
        self.root.bind("<Escape>", self.cancel_current_action, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self.close_window)

        self.render()
        self.root.update_idletasks()
        board_width = BOARD_LEFT + 7 * SPACING_X + CARD_WIDTH + BOARD_PADDING + scrollbar.winfo_reqwidth()
        control_rows = (deal_controls, self.playback_controls_frame, file_controls, self.playback_info_frame)
        min_width = max(board_width, *(row.winfo_reqwidth() for row in control_rows))
        if self.original_queue_retry_button is not None:
            opening_width = sum(button.winfo_reqwidth() + 8 for button in
                                (self.selected_opening_retry_button, self.split_opening_retry_button))
            original_width = self.original_queue_retry_button.winfo_reqwidth() + 8
            min_width = max(min_width, self.playback_controls_frame.winfo_reqwidth() - opening_width + original_width)
        controls_height = self.root.winfo_reqheight() - CANVAS_HEIGHT
        self.root.minsize(min_width, controls_height + START_Y + CARD_HEIGHT + BOARD_PADDING)
        self.update_playback_controls()




    def new_game_seed(self):
        return random.randrange(1, 2**31)

    def clear_saved_solve(self):
        self.last_solve_result = None
        self.last_solve_seed = None
        self.last_solve_max_nodes = None
        self.last_solve_max_depth = None
        self.last_solve_search_priority = DEFAULT_SEARCH_PRIORITY
        self.last_solve_search_start_step = None
        self.last_solve_trace_verified = False

    def verify_result_from_seed(self, result, seed, prefix, start_key):
        if seed is None or result is None or not result.solved:
            return False
        game = FreeCellGame(seed=seed)
        for move in prefix:
            if not game.apply_move(move):
                return False
        if game.state_key() != start_key:
            return False
        for move in result.moves:
            if not game.apply_move(move):
                return False
        return game.is_won()

    def can_save_current_trace(self):
        return self.loaded_trace is not None or (
            getattr(self, "last_solve_result", None) is not None
            and self.last_solve_result.solved
            and getattr(self, "last_solve_seed", None) is not None
            and getattr(self, "last_solve_max_nodes", None) is not None
            and getattr(self, "last_solve_max_depth", None) is not None
            and getattr(self, "last_solve_trace_verified", False)
        )

    def save_current_trace(self):
        if not self.can_save_current_trace():
            self.set_status("当前牌局缺少可复现解法，无法保存 trace")
            return False

        loaded_trace = self.loaded_trace
        title = "另存 trace" if loaded_trace is not None else "保存 trace"
        location = {"initialdir": str(self.trace_directory)} if self.trace_directory is not None else {}
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title=title,
            defaultextension=".json",
            filetypes=[("JSON trace", "*.json"), ("All files", "*.*")],
            **location,
        )
        if not path:
            return False

        try:
            if self.fusion_routing is not None:
                self.fusion_routing.check_output(path)
            if loaded_trace is not None:
                if same_file_path(path, loaded_trace.source):
                    raise ValueError("所选路径指向原 trace，请选择其他文件。")
                with atomic_output(path) as handle:
                    handle.write(loaded_trace.contents)
            else:
                save_trace(
                    path,
                    self.last_solve_seed,
                    self.last_solve_max_nodes,
                    self.last_solve_max_depth,
                    self.last_solve_result,
                    collapse_symmetries=GUI_COLLAPSE_SYMMETRIES,
                    search_priority=self.last_solve_search_priority,
                    search_start_step=self.last_solve_search_start_step,
                )
        except Exception as exc:
            self.set_status(f"保存 trace 失败：{exc}")
            messagebox.showerror("保存 trace 失败", str(exc), parent=self.root)
            return False

        self.trace_directory = Path(path).absolute().parent
        self.set_status(f"trace 已保存：{path}")
        self.update_playback_controls()
        return True

    def load_trace_and_play(self, _event=None):
        if self.is_autoplay_active():
            self.set_status("自动求解/播放中，无法加载 trace")
            return False

        location = {"initialdir": str(self.trace_directory)} if self.trace_directory is not None else {}
        path = filedialog.askopenfilename(
            parent=self.root,
            title="加载 trace",
            filetypes=[("JSON trace", "*.json"), ("All files", "*.*")],
            **location,
        )
        if not path:
            return False
        return self.load_trace_file(path)

    def can_save_session(self):
        return not self.solve_running and (not self.playback_running or self.playback_paused)

    def _current_turn_moves(self):
        return tuple(turn.moves for turn in self.history)

    def _has_unsaved_session_changes(self):
        return self._current_turn_moves() != self.saved_session_moves

    def _remember_session_path(self, path):
        self.saved_session_path = Path(path).absolute() if path is not None else None
        if self.saved_session_path is not None:
            self.session_directory = self.saved_session_path.parent

    def save_current_session(self, _event=None, *, protected_source=None):
        if not self.can_save_session():
            return False
        previous = self.saved_session_path
        destination = {"initialfile": previous.name if previous is not None else f"freecell-{self.current_seed}.json"}
        if self.session_directory is not None:
            destination["initialdir"] = str(self.session_directory)
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="保存牌局",
            defaultextension=".json",
            filetypes=[("FreeCell 牌局", "*.json"), ("所有文件", "*.*")],
            **destination,
        )
        if not path:
            return False
        try:
            if self.fusion_routing is not None:
                self.fusion_routing.check_output(path)
            if protected_source is not None and same_file_path(path, protected_source):
                raise ValueError("当前选中的文件正在打开，请另选存档路径。")
            save_session(path, self.current_seed, self.history)
        except (OSError, ValueError, RuntimeError) as exc:
            self.set_status("保存牌局失败")
            messagebox.showerror("保存牌局失败", str(exc), parent=self.root)
            return False
        self.saved_session_moves = self._current_turn_moves()
        self._remember_session_path(path)
        self.set_status("牌局已保存")
        return True

    def open_session(self, _event=None):
        if self.is_autoplay_active():
            return False
        location = {"initialdir": str(self.session_directory)} if self.session_directory is not None else {}
        path = filedialog.askopenfilename(
            parent=self.root,
            title="恢复牌局",
            filetypes=[("FreeCell 牌局", "*.json"), ("所有文件", "*.*")],
            **location,
        )
        return self.load_session_file(path) if path else False

    def load_session_file(self, path):
        try:
            seed, game, history = load_session(path)
        except (OSError, ValueError) as exc:
            self.set_status("恢复牌局失败")
            messagebox.showerror("恢复牌局失败", str(exc), parent=self.root)
            return False
        if not self.confirm_replacing_played_deal(
            "恢复牌局", f"要清除这局的操作，并恢复 seed {seed} 的存档吗？", protected_source=path,
        ):
            return False
        self._reset_game(seed, game=game, history=history, session_path=path)
        self.set_status("牌局已恢复")
        return True

    def load_trace_file(self, path):
        try:
            trace = load_playable_trace(path)
        except (OSError, ValueError) as exc:
            self.set_status(f"加载 trace 失败：{exc}")
            messagebox.showerror("加载 trace 失败", str(exc), parent=self.root)
            return False

        if not self.confirm_replacing_played_deal(
            "加载 trace", f"要清除这局的操作，并播放 seed {trace.seed} 的解法吗？", protected_source=trace.source,
        ):
            return False
        self._reset_game(trace.seed)
        self.play_loaded_trace(trace, at_step=0 if self.pause_loaded_trace_var.get() else None)
        return True

    def play_loaded_trace(self, trace, *, at_step=None):
        self.trace_directory = trace.source.parent
        if at_step is not None:
            for move in trace.moves[:at_step]:
                self.apply_gui_move(move)
            self.render()
        self.start_playback(
            trace.moves, start_index=at_step or 0, paused=at_step is not None, search_start_step=trace.search_start_step,
            intervention_step=trace.intervention_step, trace_details=trace.details, loaded_trace=trace,
        )
        if at_step is None:
            self.set_status(f"已加载 trace：seed={trace.seed}，path length={len(trace.moves)}")


    def set_status(self, text):
        if self.hint_move is not None:
            self.hint_move = None
            self.canvas.delete("move_hint")
        if hasattr(self, "status_var"):
            self.status_var.set(text)

    def _wrap_status(self, event):
        if event.widget is self.root:
            wraplength = max(1, event.width - 2 * BOARD_PADDING)
            self.status_label.configure(wraplength=wraplength)
            self.trace_details_label.configure(wraplength=wraplength)

    def is_autoplay_active(self):
        return self.solve_running or self.playback_running

    def get_playback_interval(self):
        if not hasattr(self, "playback_speed_var"):
            return PLAYBACK_INTERVAL_MS
        try:
            interval = int(self.playback_speed_var.get())
        except Exception:
            return PLAYBACK_INTERVAL_MS
        return max(50, min(1000, interval))

    def change_playback_speed(self, _value):
        self.schedule_next_playback_step()

    def format_solve_result_status(self, result):
        label = "solved" if result.solved else "failed"
        path_length = len(result.moves)
        if result.solved:
            summary = f"已找到解法：{path_length} 步"
        else:
            summary = f"未找到解法：{result.reason}"
        expanded = "" if result.expanded_nodes is None else f"expanded_nodes={result.expanded_nodes}，"
        return (
            f"{label}: {summary}，reason={result.reason}，"
            f"explored_nodes={result.explored_nodes}，"
            f"{expanded}"
            f"generated_nodes={result.generated_nodes}，"
            f"max_frontier={result.max_frontier}，"
            f"path length={path_length}"
        )

    def block_manual_input_if_autoplay_active(self):
        if not self.is_autoplay_active():
            return False
        self.set_status("自动求解/播放中，手动操作已禁用")
        return True

    def update_playback_controls(self):
        self.safe_home_button.config(state=tk.DISABLED if self.is_autoplay_active() else tk.NORMAL)
        self._update_initial_solve_buttons()
        if hasattr(self, "solve_button"):
            self.solve_button.config(state=tk.DISABLED if self.is_autoplay_active() else tk.NORMAL)
        if hasattr(self, "hint_button"):
            self.hint_button.config(state=tk.DISABLED if self.is_autoplay_active() else tk.NORMAL)
        for button, priority, order, idle_label in (
            (self.retry_button, DEFAULT_SEARCH_PRIORITY, "默认", "加大预算重试"),
            (self.alternate_retry_button, GUI_ALTERNATE_RETRY_PRIORITY, "低牌", "换排序重试"),
        ):
            budget = self._retry_node_limit(priority)
            label = idle_label
            enabled = budget is not None and not self.is_autoplay_active()
            if enabled:
                action = "续搜" if priority in self.retry_continuations else "重搜"
                label = f"{order}{action} {budget:,} 节点"
            button.config(state=tk.NORMAL if enabled else tk.DISABLED, text=label)
        selected_enabled = self._can_retry_selected_opening()
        for button, enabled in (
            (self.selected_opening_retry_button, selected_enabled),
            (self.split_opening_retry_button, selected_enabled),
            (self.original_queue_retry_button, self._can_retry_original_queue()),
        ):
            if button is None:
                continue
            button.config(state=tk.NORMAL if enabled else tk.DISABLED)
            if enabled and not button.winfo_manager():
                button.pack(side=tk.LEFT, padx=4, before=self.pause_button)
            elif not enabled and button.winfo_manager():
                button.pack_forget()
        if hasattr(self, "pause_button"):
            self.pause_button.config(state=tk.NORMAL if self.playback_running else tk.DISABLED)
        can_step = self.playback_running and self.playback_paused
        can_step_forward = can_step and self.playback_index < len(self.playback_moves)
        self.step_button.config(state=tk.NORMAL if can_step_forward else tk.DISABLED)
        self.back_step_button.config(state=tk.NORMAL if can_step and self.playback_index > 0 else tk.DISABLED)
        self._update_playback_position_controls()
        if hasattr(self, "stop_button"):
            self.stop_button.config(state=tk.NORMAL if self.is_autoplay_active() else tk.DISABLED)
        if hasattr(self, "save_trace_button"):
            self.save_trace_button.config(
                text="另存 trace" if self.loaded_trace is not None else "保存 trace",
                state=tk.NORMAL if self.can_save_current_trace() else tk.DISABLED,
            )
        if hasattr(self, "load_trace_button"):
            self.load_trace_button.config(state=tk.DISABLED if self.is_autoplay_active() else tk.NORMAL)
        if hasattr(self, "save_session_button"):
            self.save_session_button.config(state=tk.NORMAL if self.can_save_session() else tk.DISABLED)
        if hasattr(self, "load_session_button"):
            self.load_session_button.config(state=tk.DISABLED if self.is_autoplay_active() else tk.NORMAL)

    def solve_and_play(self):
        if self.is_autoplay_active():
            return
        solution = self._solution_for_current_position()
        if solution is None:
            self._start_solve()
            return
        self.pending_solve_seed = self.current_seed
        self.pending_solve_start_key = solution.state_key
        self.on_solve_finished(
            solution.result, self.playback_generation, solution.max_nodes, search_priority=solution.search_priority,
        )

    def can_start_initial_solve(self):
        return self.current_seed is not None and not self.history and not self.is_autoplay_active()

    def _fusion_solve_label(self, mode):
        if (mode == "fusion_two_stage" and self.fusion_routing is not None
                and self.fusion_routing.first_probe_readout is not None):
            return PAIRWISE_TWO_STAGE_LABEL
        return FUSION_SOLVE_LABELS[mode]

    def _update_initial_solve_buttons(self):
        state = tk.NORMAL if self.can_start_initial_solve() else tk.DISABLED
        self.staged_solve_button.config(state=state)
        self.tail_progress_button.config(state=state)
        for button in (self.fusion_tail_button, self.fusion_two_stage_button, self.original_queue_auto_check,
                       self.opening_retry_menu):
            if button is not None:
                button.config(state=state)

    def solve_staged_and_play(self):
        if self.can_start_initial_solve():
            self._start_solve(max_nodes=FIRST_STAGE_NODES, initial_mode="staged")

    def solve_tail_progress_and_play(self):
        if self.can_start_initial_solve():
            self._start_solve(max_nodes=FIRST_STAGE_NODES, initial_mode="tail_progress")

    def solve_fusion_tail_and_play(self):
        if self.fusion_routing is not None and self.can_start_initial_solve():
            self._start_solve(max_nodes=FIRST_STAGE_NODES, initial_mode="fusion_tail")

    def solve_fusion_two_stage_and_play(self):
        if self.fusion_routing is not None and self.can_start_initial_solve():
            self._start_solve(max_nodes=FIRST_STAGE_NODES, initial_mode="fusion_two_stage",
                              observe_original_queue=self.original_queue_auto_var.get())

    def _solution_for_current_position(self):
        solution = self.cached_solution
        if solution is not None and solution.state_key == self.game.state_key():
            return solution
        return None

    def _cache_solution(self, result, max_nodes, search_priority):
        if result.solved and result.moves and self.game.can_apply_move(result.moves[0]):
            self.cached_solution = CachedSolution(self.game.state_key(), result, max_nodes, search_priority)
            return True
        return False

    def request_hint(self, _event=None):
        if self.is_autoplay_active():
            return
        solution = self._solution_for_current_position()
        if solution is not None:
            self._show_hint(solution.result.moves[0])
            return
        if self.retry_hint is True:
            self._show_no_hint()
            return
        self._start_solve(hint=True)

    def _retry_node_limit(self, search_priority):
        if search_priority in self.retry_priorities:
            return GUI_RETRY_MAX_NODES
        if search_priority in self.retry_continuations:
            return GUI_EXTENDED_MAX_NODES
        return None

    def retry_search(self, _event=None, *, search_priority=DEFAULT_SEARCH_PRIORITY):
        max_nodes = self._retry_node_limit(search_priority)
        if max_nodes is None or self.retry_hint is None:
            return
        remaining_continuations = self.retry_continuations.copy()
        continuation = remaining_continuations.pop(search_priority, None)
        remaining_retries = tuple(priority for priority in self.retry_priorities if priority != search_priority)
        self._start_solve(
            hint=self.retry_hint, max_nodes=max_nodes, retrying=True,
            search_priority=search_priority, remaining_retries=remaining_retries, continuation=continuation,
            remaining_continuations=remaining_continuations,
        )

    def retry_search_with_alternate_priority(self, _event=None):
        self.retry_search(search_priority=GUI_ALTERNATE_RETRY_PRIORITY)

    def _can_retry_original_queue(self):
        retry = self.original_queue_retry
        return (retry is not None and self.can_start_initial_solve()
                and self.current_seed == retry.seed and self.game.state_key() == retry.state_key
                and self.retry_continuations.get(DEFAULT_SEARCH_PRIORITY) is retry.routed.continuation)

    def retry_original_queue(self, *, trigger=None):
        if not self._can_retry_original_queue():
            return
        retry = self.original_queue_retry
        remaining = self.retry_continuations.copy()
        continuation = remaining.pop(DEFAULT_SEARCH_PRIORITY)
        self._start_solve(
            max_nodes=EXTENDED_INITIAL_QUEUE_NODES, continuation=continuation, remaining_retries=self.retry_priorities,
            remaining_continuations=remaining, original_queue_expanded=retry.routed.result.expanded_nodes,
            original_queue_trigger=trigger,
        )

    def _can_retry_selected_opening(self):
        retry = self.selected_opening_retry
        return (retry is not None and self.can_start_initial_solve()
                and self.current_seed == retry.seed and self.game.state_key() == retry.state_key)

    def retry_selected_opening(self):
        self._retry_opening()

    def retry_split_opening(self):
        self._retry_opening(SPLIT_OPENING_MODE)

    def _retry_opening(self, mode=None):
        if not self._can_retry_selected_opening():
            return False
        retry = self.selected_opening_retry
        self._start_solve(
            max_nodes=retry.max_nodes, continuation=retry.continuation, opening_retry=retry, opening_retry_mode=mode,
            remaining_retries=self.retry_priorities, remaining_continuations=self.retry_continuations,
        )
        return True

    def _start_solve(
        self, *, hint=False, max_nodes=GUI_SOLVE_MAX_NODES,
        search_priority=DEFAULT_SEARCH_PRIORITY, remaining_retries=(), continuation=None,
        remaining_continuations=None, initial_mode=None, retrying=False, opening_retry=None, opening_retry_mode=None,
        original_queue_expanded=None, observe_original_queue=False, original_queue_trigger=None,
    ):
        if self.is_autoplay_active():
            return
        if hint and self.game.is_won():
            self.set_status("本局已获胜")
            return

        game_snapshot = self.game.clone()
        remaining_original_queue = self.original_queue_retry
        if (remaining_continuations is None or remaining_original_queue is None
                or remaining_continuations.get(DEFAULT_SEARCH_PRIORITY) is not remaining_original_queue.routed.continuation):
            remaining_original_queue = None
        self.cancel_selection()
        self._clear_retry_options()
        self.solve_running = True
        if not hint:
            self.clear_saved_solve()
            self.pending_solve_seed = self.current_seed
            self.pending_solve_start_key = game_snapshot.state_key()
        self.playback_generation += 1
        token = self.playback_generation
        action = "正在查找走牌提示" if hint else "求解中"
        if initial_mode == "staged":
            action = "两阶段求解 · 首轮"
        elif initial_mode == "tail_progress":
            action = "末段分流求解 · 首轮"
        elif initial_mode in FUSION_SOLVE_LABELS:
            action = f"{self._fusion_solve_label(initial_mode)} · 首轮"
        if search_priority == GUI_ALTERNATE_RETRY_PRIORITY:
            action = f"{action} · 低牌压埋优先"
        elif retrying:
            action = f"{action} · 默认排序"
        if opening_retry_mode is not None:
            action = f"两级筛选 · {OPENING_RETRY_LABELS[opening_retry_mode]}（共追加最多 {FALLBACK_NODES:,} 节点）"
        elif opening_retry is not None:
            action = (f"{SELECTED_OPENING_RETRY_LABEL}（追加 {FALLBACK_NODES:,} 节点，"
                      f"累计上限 {max_nodes:,} 节点）")
        elif original_queue_expanded is not None:
            retry_label = "原队列续搜" if original_queue_trigger is None else f"自动续搜 · {original_queue_trigger}"
            action = f"两级筛选 · {retry_label}（追加 {FALLBACK_NODES:,} 节点，累计上限 {max_nodes:,} 节点）"
        elif retrying:
            if continuation is None:
                action = f"{action} · 从当前牌面重搜（上限 {max_nodes:,} 节点）"
            else:
                action = f"{action} · 继续暂停队列（累计上限 {max_nodes:,} 节点）"
        else:
            action = f"{action}（{max_nodes:,} 节点）"
        self.set_status(f"{action}…")
        self.update_playback_controls()

        results = SimpleQueue()
        self.solve_cancel_event = threading.Event()
        worker_options = {"search_priority": search_priority, "continuation": continuation, "initial_mode": initial_mode}
        if initial_mode in FUSION_SOLVE_LABELS:
            worker_options["fusion_routing"] = self.fusion_routing
        if observe_original_queue:
            worker_options["observe_original_queue"] = True
        if opening_retry_mode is not None:
            worker_options.update(retry_branch=opening_retry.branch, opening_retry_mode=opening_retry_mode,
                                  fusion_routing=self.fusion_routing)
        thread = threading.Thread(
            target=self._solve_worker,
            args=(game_snapshot, self.solve_cancel_event, results, max_nodes),
            kwargs=worker_options,
            daemon=True,
        )
        thread.start()
        self.solve_poll_id = self.root.after(SOLVE_POLL_INTERVAL_MS, lambda: self._poll_solve_result(
            results, token, hint, max_nodes, search_priority, remaining_retries, remaining_continuations,
            initial_mode=initial_mode, opening_retry=opening_retry, opening_retry_mode=opening_retry_mode,
            original_queue_expanded=original_queue_expanded, remaining_original_queue=remaining_original_queue,
            original_queue_trigger=original_queue_trigger,
        ))

    @staticmethod
    def _solve_worker(
        game_snapshot, cancel_event, results, max_nodes, *, search_priority=DEFAULT_SEARCH_PRIORITY, continuation=None,
        initial_mode=None, fusion_routing=None, retry_branch=None, opening_retry_mode=None, observe_original_queue=False,
    ):
        try:
            next_continuation = None
            options = dict(
                max_depth=GUI_SOLVE_MAX_DEPTH,
                collapse_symmetries=GUI_COLLAPSE_SYMMETRIES,
                cancel_requested=cancel_event.is_set,
                search_priority=search_priority,
            )
            if retry_branch is not None:
                fused = None if cancel_event.is_set() else fusion_routing.select_opening(game_snapshot)
                retry_opening = resume_selected_opening_retry if opening_retry_mode == SHORT_OPENING_MODE else split_opening_retry
                result = retry_opening(retry_branch, fused, cancel_requested=cancel_event.is_set,
                                       on_stage=lambda *values: results.put(OpeningRetryProgress(*values)))
            elif initial_mode == "staged":
                result = solve_staged_initial(game_snapshot, cancel_requested=cancel_event.is_set)
            elif initial_mode == "tail_progress":
                result = solve_tail_progress_initial(game_snapshot, cancel_requested=cancel_event.is_set)
            elif initial_mode in FUSION_SOLVE_LABELS:
                if initial_mode == "fusion_two_stage":
                    opening = {"opening_search": partial(fusion_routing.search_opening, retain_continuation=True)}
                else:
                    opening = {"opening_selector": fusion_routing.select_opening}
                progress = []
                if observe_original_queue:
                    opening["on_original_queue_pause"] = lambda pause, stats: progress.append(original_queue_progress(pause, stats))
                    opening["original_queue_pause_frontier_limit"] = TOP_PENDING
                result = solve_tail_progress_initial(
                    game_snapshot, tail_expansions=FUSION_TAIL_EXPANSIONS, cancel_requested=cancel_event.is_set,
                    retain_continuation=True, **opening,
                )
                if progress:
                    result = RoutedOriginalQueueProgress(result, progress[0])
            elif continuation is not None:
                result = continuation.resume(max_nodes, cancel_requested=cancel_event.is_set, on_pause=None)
                if max_nodes < GUI_EXTENDED_MAX_NODES and result.reason == "max_nodes_exceeded":
                    next_continuation = continuation
            elif max_nodes < GUI_EXTENDED_MAX_NODES:
                result, next_continuation = solve_with_continuation(game_snapshot, max_nodes, **options)
            else:
                result = solve(game_snapshot, max_nodes=max_nodes, **options)
        except Exception as exc:
            results.put((None, None, str(exc)))
        else:
            results.put((result, next_continuation, None))

    def _poll_solve_result(
        self, results, token, hint, max_nodes, search_priority, remaining_retries, remaining_continuations, *,
        initial_mode=None, opening_retry=None, opening_retry_mode=None, original_queue_expanded=None,
        remaining_original_queue=None, original_queue_trigger=None,
    ):
        if token != self.playback_generation:
            return
        self.solve_poll_id = None
        try:
            payload = results.get_nowait()
            while isinstance(payload, OpeningRetryProgress):
                self.set_status(f"{OPENING_RETRY_LABELS[opening_retry_mode]} · {OPENING_RETRY_STAGES[payload.method]}"
                                f"（追加 {payload.additional:,} 节点，累计上限 {payload.limit:,} 节点）…")
                payload = results.get_nowait()
            result, continuation, error = payload
        except Empty:
            self.solve_poll_id = self.root.after(SOLVE_POLL_INTERVAL_MS, lambda: self._poll_solve_result(
                results, token, hint, max_nodes, search_priority, remaining_retries, remaining_continuations,
                initial_mode=initial_mode, opening_retry=opening_retry, opening_retry_mode=opening_retry_mode,
                original_queue_expanded=original_queue_expanded, remaining_original_queue=remaining_original_queue,
                original_queue_trigger=original_queue_trigger,
            ))
            return
        self.solve_cancel_event = None
        if error is not None:
            self.on_solve_error(error, token)
            return
        if initial_mode == "staged":
            self.on_staged_solve_finished(result, token)
            return
        if initial_mode == "tail_progress":
            self.on_tail_progress_solve_finished(result, token)
            return
        if initial_mode in FUSION_SOLVE_LABELS:
            progress = None
            if isinstance(result, RoutedOriginalQueueProgress):
                progress, result = result.progress, result.routed
            self.on_tail_progress_solve_finished(
                result, token, label=self._fusion_solve_label(initial_mode),
                allow_opening_retry=initial_mode == "fusion_two_stage", original_queue_progress=progress,
            )
            return
        if opening_retry is not None:
            move = opening_retry.move
            mode_label = self._fusion_solve_label("fusion_two_stage")
            if opening_retry_mode is not None:
                if not result:
                    self.on_solve_error("补搜已取消", token)
                    return
                stages = result
                final = stages[-1]
                result, max_nodes, move = final.result, final.node_limit, final.move
                total = opening_retry.other_expanded + opening_retry.branch.result.expanded_nodes
                total += sum(stage.expanded_nodes for stage in stages)
                budgets = " · ".join(
                    f"{OPENING_RETRY_STAGES[s.method]} {s.additional_nodes:,} 节点"
                    + (f"（累计 {s.node_limit:,}）" if s.method == RESUME_SELECTED else "") for s in stages
                )
                phase = f"{mode_label} · {OPENING_RETRY_LABELS[opening_retry_mode]} · {budgets}"
            else:
                phase = f"{mode_label} · {SELECTED_OPENING_RETRY_LABEL}"
                total = opening_retry.other_expanded + result.expanded_nodes
            if not result.solved:
                self.retry_hint = False
                self.retry_priorities = remaining_retries
                self.retry_continuations = remaining_continuations
                label = "最终队列上限" if opening_retry_mode is not None else "所选队列上限"
                phase += f" · {label} {max_nodes:,} 节点"
            self.on_solve_finished(
                result, token, max_nodes, max_depth=INITIAL_DEPTH - 1, search_prefix=(move,),
                initial_phase=phase, total_expanded=total,
            )
            return
        if not result.solved:
            pending = remaining_continuations if remaining_continuations is not None else {}
            if result.reason == "max_nodes_exceeded":
                if max_nodes < GUI_RETRY_MAX_NODES and original_queue_expanded is None:
                    remaining_retries = GUI_RETRY_PRIORITIES
                if continuation is not None and max_nodes < GUI_EXTENDED_MAX_NODES:
                    pending[search_priority] = continuation
            if remaining_retries or pending:
                self.retry_hint = hint
                self.retry_priorities = remaining_retries
                self.retry_continuations = pending
                self.original_queue_retry = remaining_original_queue
        if hint:
            self.on_hint_finished(result, token, max_nodes, search_priority=search_priority)
        elif original_queue_expanded is not None:
            extra = result.expanded_nodes - original_queue_expanded
            trigger = "" if original_queue_trigger is None else f"自动续搜 · {original_queue_trigger} · "
            label = self._fusion_solve_label("fusion_two_stage")
            phase = f"{label} · {trigger}{ORIGINAL_QUEUE_RETRY_LABEL} · 新展开 {extra:,} 节点"
            self.on_solve_finished(result, token, max_nodes, initial_phase=phase, total_expanded=result.expanded_nodes)
        else:
            self.on_solve_finished(result, token, max_nodes, search_priority=search_priority)

    def on_solve_error(self, message, token):
        if token != self.playback_generation:
            return
        self.solve_running = False
        self.set_status(f"求解失败：{message}")
        self.update_playback_controls()

    def on_staged_solve_finished(self, results, token):
        first, move, fallback = results
        if fallback is None:
            self.on_solve_finished(first, token, FIRST_STAGE_NODES, max_depth=INITIAL_DEPTH,
                                   initial_phase="两阶段求解 · 首轮", total_expanded=first.expanded_nodes)
        else:
            self.on_solve_finished(fallback, token, FALLBACK_NODES, max_depth=INITIAL_DEPTH - 1,
                                   search_prefix=(move,), initial_phase="两阶段求解 · 分支",
                                   total_expanded=first.expanded_nodes + fallback.expanded_nodes)

    def on_tail_progress_solve_finished(self, routed, token, *, label="末段分流求解", allow_opening_retry=False,
                                       original_queue_progress=None):
        if token != self.playback_generation:
            return
        result = routed.result
        if not result.solved and result.reason == "max_nodes_exceeded":
            self.retry_hint = False
            self.retry_priorities = GUI_RETRY_PRIORITIES
            if routed.continuation is not None:
                self.retry_continuations[DEFAULT_SEARCH_PRIORITY] = routed.continuation
                if allow_opening_retry and routed.route == "continuation":
                    self.original_queue_retry = OriginalQueueRetry(self.pending_solve_seed, self.pending_solve_start_key, routed)
        budget, depth, prefix, expanded = FIRST_STAGE_NODES, INITIAL_DEPTH, (), result.expanded_nodes
        phase = "首轮"
        if routed.route == "continuation":
            budget += FALLBACK_NODES
            phase = "续搜"
            if self.original_queue_retry is not None and original_queue_progress is not None:
                self.solve_running = False
                if original_queue_progress.should_extend:
                    if self._can_retry_original_queue():
                        signals = []
                        if original_queue_progress.recent_peak:
                            signals.append("近期达到归堆峰值")
                        if original_queue_progress.pending_near_peak_home:
                            signals.append("待展开位置有近峰归堆机会")
                        self.retry_original_queue(trigger="、".join(signals))
                        return
                else:
                    phase += f" · {budget:,} 节点处未触发自动续搜"
        elif routed.opening_branch is not None:
            branch = routed.opening_branch
            budget, depth = branch.selected_limit or branch.node_limit, INITIAL_DEPTH - 1
            prefix = () if routed.opening_move is None else (routed.opening_move,)
            expanded = routed.first.expanded_nodes + branch.expanded_nodes
            phase = f"分支（共分配 {branch.node_limit:,} 节点）"
            if not result.solved and branch.selected_limit is not None:
                phase += f" · 所选队列上限 {budget:,} 节点"
            if (allow_opening_retry and routed.route == "model_branch" and result.reason == "max_nodes_exceeded"
                    and prefix and branch.selected_limit is not None and branch.continuation is not None):
                self.selected_opening_retry = SelectedOpeningRetry(
                    self.pending_solve_seed, self.pending_solve_start_key, branch, expanded - result.expanded_nodes,
                )
                mode = self.opening_retry_var.get()
                if mode != MANUAL_OPENING_MODE:
                    self.solve_running = False
                    if self._retry_opening(mode):
                        return
        elif routed.opening_move is not None:
            budget, depth = FALLBACK_NODES, INITIAL_DEPTH - 1
            prefix = (routed.opening_move,)
            expanded += routed.first.expanded_nodes
            phase = "分支"
        self.on_solve_finished(
            result, token, budget, max_depth=depth, search_prefix=prefix,
            initial_phase=f"{label} · {phase}", total_expanded=expanded,
        )

    def on_solve_finished(
        self, result, token, max_nodes=GUI_SOLVE_MAX_NODES, *, search_priority=DEFAULT_SEARCH_PRIORITY,
        max_depth=GUI_SOLVE_MAX_DEPTH, search_prefix=(), initial_phase=None, total_expanded=None,
    ):
        if token != self.playback_generation:
            return

        self.solve_running = False
        if result.solved and search_prefix:
            result = replace(result, moves=[*search_prefix, *result.moves])
        status = self.format_solve_result_status(result)
        if initial_phase is not None:
            status = f"{initial_phase} · 共展开 {total_expanded:,} 节点 · {status}"
        if result.solved:
            if initial_phase is None:
                self._cache_solution(result, max_nodes, search_priority)
            prefix = session_moves(self.history)
            self.last_solve_result = replace(result, moves=prefix + result.moves) if prefix else result
            self.last_solve_seed = self.pending_solve_seed
            self.last_solve_max_nodes = max_nodes
            self.last_solve_max_depth = max_depth
            self.last_solve_search_priority = search_priority
            start = len(prefix) + len(search_prefix)
            self.last_solve_search_start_step = start if initial_phase is not None or prefix else None
            self.last_solve_trace_verified = self.verify_result_from_seed(
                result, self.last_solve_seed, prefix, self.pending_solve_start_key,
            )

        if result.solved:
            if initial_phase is not None:
                details = f"{initial_phase} · 上限 {max_nodes:,} 节点 · 深度 {max_depth}"
                self.start_playback(result.moves, search_start_step=len(search_prefix), trace_details=details)
            else:
                self.start_playback(result.moves)
            self.set_status(status)
        else:
            self.set_status(self._retry_status(status))
            self.update_playback_controls()

    def on_hint_finished(self, result, token, max_nodes=GUI_SOLVE_MAX_NODES, *, search_priority=DEFAULT_SEARCH_PRIORITY):
        if token != self.playback_generation:
            return
        self.solve_running = False
        if self._cache_solution(result, max_nodes, search_priority):
            self._show_hint(result.moves[0])
        else:
            self._show_no_hint()
        self.update_playback_controls()

    def _show_no_hint(self):
        self.set_status(self._retry_status("当前求解预算内未找到走牌提示"))

    def _retry_status(self, status):
        if self._can_retry_selected_opening():
            status = f"{status}。可追加 {FALLBACK_NODES:,} 节点{SELECTED_OPENING_RETRY_LABEL}"
        if self._can_retry_original_queue():
            status = f"{status}。可沿原队列续搜至 {EXTENDED_INITIAL_QUEUE_NODES:,} 节点"
        if self.retry_priorities:
            status = f"{status}。可用 {GUI_RETRY_MAX_NODES:,} 节点重试"
        if self.retry_continuations.keys() - self.retry_priorities:
            status = f"{status}。可继续至 {GUI_EXTENDED_MAX_NODES:,} 节点"
        return status

    def _show_hint(self, move):
        self.set_status(self._describe_hint(move))
        self.hint_move = move
        self._draw_hint()
        self._reveal_hint()

    def _describe_hint(self, move):
        if move.move_type in (MoveType.FREE_TO_COL, MoveType.FREE_TO_HOME):
            card = self.game.free_cells[move.from_idx]
            source = f"空当 F{move.from_idx}"
        else:
            card = self.game.columns[move.from_idx][-move.count]
            source = f"第 {move.from_idx + 1} 列"
        if move.move_type in (MoveType.COL_TO_HOME, MoveType.FREE_TO_HOME):
            target = f"{card.suit.value} 归堆"
        elif move.move_type == MoveType.COL_TO_FREE:
            target = f"空当 F{self._hint_free_destination(move)}"
        else:
            target = f"第 {move.to_idx + 1} 列"
        cards = str(card) if move.count == 1 else f"{card} 起的 {move.count} 张牌"
        return f"走牌提示：将 {cards} 从{source}移到{target}"

    def _hint_free_destination(self, move):
        return self.game.free_cells.index(None) if move.to_idx is None else move.to_idx

    def _clear_retry_options(self):
        self.retry_hint = None
        self.retry_priorities = ()
        self.retry_continuations = {}
        self.selected_opening_retry = None
        self.original_queue_retry = None

    def _clear_search_guidance(self):
        had_retry = self.retry_hint is not None
        self._clear_retry_options()
        if self.hint_move is not None or had_retry:
            self.set_status("空闲")
        if had_retry:
            self.update_playback_controls()

    def start_playback(
        self, moves, *, start_index=0, paused=False, search_start_step=0, intervention_step=None, trace_details="",
        loaded_trace=None,
    ):
        self.cancel_selection()
        self.cancel_playback_after()
        self._clear_retry_options()
        self.playback_generation += 1
        self.loaded_trace = loaded_trace
        self.playback_moves = list(moves)
        self.playback_index = start_index
        self.playback_search_start_step = search_start_step
        self.playback_intervention_step = intervention_step
        self.playback_trace_details = trace_details
        self.playback_paused = paused
        self.completed_playback_turn = None

        if not self.playback_moves:
            self.finish_playback()
            return

        self.playback_running = True
        self.set_status("已暂停" if paused else "播放中")
        self.update_playback_controls()
        self.schedule_next_playback_step(self.playback_generation)

    def schedule_next_playback_step(self, token=None):
        if token is None:
            token = self.playback_generation
        if not self.playback_running or self.playback_paused:
            return
        self.cancel_playback_after()
        self.playback_after_id = self.root.after(
            self.get_playback_interval(),
            lambda: self.playback_step(token),
        )

    def cancel_playback_after(self):
        if self.playback_after_id is None:
            return
        try:
            self.root.after_cancel(self.playback_after_id)
        except Exception:
            pass
        self.playback_after_id = None

    def step_playback_once(self, event=None):
        self.playback_step(paused_step=True)
        if event is not None:
            return "break"

    def step_playback_back(self, event=None):
        self.seek_playback(self.playback_index - 1)
        if event is not None:
            return "break"

    def choose_playback_step(self, _event=None):
        if not self.playback_running and not self.can_review_completed_playback():
            return
        was_playing = self.playback_running and not self.playback_paused
        if was_playing:
            self.toggle_playback_pause()
        generation = self.playback_generation
        total = len(self.playback_moves)
        step = simpledialog.askinteger(
            "跳到步号", f"输入当前播放段的步号（0–{total}）", parent=self.root,
            initialvalue=self.playback_index, minvalue=0, maxvalue=total,
        )
        if generation != self.playback_generation:
            return
        if step is not None:
            self.jump_to_playback_step(step)
        elif was_playing and self.playback_paused:
            self.toggle_playback_pause()

    def seek_with_playback_scale(self, value):
        if not self.jump_to_playback_step(int(value)):
            self._update_playback_position_controls()

    def click_playback_scale(self, event):
        scale = event.widget
        if scale.cget("state") == tk.DISABLED:
            return
        scale.focus_set()
        if scale.identify(event.x, event.y) in ("trough1", "trough2"):
            value = scale.tk.call(str(scale), "get", event.x, event.y)
            self.seek_with_playback_scale(value)
            return "break"

    def jump_to_playback_step(self, step):
        if not self.playback_running:
            if not self.can_review_completed_playback():
                return False
            self.start_playback(
                self.playback_moves, start_index=self.playback_index, paused=True,
                search_start_step=self.playback_search_start_step,
                intervention_step=self.playback_intervention_step,
                trace_details=self.playback_trace_details,
                loaded_trace=self.loaded_trace,
            )
        elif not self.playback_paused:
            self.toggle_playback_pause()
        return self.seek_playback(step)

    def jump_to_search_start(self):
        if not self.playback_search_start_step:
            return False
        return self.jump_to_playback_step(self.playback_search_start_step)

    def jump_before_intervention(self):
        if self.playback_intervention_step is None:
            return False
        return self.jump_to_playback_step(self.playback_intervention_step - 1)

    def can_review_completed_playback(self):
        return (
            not self.solve_running and bool(self.history)
            and self.history[-1] is self.completed_playback_turn
        )

    def _update_playback_position_controls(self):
        enabled = self.playback_running or self.can_review_completed_playback()
        state = tk.NORMAL if enabled else tk.DISABLED
        self.seek_step_button.config(state=state)
        self.search_start_button.config(state=tk.NORMAL if enabled and self.playback_search_start_step else tk.DISABLED)
        self.intervention_button.config(
            state=tk.NORMAL if enabled and self.playback_intervention_step is not None else tk.DISABLED,
        )
        total = len(self.playback_moves)
        if enabled:
            self.playback_progress_scale.config(to=total, state=state)
            self.playback_progress_var.set(self.playback_index)
        else:
            # Shrinking the range can queue a seek callback if the thumb is beyond the new limit.
            self.playback_progress_var.set(0)
            self.playback_progress_scale.config(to=1, state=state)
        position = f"步号 {self.playback_index}/{total}" if enabled else ""
        self.playback_position_var.set(position)
        details = self.playback_trace_details if enabled else ""
        if details != self.trace_details_var.get():
            self.trace_details_var.set(details)
            if details:
                self.trace_details_label.grid()
            else:
                self.trace_details_label.grid_remove()

    def seek_playback(self, step):
        total = len(self.playback_moves)
        if not self.playback_running or not self.playback_paused or type(step) is not int or not 0 <= step <= total:
            return False
        if step == self.playback_index:
            return True

        if step < self.playback_index:
            retained_turns = len(self.history) - (self.playback_index - step)
            self.game = self.history[retained_turns].before
            del self.history[retained_turns:]
        else:
            game = self.game.clone()
            turns = []
            for index in range(self.playback_index, step):
                move = self.playback_moves[index]
                before = game.clone()
                if not game.apply_move(move):
                    self.set_status(f"无法跳到第 {step} 步。第 {index + 1} 步无法执行。")
                    return False
                turns.append(Turn(before, (move,)))
            self.game = game
            self.history.extend(turns)
            self.redo_history.clear()

        self.playback_index = step
        self._clear_search_guidance()
        self.render()
        self.set_status("已暂停")
        self.update_playback_controls()
        return True

    def playback_step(self, token=None, *, paused_step=False):
        if token is None:
            token = self.playback_generation
        if token != self.playback_generation or not self.playback_running or self.playback_paused != paused_step:
            return
        self.playback_after_id = None

        total = len(self.playback_moves)
        if self.playback_index >= total:
            self.finish_playback()
            return

        move = self.playback_moves[self.playback_index]
        if not self.apply_gui_move(move):
            self.playback_running = False
            self.playback_paused = False
            self.set_status(f"播放失败：{self.playback_index + 1}/{total}")
            self.update_playback_controls()
            return

        self.playback_index += 1
        self.render()

        if self.playback_index >= total:
            self.finish_playback()
        elif self.playback_paused:
            self.set_status("已暂停")
            self.update_playback_controls()
        else:
            self.set_status("播放中")
            self.schedule_next_playback_step(token)

    def finish_playback(self):
        self.playback_running = False
        self.playback_paused = False
        self.playback_after_id = None
        if self.playback_moves and self.playback_index == len(self.playback_moves) and self.history:
            self.completed_playback_turn = self.history[-1]
        self.set_status("播放完成")
        self.update_playback_controls()

    def toggle_playback_pause(self, _event=None):
        if not self.playback_running:
            return
        if self.playback_paused:
            self.playback_paused = False
            self.set_status("播放中")
            self.schedule_next_playback_step(self.playback_generation)
        else:
            self.playback_paused = True
            self.cancel_playback_after()
            self.set_status("已暂停")
        self.update_playback_controls()

    def stop_playback(self):
        self.cancel_selection()
        self._clear_retry_options()
        if self.solve_cancel_event is not None:
            self.solve_cancel_event.set()
            self.solve_cancel_event = None
        if self.solve_poll_id is not None:
            self.root.after_cancel(self.solve_poll_id)
            self.solve_poll_id = None
        if self.playback_after_id is not None:
            self.cancel_playback_after()
        self.playback_generation += 1
        self.solve_running = False
        self.playback_running = False
        self.playback_paused = False
        self.loaded_trace = None
        self.playback_moves = []
        self.playback_index = 0
        self.playback_search_start_step = 0
        self.playback_intervention_step = None
        self.playback_trace_details = ""
        self.completed_playback_turn = None
        self.set_status("空闲")
        self.update_playback_controls()

    def _confirm_save_before(self, title, action, *, protected_source=None):
        choice = messagebox.askyesnocancel(
            title, f"要在{action}前保存当前牌局吗？",
            detail=f"选择「是」保存后{action}，「否」直接{action}，「取消」继续当前牌局。",
            default=messagebox.CANCEL, parent=self.root,
        )
        if choice is None:
            return False
        if not choice:
            return True
        if not self.can_save_session():
            self.stop_playback()
        return self.save_current_session(protected_source=protected_source)

    def close_window(self):
        if self._has_unsaved_session_changes() and not self._confirm_save_before("关闭游戏", "关闭"):
            return
        self.stop_playback()
        self.root.destroy()


    def render(self):
        self.undo_button.configure(state=tk.NORMAL if self.history else tk.DISABLED)
        self.redo_button.configure(state=tk.NORMAL if self.redo_history else tk.DISABLED)
        self._update_initial_solve_buttons()
        self._update_playback_position_controls()
        self.home_progress_var.set(f"归堆 {self.game.home_card_count()}/52")
        self.canvas.delete("all")
        self.card_widgets.clear()

        self._update_scroll_region()

        # 空当 & home 显示
        for i in range(4):
            x = BOARD_LEFT + i * SPACING_X
            self.draw_slot(x, SLOT_TOP, f"F{i}", self.game.free_cells[i])

        for i, suit in enumerate(self.game.home_cells):
            x = HOME_LEFT + i * SPACING_X
            cards = self.game.home_cells[suit]
            top = cards[-1] if cards else None
            self.draw_slot(x, SLOT_TOP, suit.value, top)

        # 列显示：错位显示每张牌
        for col_idx, column in enumerate(self.game.columns):
            x = BOARD_LEFT + col_idx * SPACING_X
            for row_idx, card in enumerate(column):
                y = START_Y + row_idx * SPACING_Y
                self.draw_card(card, x, y)
        self._draw_hint()
        self._draw_click_selection()
        if self.game.is_won():
            self.canvas.create_text(
                *self._board_center(), text="胜利！全部 52 张牌已归堆", fill="yellow",
                font=("Arial", 24, "bold"), tags="victory_text",
            )

    def _update_scroll_region(self, _event=None):
        longest_column = max(map(len, self.game.columns), default=0)
        board_bottom = START_Y + max(0, longest_column - 1) * SPACING_Y + CARD_HEIGHT + BOARD_PADDING
        self.canvas.configure(scrollregion=(
            0, 0, self.canvas.winfo_width(), max(self.canvas.winfo_height(), board_bottom),
        ))
        if self.game.is_won():
            self.canvas.coords("victory_text", *self._board_center())

    def _board_center(self):
        return self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2

    def _draw_hint(self):
        move = self.hint_move
        if move is None:
            return

        source_x = BOARD_LEFT + move.from_idx * SPACING_X
        source_height = CARD_HEIGHT
        if move.move_type in (MoveType.FREE_TO_COL, MoveType.FREE_TO_HOME):
            source_y = SLOT_TOP
            card = self.game.free_cells[move.from_idx]
        else:
            column = self.game.columns[move.from_idx]
            source_y = START_Y + (len(column) - move.count) * SPACING_Y
            source_height += (move.count - 1) * SPACING_Y
            card = column[-move.count]

        if move.move_type in (MoveType.COL_TO_HOME, MoveType.FREE_TO_HOME):
            index = tuple(self.game.home_cells).index(card.suit)
            target_x = HOME_LEFT + index * SPACING_X
            target_y = SLOT_TOP
        elif move.move_type == MoveType.COL_TO_FREE:
            target_x = BOARD_LEFT + self._hint_free_destination(move) * SPACING_X
            target_y = SLOT_TOP
        else:
            target_x, target_y = self._column_target_position(move.to_idx)

        self.canvas.create_rectangle(
            source_x - 2, source_y - 2, source_x + CARD_WIDTH + 2, source_y + source_height + 2,
            outline="#ffdb69", width=3, tags=("move_hint", "hint_source"),
        )
        self.canvas.create_rectangle(
            target_x - 2, target_y - 2, target_x + CARD_WIDTH + 2, target_y + CARD_HEIGHT + 2,
            outline="#a7efff", width=3, dash=(6, 3), tags="move_hint",
        )

    def _reveal_hint(self):
        bounds = self.canvas.bbox("move_hint")
        if bounds is None:
            return

        viewport_height = self.canvas.winfo_height()
        _, top, _, bottom = bounds
        if bottom - top > viewport_height:
            # In a short window, show the cards the player needs to grab first.
            _, top, _, bottom = self.canvas.bbox("hint_source")

        margin = min(BOARD_PADDING, max(0, viewport_height - (bottom - top)))
        current_top = self.canvas.canvasy(0)
        if top < current_top or bottom - top > viewport_height:
            new_top = max(0, top - margin)
        elif bottom > current_top + viewport_height:
            new_top = bottom - viewport_height + margin
        else:
            return
        region_bottom = float(self.canvas.cget("scrollregion").split()[-1])
        self.canvas.yview_moveto(new_top / region_bottom)

    def _draw_click_selection(self):
        if self.click_selection is None:
            return
        cards = self.click_selection.cards
        first, _ = self.card_widgets[cards[0]]
        last, _ = self.card_widgets[cards[-1]]
        left, top, right, _ = self.canvas.coords(first)
        bottom = self.canvas.coords(last)[3]
        self.canvas.create_rectangle(
            left - 2, top - 2, right + 2, bottom + 2,
            outline=SELECTION_OUTLINE, width=3, tags="click_selection",
        )
        self._draw_selection_targets(self.click_selection)

    def _column_target_position(self, index):
        return (
            BOARD_LEFT + index * SPACING_X,
            START_Y + max(0, len(self.game.columns[index]) - 1) * SPACING_Y,
        )

    def _draw_selection_targets(self, selection):
        source, count = selection.from_index, len(selection.cards)
        column_move = MoveType.FREE_TO_COL if selection.from_free_cell else MoveType.COL_TO_COL
        targets = [
            self._column_target_position(index) for index in range(len(self.game.columns))
            if self.game.can_apply_move(Move(column_move, source, index, count=count))
        ]
        if count == 1:
            if not selection.from_free_cell:
                targets.extend(
                    (BOARD_LEFT + index * SPACING_X, SLOT_TOP) for index in range(len(self.game.free_cells))
                    if self.game.can_apply_move(Move(MoveType.COL_TO_FREE, source, index))
                )
            home_move = MoveType.FREE_TO_HOME if selection.from_free_cell else MoveType.COL_TO_HOME
            if self.game.can_apply_move(Move(home_move, source)):
                index = tuple(self.game.home_cells).index(selection.cards[0].suit)
                targets.append((HOME_LEFT + index * SPACING_X, SLOT_TOP))

        for x, y in targets:
            self.canvas.create_rectangle(
                x - 4, y - 4, x + CARD_WIDTH + 4, y + CARD_HEIGHT + 4,
                outline=SELECTION_OUTLINE, width=2, dash=(3, 3), tags="selection_target",
            )

    def _clear_click_selection(self):
        if self.click_selection is not None:
            self.click_selection = None
            self.canvas.delete("click_selection", "selection_target")

    def _clear_pressed_cards(self):
        self.press_point = None
        self.pressed_selection = None
        self.start_pos = None

    def cancel_current_action(self, _event=None):
        if self.is_autoplay_active():
            self.stop_playback()
        else:
            self.cancel_selection()

    def cancel_selection(self, _event=None):
        redraw = self.drag_pointer is not None and self.pressed_selection is not None
        self._cancel_drag_scroll()
        self._clear_pressed_cards()
        self._clear_click_selection()
        if redraw:
            self.render()


    def draw_slot(self, x, y, label, card: Card):
        self.canvas.create_rectangle(x, y, x + CARD_WIDTH, y + CARD_HEIGHT, outline="white")
        self.canvas.create_text(x + 30, y - 10, text=label, fill="white")
        if card:
            self.draw_card(card, x, y)

    def draw_card(self, card: Card, x, y):
        # 背景矩形（牌）
        rect = self.canvas.create_rectangle(
            x, y, x + CARD_WIDTH, y + CARD_HEIGHT,
            fill="white" #注释掉后面，改为全用白底  if card.color() == "red" else "black"
        )

        # 文本显示在牌的顶部，稍微靠右
        text = self.canvas.create_text(
            x + 10, y + 12,
            text=str(card),
            anchor="nw",  # 左上角对齐
            fill="#C41E3A" if card.color() == "red" else "black",
            font=("Arial", 12, "bold")
        )

        self.card_widgets[card] = (rect, text)


    @property
    def selected_card(self):
        return self.pressed_selection.cards[0] if self.pressed_selection is not None else None

    def on_click(self, event):
        if self.block_manual_input_if_autoplay_active():
            return

        self._cancel_drag_scroll()
        self.press_point = (event.x, event.y)
        self.start_pos = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.pressed_selection = self._selection_at(*self.start_pos)
        if self.pressed_selection is not None:
            for card in self.pressed_selection.cards:
                rect, label = self.card_widgets[card]
                self.canvas.tag_raise(rect)
                self.canvas.tag_raise(label)

    def on_double_click(self, event):
        if self.block_manual_input_if_autoplay_active():
            return "break"

        selection = self._selection_at(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        if selection is not None and selection == self.click_selection and len(selection.cards) == 1:
            move_type = MoveType.FREE_TO_HOME if selection.from_free_cell else MoveType.COL_TO_HOME
            if self._apply_manual_move(Move(move_type, selection.from_index)):
                self.cancel_selection()
                self.render()
                return "break"
        self.on_click(event)

    def _selection_at(self, x, y):
        column_index = self.get_column_index_at(x, y)
        if column_index is not None:
            column = self.game.columns[column_index]
            for row in reversed(range(len(column))):
                top = START_Y + row * SPACING_Y
                if top <= y <= top + CARD_HEIGHT:
                    sequence = self.game.get_valid_sequence_from_column(column_index, row)
                    if len(sequence) == len(column) - row:
                        return SelectedCards(tuple(sequence), column_index, from_free_cell=False)
                    break

        free_index = self.get_free_cell_index_at(x, y)
        if free_index is not None:
            card = self.game.free_cells[free_index]
            if card is not None:
                return SelectedCards((card,), free_index, from_free_cell=True)
        return None

    def on_drag(self, event):
        if self.block_manual_input_if_autoplay_active():
            return

        if self.press_point is None:
            return
        if self.drag_pointer is None:
            if not self._passed_drag_threshold(event.x, event.y):
                return
            self._clear_click_selection()
            if self.pressed_selection is not None:
                self._draw_selection_targets(self.pressed_selection)
                first_card = self.pressed_selection.cards[0]
                self.canvas.tag_lower("selection_target", self.card_widgets[first_card][0])
        self.drag_pointer = (event.x, event.y)
        if self.pressed_selection is not None:
            self._move_drag_to(*self.drag_pointer)
            self._schedule_drag_scroll()

    def _passed_drag_threshold(self, x, y):
        start_x, start_y = self.press_point
        return max(abs(x - start_x), abs(y - start_y)) >= DRAG_DISTANCE

    def _move_drag_to(self, screen_x, screen_y):
        x = self.canvas.canvasx(screen_x)
        y = self.canvas.canvasy(screen_y)
        dx = x - self.start_pos[0]
        dy = y - self.start_pos[1]
        for card in self.pressed_selection.cards:
            rect, text = self.card_widgets[card]
            self.canvas.move(rect, dx, dy)
            self.canvas.move(text, dx, dy)
        self.start_pos = (x, y)

    def _drag_scroll_direction(self):
        x, y = self.drag_pointer
        height = self.canvas.winfo_height()
        if self._inside_canvas(x, y):
            first, last = self.canvas.yview()
            if y < DRAG_SCROLL_MARGIN and first > 0:
                return -1
            if y >= height - DRAG_SCROLL_MARGIN and last < 1:
                return 1
        return 0

    def _inside_canvas(self, x, y):
        return 0 <= x < self.canvas.winfo_width() and 0 <= y < self.canvas.winfo_height()

    def _schedule_drag_scroll(self):
        if self.drag_scroll_after_id is None and self._drag_scroll_direction():
            self.drag_scroll_after_id = self.root.after(DRAG_SCROLL_INTERVAL_MS, self._drag_scroll_step)

    def _drag_scroll_step(self):
        self.drag_scroll_after_id = None
        if self.drag_pointer is None:
            return
        direction = self._drag_scroll_direction()
        if direction:
            self.canvas.yview_scroll(direction, "units")
            self._move_drag_to(*self.drag_pointer)
            self._schedule_drag_scroll()

    def _cancel_drag_scroll(self):
        if self.drag_scroll_after_id is not None:
            self.root.after_cancel(self.drag_scroll_after_id)
            self.drag_scroll_after_id = None
        if self.drag_pointer is not None:
            self.canvas.delete("selection_target")
        self.drag_pointer = None

    def _scroll_mousewheel(self, event):
        if event.delta:
            units = max(1, abs(event.delta) // 120)
            self.canvas.yview_scroll(-units if event.delta > 0 else units, "units")
        return "break"


    def get_max_movable_sequence_length(self):
        return self.game.max_movable_sequence_length()

    def apply_gui_move(self, move: Move) -> bool:
        snapshot = self.game.clone()
        if self.game.apply_move(move):
            self.history.append(Turn(snapshot, (move,)))
            self.redo_history.clear()
            self._clear_click_selection()
            self._clear_search_guidance()
            return True
        return False


    def on_release(self, event):
        if self.block_manual_input_if_autoplay_active() or self.press_point is None:
            self._cancel_drag_scroll()
            return

        dragged = self.drag_pointer is not None or self._passed_drag_threshold(event.x, event.y)
        self._cancel_drag_scroll()
        pressed = self.pressed_selection
        if pressed is None and self.click_selection is None:
            self._clear_pressed_cards()
            return

        if self._inside_canvas(event.x, event.y):
            drop_x = self.canvas.canvasx(event.x)
            drop_y = self.canvas.canvasy(event.y)
            if dragged:
                self._clear_click_selection()
                if pressed is not None:
                    self._apply_drop(drop_x, drop_y, pressed)
            else:
                self._apply_click(drop_x, drop_y, pressed)
        else:
            self._clear_click_selection()

        self._clear_pressed_cards()
        self.render()

    def _apply_click(self, drop_x, drop_y, pressed):
        previous = self.click_selection
        if pressed == previous:
            self._clear_click_selection()
            return
        if previous is not None and self._apply_drop(drop_x, drop_y, previous):
            return
        self.click_selection = pressed

    def _apply_drop(self, drop_x, drop_y, selection):
        from_idx = selection.from_index
        count = len(selection.cards)
        to_col_idx = self.get_column_index_at(drop_x, drop_y)
        if to_col_idx is not None:
            move_type = MoveType.FREE_TO_COL if selection.from_free_cell else MoveType.COL_TO_COL
            if self._apply_manual_move(Move(move_type, from_idx, to_col_idx, count=count)):
                return True
            if count > 1 and from_idx != to_col_idx and self.game.can_move_to_column(
                selection.cards[0], self.game.columns[to_col_idx],
            ):
                capacity = self.game.max_movable_sequence_length(to_col_idx)
                if count > capacity:
                    self.set_status(f"第 {to_col_idx + 1} 列当前最多可接收 {capacity} 张连续牌。")

        if count != 1:
            return False
        if not selection.from_free_cell:
            free_idx = self.get_free_cell_index_at(drop_x, drop_y)
            if free_idx is not None and self._apply_manual_move(Move(MoveType.COL_TO_FREE, from_idx, free_idx)):
                return True
        if self.is_home_cell_area(drop_x, drop_y):
            move_type = MoveType.FREE_TO_HOME if selection.from_free_cell else MoveType.COL_TO_HOME
            return self._apply_manual_move(Move(move_type, from_idx))
        return False

    def _apply_manual_move(self, move):
        if not self.apply_gui_move(move):
            return False
        self.set_status("空闲")
        return True

    def find_card_column(self, card: Card) -> int:
        for col_idx, col in enumerate(self.game.columns):
            if col and col[-1] == card:
                return col_idx
        return -1

    def get_column_index_at(self, x, y) -> int:
        # 判断是否落在任一列区域上
        for col_idx in range(8):
            col_x = BOARD_LEFT + col_idx * SPACING_X
            if col_x <= x <= col_x + CARD_WIDTH and y >= START_Y:
                return col_idx
        return None

    def get_free_cell_index_at(self, x, y) -> int:
        for i in range(4):
            fx = BOARD_LEFT + i * SPACING_X
            if fx <= x <= fx + CARD_WIDTH and SLOT_TOP <= y <= SLOT_TOP + CARD_HEIGHT:
                return i
        return None

    def is_home_cell_area(self, x, y) -> bool:
        return HOME_LEFT <= x <= HOME_LEFT + 4 * SPACING_X and SLOT_TOP <= y <= SLOT_TOP + CARD_HEIGHT

    def auto_move_to_home(self, *, safe_only=False):
        if self.block_manual_input_if_autoplay_active():
            return
        self._cancel_drag_scroll()
        self._clear_pressed_cards()
        self._clear_click_selection()
        snapshot = self.game.clone()
        moves = self.game.move_available_home_cards(safe_only=safe_only)
        if moves:
            self.history.append(Turn(snapshot, moves))
            self.redo_history.clear()
            self._clear_search_guidance()
        if safe_only:
            self.set_status(f"已安全归堆 {len(moves)} 张牌" if moves else "当前没有可安全归堆的牌")
        elif moves:
            self.set_status("空闲")
        self.render()

    def on_right_click(self, event):
        self.auto_move_to_home()

    def move_safe_cards_home(self, _event=None):
        self.auto_move_to_home(safe_only=True)


    def restart_game(self):
        if not self.game.is_won():
            if self._has_unsaved_session_changes():
                confirm = self._confirm_save_before("随机开局", "开新局")
            else:
                confirm = messagebox.askyesno("随机开局", "是否要开启一局新游戏？", parent=self.root)
            if not confirm:
                return

        self._reset_game(self.new_game_seed())

    def replay_current_deal(self):
        if self.confirm_replacing_played_deal("重玩此局", "要清除这局的操作并从同一发牌重玩吗？"):
            self._reset_game(self.current_seed)

    def start_seeded_game(self):
        seed = simpledialog.askinteger(
            "按 seed 开局", "输入发牌 seed", initialvalue=self.current_seed, parent=self.root,
        )
        if seed is not None and self.confirm_replacing_played_deal(
            "按 seed 开局", f"要清除这局的操作，并用 seed {seed} 开局吗？",
        ):
            self._reset_game(seed)

    def confirm_replacing_played_deal(self, title, prompt, *, protected_source=None):
        if self.game.is_won():
            return True
        if self._has_unsaved_session_changes():
            return self._confirm_save_before(title, "切换牌局", protected_source=protected_source)
        if not self.history:
            return True
        return messagebox.askyesno(title, prompt, parent=self.root)

    def _reset_game(self, seed, *, game=None, history=(), session_path=None):
        self.stop_playback()
        self.pending_solve_seed = None
        self.pending_solve_start_key = None
        self.history[:] = history
        self.redo_history.clear()
        self.saved_session_moves = self._current_turn_moves()
        self._remember_session_path(session_path)
        self.clear_saved_solve()
        self.current_seed = seed
        self.game = game if game is not None else FreeCellGame(seed=seed)
        self.seed_var.set(str(seed))
        self.render()
        self.canvas.yview_moveto(0)
        self.update_playback_controls()


    def undo(self, event=None):
        self.cancel_selection()
        stopped_autoplay = self.is_autoplay_active()
        if stopped_autoplay:
            self.stop_playback()

        if self.history:
            self._undo_last_turn()
            self.set_status("已撤销，播放已停止" if stopped_autoplay else "已撤销")
        else:
            self.set_status("播放已停止，无可撤销" if stopped_autoplay else "没有可撤销的操作")

    def _undo_last_turn(self):
        turn = self.history.pop()
        self.redo_history.append((turn, self.game))
        self.game = turn.before
        self._clear_search_guidance()
        self.render()

    def redo(self, event=None):
        if not self.redo_history:
            return
        self.cancel_selection()
        stopped_autoplay = self.is_autoplay_active()
        if stopped_autoplay:
            self.stop_playback()
        turn, self.game = self.redo_history.pop()
        self.history.append(turn)
        self._clear_search_guidance()
        self.render()
        self.set_status("已重做，播放已停止" if stopped_autoplay else "已重做")




def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="在桌面窗口游玩空当接龙。")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, help="用指定 seed 开局。")
    source.add_argument("--resume", help="直接打开牌局存档。")
    source.add_argument("--trace", help="核验解法并从原发牌开始播放。")
    parser.add_argument("--at-step", type=parse_trace_step, metavar=TRACE_STEP_METAVAR,
                        help="在数字步号、续搜起点（search-start）或干预前（before-intervention）打开并暂停。")
    parser.add_argument("--fusion-tail-routed", type=Path, metavar="WINDOW_VERIFICATION",
                        help="使用指定的百局核验记录启用「融合分流求解」和「两级筛选」。")
    parser.add_argument("--opening-first-probe-readout", type=Path, metavar="FIT_VERIFICATION",
                        help="试用已核验的成对读出，为两级筛选的首档探测评分。")
    args = parser.parse_args(argv)
    if args.at_step is not None and args.trace is None:
        parser.error("--at-step requires --trace")
    if args.opening_first_probe_readout is not None and args.fusion_tail_routed is None:
        parser.error("--opening-first-probe-readout requires --fusion-tail-routed")
    seed = args.seed
    session = None
    trace = None
    at_step = None
    if args.resume is not None:
        try:
            session = load_session(args.resume)
        except (OSError, ValueError) as exc:
            print(f"恢复牌局失败：{exc}", file=sys.stderr)
            return 1
    if args.trace is not None:
        try:
            trace = load_playable_trace(args.trace)
            seed = trace.seed
            if args.at_step is not None:
                at_step = resolve_trace_step(
                    args.at_step, len(trace.moves), search_start_step=trace.search_start_step,
                    intervention_step=trace.intervention_step,
                )
        except (OSError, ValueError) as exc:
            print(f"加载 trace 失败：{exc}", file=sys.stderr)
            return 1

    options = {}
    if args.fusion_tail_routed is not None:
        try:
            options["fusion_routing"] = load_fusion_routing(args.fusion_tail_routed)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            print(f"加载融合分流失败：{exc}", file=sys.stderr)
            return 1
        if args.opening_first_probe_readout is not None:
            try:
                options["fusion_routing"] = load_opening_first_probe_readout(
                    options["fusion_routing"], args.opening_first_probe_readout,
                )
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                print(f"加载首档成对读出失败：{exc}", file=sys.stderr)
                return 1

    root = tk.Tk()
    app = GameGUI(root, seed=seed, session=session, session_path=args.resume, **options)
    if trace is not None:
        app.play_loaded_trace(trace, at_step=at_step)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
