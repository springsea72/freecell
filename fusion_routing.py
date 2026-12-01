"""Load the verified fusion route for the terminal and desktop solvers."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import Lock

from artifact_integrity import file_fingerprint, read_file_reference, same_file_path
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, OpeningBranchResult, TAIL_EXPANSIONS
from solver import DEFAULT_SEARCH_PRIORITY, SolveResult


FUSION_TAIL_EXPANSIONS = 2500
CHECKPOINT_DIGESTS = {
    "frozen": "7caa932773ea853045ac6db79dfe097a5234222c449ee00ca3b837358a7a8c06",
    "shared_encoder": "30f3c79d1fdac77d4b836195ebd44e3d13347c4258dd0e8847981ed29ece62d6",
}


@dataclass(frozen=True)
class FusionRouting:
    action_checkpoint: Path
    value_checkpoint: Path
    input_paths: tuple[Path, ...]
    _model_lock: Lock = field(default_factory=Lock, init=False, compare=False, repr=False)
    _models: tuple | None = field(default=None, init=False, compare=False, repr=False)

    def check_output(self, path):
        for source in self.input_paths:
            if same_file_path(path, source):
                raise ValueError(f"output must use a different path from the fusion routing input {source}")

    def _opening_models(self):
        from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer

        torch = _import_torch()
        checkpoints = ((self.action_checkpoint, CHECKPOINT_DIGESTS["frozen"]),
                       (self.value_checkpoint, CHECKPOINT_DIGESTS["shared_encoder"]))
        with self._model_lock:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            models = self._models
            if models is None:
                models = tuple(load_checkpoint(path, "cpu", expected_sha256=digest)[0] for path, digest in checkpoints)
                object.__setattr__(self, "_models", models)
            else:
                for path, expected in checkpoints:
                    if file_fingerprint(path)[1] != expected:
                        raise ValueError(f"checkpoint SHA-256 mismatch for {path}")
        action, value = models
        return value, prepare_legal_move_scorer(action, reuse_prepared_model=True), torch

    def select_opening(self, board):
        from opening_fusion import first_fused_opening

        return first_fused_opening(board, *self._opening_models())

    def search_opening(self, board, *, cancel_requested=None, retain_continuation=False):
        from opening_fusion import opening_probe_candidates, score_pending_openings
        from opening_probe_search import search_opening_probes

        value, scorer, torch = self._opening_models()
        choices = opening_probe_candidates(board, value, scorer, torch)
        if not choices:
            return None

        def score(_stage, nodes):
            return score_pending_openings(nodes, value, torch)

        search = search_opening_probes((choice.board for choice in choices), score, cancel_requested=cancel_requested,
                                       retain_continuation=retain_continuation)
        if search.chosen is not None:
            return OpeningBranchResult(search.result, choices[search.chosen].move, search.phase,
                                       search.spent, search.limit, search.expanded, continuation=search.continuation)

        ends = {attempt.position: attempt.result for attempt in (*search.first, *search.second)}
        reason = "max_depth_exceeded" if any(r.reason == "max_depth_exceeded" for r in ends.values()) else "frontier_exhausted"
        result = SolveResult(False, [], sum(r.explored_nodes for r in ends.values()),
                             sum(r.generated_nodes for r in ends.values()), max(r.max_frontier for r in ends.values()),
                             reason, search.expanded)
        return OpeningBranchResult(result, None, search.phase, search.spent, None, search.expanded)


def _read_comparison(verification):
    proof = json.loads(verification.read_bytes())
    path, data = read_file_reference(verification, proof["report"])
    if proof["summary_independently_recounted"] is not True or proof["byte_identical_reproduction"] is not True:
        raise ValueError("window comparison must have an independent recount and verified reproduction")
    return proof, path, json.loads(data)


def load_fusion_routing(verification):
    verification = Path(verification).absolute()
    proof, comparison, report = _read_comparison(verification)
    first = report["inputs"]["first_comparison"]
    first_verification, _ = read_file_reference(comparison, first["verification"])
    _, first_path, earlier = _read_comparison(first_verification)
    linked, _ = read_file_reference(comparison, first["report"])
    settings = {
        "action_model": "frozen", "value_model": "shared_encoder",
        "candidate": "tail_2500", "candidate_tail_expansions": FUSION_TAIL_EXPANSIONS,
        "tail_expansions": TAIL_EXPANSIONS, "first_stage_nodes": FIRST_STAGE_NODES,
        "direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "nodes_per_fallback": FALLBACK_NODES,
        "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1, "collapse_symmetries": True,
        "search_priority": DEFAULT_SEARCH_PRIORITY, "ties": "legal_move_order",
        "fusion": {"opening_rank": 1, "order": "ascending_rank_sum", "representative": "action",
                   "tie_break": "action_rank", "weights": [1, 1]},
    }
    rows = earlier["cases"] + report["cases"]
    methods = report["pooled_summary"]["methods"]
    if (linked.resolve() != first_path.resolve() or report["settings"] != settings or earlier["settings"] != settings
            or earlier["deals"] != list(range(4901, 4951)) or report["deals"] != list(range(4951, 5001))
            or [row["seed"] for row in rows] != list(range(4901, 5001)) or report["pooled_deals"] != list(range(4901, 5001))
            or proof["pooled_deals"] != len(rows) or proof["pooled_summary_independently_recounted"] is not True
            or report["window_selection_order"] != ["wins_descending", "expanded_nodes_ascending", "window_ascending"]
            or proof["pooled_head_to_head"] != report["pooled_summary"]["model_pairs"]["candidate_vs_tail_250"]):
        raise ValueError("the verified comparisons do not match the frozen fusion route")
    results = {}
    for window in (TAIL_EXPANSIONS, FUSION_TAIL_EXPANSIONS):
        name = f"tail_{window}"
        won = [row["seed"] for row in rows if row["methods"][name]["solved"]]
        count = sum(row["methods"][name]["expanded_nodes"] for row in rows)
        if methods[name] != {"solved": len(won), "solved_seeds": won, "expanded_nodes": count}:
            raise ValueError("window totals differ from the archived deals")
        results[window] = (-len(won), count, window)
    if not (min(results, key=results.get) == report["selected_window"] == proof["selected_window"] == FUSION_TAIL_EXPANSIONS):
        raise ValueError("paired comparison did not select the frozen fusion window")

    manifest, raw = read_file_reference(comparison, report["inputs"]["frozen_manifest"])
    first_manifest, first_raw = read_file_reference(first_path, earlier["inputs"]["frozen_manifest"])
    if manifest.resolve() != first_manifest.resolve() or raw != first_raw:
        raise ValueError("the two comparisons used different frozen model manifests")
    checkpoints = json.loads(raw)["checkpoints"]
    paths = {}
    for name, digest in CHECKPOINT_DIGESTS.items():
        ref = checkpoints[name]
        if ref["sha256"] != digest:
            raise ValueError(f"unexpected digest for the {name} checkpoint")
        paths[name] = manifest.parent / ref["path"]
    return FusionRouting(paths["frozen"], paths["shared_encoder"],
                         (verification, comparison, first_verification, first_path, manifest, *paths.values()))


def _checked_routing(verification, trace_path):
    routing = load_fusion_routing(verification)
    if trace_path is not None:
        routing.check_output(trace_path)
    return routing


def fusion_opening_selector(verification, trace_path):
    return _checked_routing(verification, trace_path).select_opening


def fusion_opening_search(verification, trace_path):
    return _checked_routing(verification, trace_path).search_opening
