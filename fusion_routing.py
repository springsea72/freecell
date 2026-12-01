"""Load the verified fusion route for the terminal and desktop solvers."""

from dataclasses import dataclass
import json
from pathlib import Path

from artifact_integrity import read_file_reference, same_file_path
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TAIL_EXPANSIONS
from solver import DEFAULT_SEARCH_PRIORITY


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

    def check_output(self, path):
        for source in self.input_paths:
            if same_file_path(path, source):
                raise ValueError(f"output must use a different path from the fusion routing input {source}")

    def select_opening(self, board):
        from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
        from opening_fusion import first_fused_opening

        torch = _import_torch()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        action, _ = load_checkpoint(self.action_checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["frozen"])
        value, _ = load_checkpoint(self.value_checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["shared_encoder"])
        return first_fused_opening(board, value, prepare_legal_move_scorer(action), torch)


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


def fusion_opening_selector(verification, trace_path):
    routing = load_fusion_routing(verification)
    if trace_path is not None:
        routing.check_output(trace_path)
    return routing.select_opening
