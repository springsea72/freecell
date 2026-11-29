"""Compare fixed second and third opening ranks on new deals."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.compare_initial_fallback_holdout import _load_frozen, _search_deal, _summarize
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from solver import DEFAULT_SEARCH_PRIORITY


DEALS = range(3801, 3851)
SELECTORS = {"heuristic": (None, 2), "no_value_rank_2": ("original_no_value", 2),
             "no_value_rank_3": ("original_no_value", 3), "value_rank_2": ("original_value", 2),
             "value_rank_3": ("original_value", 3)}
METHODS = ("direct", *SELECTORS)
PAIRS = {"rank_on_no_value": ("no_value_rank_2", "no_value_rank_3"),
         "rank_on_value": ("value_rank_2", "value_rank_3"),
         "value_at_rank_2": ("no_value_rank_2", "value_rank_2"),
         "value_at_rank_3": ("no_value_rank_3", "value_rank_3")}


def _load_design(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    diagnostic_path, diagnostic_data = _read_reference(verification, proof["report"])
    diagnostic = json.loads(diagnostic_data)
    holdout_path, holdout_data = _read_reference(diagnostic_path, diagnostic["comparison"])
    holdout = json.loads(holdout_data)
    holdout_proof, checked = _read_reference(diagnostic_path, diagnostic["verification"])
    held_report, _ = _read_reference(holdout_proof, json.loads(checked)["report"])
    frozen, _ = _read_reference(holdout_path, holdout["training_verification"])
    reserved, scorers, checkpoints, training_manifest, training_proof = _load_frozen(frozen, target)
    summary = diagnostic["summary"]
    if (held_report.resolve() != holdout_path.resolve() or reserved != holdout["deals"]
            or [row["seed"] for row in diagnostic["cases"]] != [row["seed"] for row in holdout["cases"] if not row["first_stage"]["solved"]]
            or proof["deals"] != len(diagnostic["cases"]) or proof["legal_openings"] != summary["searched_legal_openings"]
            or proof["winning_traces_reproduced"] != summary["winning_openings"] or not proof["recounted_summary"]
            or proof["rank_entries_verified"] != 5 * summary["searched_legal_openings"]
            or training_manifest["sha256"] != holdout["training_manifest"]["sha256"]):
        raise ValueError("branch-rank evidence does not match the verified reserved comparison")
    manifest_path, manifest_data = _read_reference(holdout_path, holdout["training_manifest"])
    manifest = json.loads(manifest_data)
    _, evidence_bytes = _read_reference(manifest_path, manifest["inputs"]["search_evidence"])
    split = json.loads(evidence_bytes)["split"]
    prior = set(reserved) | set(split["training_seeds"]) | set().union(*split["prior_seeds"].values())
    if set(DEALS) & prior:
        raise ValueError("prospective comparison overlaps earlier training or evaluation deals")
    used = {name: checkpoints[name] for name in ("original_no_value", "original_value")}
    for name, ref in used.items():
        if (ref["sha256"] != holdout["checkpoints"][name]["sha256"]
                or set(DEALS).intersection(set().union(*ref["data_split"].values()))):
            raise ValueError(f"frozen model changed or was trained on the prospective comparison: {name}")
    return scorers, used, {"diagnostic": _reference(diagnostic_path, diagnostic_data, target),
                           "diagnostic_verification": _reference(verification, proof_data, target),
                           "training_manifest": training_manifest, "training_verification": training_proof}


def run(verification, output_dir):
    target = output_dir / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    scorers, checkpoints, inputs = _load_design(verification, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_search_deal(seed, scorers, output_dir, selectors=SELECTORS))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    settings = {"direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
                "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
                "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
                "pytorch_version": str(torch.__version__), "torch_threads": 1,
                "selectors": {method: {"checkpoint": checkpoint, "rank": rank} for method, (checkpoint, rank) in SELECTORS.items()}}
    return {"inputs": inputs, "checkpoints": checkpoints, "deals": list(DEALS), "settings": settings,
            "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.diagnostic_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial fallback rank comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
