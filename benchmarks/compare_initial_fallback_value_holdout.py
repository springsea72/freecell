"""Compare two frozen opening selectors on the predeclared deals 4301–4350."""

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


DEALS = list(range(4301, 4351))
MODELS = ("original_no_value", "original_value")
SELECTORS = {"heuristic": (None, 2), **{model: (model, 2) for model in MODELS}}
METHODS = ("direct", *SELECTORS)
PAIRS = {"value_on_original": MODELS}
PRIOR_COHORTS = (
    ("initial_fallback_holdout_3751_3800", 3751, 3800, "report", "cases"),
    ("initial_fallback_rank_comparison_3801_3850", 3801, 3850, "report", "cases"),
    ("foundation_routing_pooled_3851_3950", 3851, 3950, "report", "cases"),
    ("foundation_routing_ranks_3951_4000", 3951, 4000, "report", "cases"),
    ("heuristic_stage_budgets_4001_4050", 4001, 4050, "report", "cases"),
    ("tail_progress_routing_4051_4150", 4051, 4150, "report", "cases"),
    ("tail_retry_holdout_4151_4200", 4151, 4200, "report", "cases"),
    ("search_optimization_holdout_4201_4250", 4201, 4250, "timings", "outcomes"),
    ("retry_node_budget_holdout_4251_4300", 4251, 4300, "timings", "cases"),
)
SHARED_TRAINING_FIELDS = ("model_type", "supervision", "comparison_datasets", "validation_seed_file",
                          "epochs", "batch_size", "hidden_size", "lr", "device", "comparison_loss_weight",
                          "progress_loss_weight", "winning_set_loss_weight", "train_samples", "validation_samples")


def _previous_evaluations(archive_root, target):
    previous, sources = set(), {}
    for name, first, last, report_key, cases_key in PRIOR_COHORTS:
        verification = archive_root / name / "verification.json"
        proof_data = verification.read_bytes()
        proof = json.loads(proof_data)
        report, report_data = _read_reference(verification, proof[report_key])
        data = json.loads(report_data)
        deals = {row["seed"] for row in data[cases_key]}
        if deals != set(range(first, last + 1)) or previous & deals:
            raise ValueError(f"earlier evaluation cohort does not match its declared deals: {name}")
        if "deals" in data and data["deals"] != sorted(deals):
            raise ValueError(f"earlier evaluation case list differs from its deal list: {name}")
        previous.update(deals)
        sources[name] = {"report": _reference(report, report_data, target),
                         "verification": _reference(verification, proof_data, target)}
    if previous.intersection(DEALS):
        raise ValueError("new deals overlap the earlier evaluation archives")
    return previous, sources


def _check_model_pair(checkpoints, target):
    control, value = MODELS
    training = [json.loads(_read_reference(target, checkpoints[name]["training"])[1]) for name in MODELS]
    if any(training[0][field] != training[1][field] for field in SHARED_TRAINING_FIELDS):
        raise ValueError("the original-comparison pair differs in its shared training settings")
    for field in ("train_seeds", "comparison_train_seeds", "validation_seeds"):
        if checkpoints[control]["data_split"][field] != checkpoints[value]["data_split"][field]:
            raise ValueError(f"the original-comparison pair differs in checkpoint split: {field}")


def run(verification, output_dir):
    target = output_dir / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    previous, sources = _previous_evaluations(verification.parent.parent, target)
    _, scorers, checkpoints, manifest, proof = _load_frozen(
        verification, target, model_names=MODELS, evaluation_deals=DEALS,
    )
    _check_model_pair(checkpoints, target)

    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_search_deal(seed, scorers, output_dir, selectors=SELECTORS))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {
        "training_manifest": manifest, "training_verification": proof, "checkpoints": checkpoints,
        "prior_evaluations": sources, "prior_archived_deal_count": len(previous), "deals": DEALS,
        "settings": {
            "direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
            "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
            "fallback_rank": 2, "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY,
            "collapse_symmetries": True, "pytorch_version": str(torch.__version__), "torch_threads": 1,
        },
        "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.training_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial fallback value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
