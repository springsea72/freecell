import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean

from compare_solver import load_seeds
from learned_policy import load_model
from learned_policy_eval import (
    BacktrackExtension,
    _backtrack_settings,
    _play_game_with_moves,
    _save_won_play_trace,
    add_backtrack_extension_argument,
)


ARMS = ("control", "candidate")
MODEL_SCORING = ("combined", "model")
SPLIT_FIELDS = ("train_seeds", "validation_seeds", "comparison_train_seeds", "value_train_seeds")
WIN_OUTCOMES = {
    (False, False): "neither", (True, False): "control_only",
    (False, True): "candidate_only", (True, True): "both",
}


def _load_checkpoint(path, device, seeds, require_holdout):
    path = Path(path)
    payload = path.read_bytes()
    checksum = sha256(payload).hexdigest()
    model = load_model(BytesIO(payload), device=device)
    split = model.metadata.get("data_split")
    seed_lists = {}
    if isinstance(split, dict):
        for field in SPLIT_FIELDS:
            values = split.get(field)
            if isinstance(values, list) and all(type(value) is int for value in values):
                seed_lists[field] = values
    overlaps = {field: sorted(seeds.intersection(values)) for field, values in seed_lists.items()}
    missing = [field for field in SPLIT_FIELDS if field not in seed_lists]
    if require_holdout and (missing or any(overlaps.values())):
        problems = [f"missing or invalid {field}" for field in missing]
        problems.extend(f"{field} overlaps {values}" for field, values in overlaps.items() if values)
        raise ValueError(f"{path}: {', '.join(problems)}")
    return model, {
        "path": str(path), "sha256": checksum, "training_seed": model.metadata.get("seed"),
        "device": str(model.device), "evaluation_seed_overlaps": overlaps, "missing_split_fields": missing,
    }


def _summarize(rows):
    games = len(rows)
    return {
        "games": games, "wins": sum(row["won"] for row in rows),
        "mean_home_cards": mean(row["home_cards"] for row in rows),
        "mean_steps": mean(row["steps"] for row in rows),
        "mean_backtracks": mean(row["backtracks"] for row in rows),
        "reasons": dict(Counter(row["reason"] for row in rows)),
    }


def compare_policies(
    seeds, control_model, candidate_model, output_dir, *, max_steps=500, max_backtracks=0,
    scoring="combined", collapse_symmetries=False, device="cpu", require_holdout=False,
    backtrack_extension: BacktrackExtension | None = None,
) -> dict:
    seeds = list(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("evaluation requires distinct integer deal seeds")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")
    backtrack_settings = _backtrack_settings(max_backtracks, backtrack_extension)
    if scoring not in MODEL_SCORING:
        raise ValueError(f"unsupported scoring mode for checkpoint comparison: {scoring}")

    models, checkpoints = {}, {}
    seed_set = set(seeds)
    for arm, path in zip(ARMS, (control_model, candidate_model), strict=True):
        models[arm], checkpoints[arm] = _load_checkpoint(path, device, seed_set, require_holdout)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    visited_identity = "symmetric" if collapse_symmetries else "exact"
    pairs = dict.fromkeys(WIN_OUTCOMES.values(), 0)
    rows = []
    for index, seed in enumerate(seeds):
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        row = {"deal_seed": seed, "run_order": list(order)}
        for arm in order:
            result, moves = _play_game_with_moves(
                seed, models[arm], max_steps=max_steps, max_backtracks=max_backtracks,
                scoring=scoring, collapse_symmetries=collapse_symmetries, backtrack_extension=backtrack_extension,
            )
            trace_path = None
            if result.won:
                path = _save_won_play_trace(
                    output_dir / arm, result, moves, max_steps=max_steps, max_backtracks=max_backtracks,
                    visited_identity=visited_identity, scoring=scoring, backtrack_extension=backtrack_extension,
                )
                trace_path = path.relative_to(output_dir).as_posix()
            row[arm] = {**asdict(result), "backtracks": result.steps - len(moves), "won_trace": trace_path}
        pairs[WIN_OUTCOMES[(row["control"]["won"], row["candidate"]["won"])]] += 1
        rows.append(row)

    report = {
        "version": 1, "deals": seeds, "checkpoints": checkpoints,
        "settings": {
            "scoring": scoring, "visited_identity": visited_identity,
            "max_steps": max_steps, **backtrack_settings, "require_holdout": require_holdout,
        },
        "summary": {arm: _summarize([row[arm] for row in rows]) for arm in ARMS},
        "paired_wins": pairs, "rows": rows,
    }
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare two FreeCell checkpoints on the same deals.")
    parser.add_argument("--control-model", type=Path, required=True)
    parser.add_argument("--candidate-model", type=Path, required=True)
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seed-start", type=int)
    seed_group.add_argument("--seed-file", type=Path)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--max-backtracks", type=int, default=0)
    add_backtrack_extension_argument(parser)
    parser.add_argument("--scoring", choices=MODEL_SCORING, default="combined")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--collapse-symmetries", action="store_true")
    parser.add_argument(
        "--require-holdout", action="store_true",
        help="Require complete checkpoint split lists that exclude every evaluation deal.",
    )
    args = parser.parse_args(argv)
    if args.seed_start is not None and (args.seed_count is None or args.seed_count < 1):
        parser.error("--seed-start requires a positive --seed-count")
    if args.seed_file is not None and args.seed_count is not None:
        parser.error("--seed-count can only be used with --seed-start")

    try:
        seeds = load_seeds(args.seed_file) if args.seed_file else range(args.seed_start, args.seed_start + args.seed_count)
        report = compare_policies(
            seeds, args.control_model, args.candidate_model, args.output_dir,
            max_steps=args.max_steps, max_backtracks=args.max_backtracks, scoring=args.scoring,
            collapse_symmetries=args.collapse_symmetries, device=args.device, require_holdout=args.require_holdout,
            backtrack_extension=BacktrackExtension(*args.extend_backtracks) if args.extend_backtracks else None,
        )
    except (OSError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
        print(f"policy comparison failed: {exc}", file=sys.stderr)
        return 1
    for arm, summary in report["summary"].items():
        print(f"{arm}: {summary['wins']}/{summary['games']} won")
    print(f"report: {args.output_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
