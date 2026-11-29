import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from os import linesep
from pathlib import Path
from statistics import mean

from artifact_integrity import file_fingerprint, manifest_file_reference, write_text_atomically
from learned_policy import load_checkpoint
from learned_policy_eval import (
    BacktrackExtension,
    _backtrack_settings,
    _fixed_backtrack_budgets,
    _play_game_with_moves,
    _save_won_play_trace,
    add_backtrack_extension_argument,
    play_game_backtrack_sweep,
)
from seed_io import load_seeds


ARMS = ("control", "candidate")
MODEL_SCORING = ("combined", "model")
SPLIT_FIELDS = ("train_seeds", "validation_seeds", "comparison_train_seeds", "value_train_seeds")
WIN_OUTCOMES = {
    (False, False): "neither", (True, False): "control_only",
    (False, True): "candidate_only", (True, True): "both",
}


def _load_checkpoint(path, device, seeds, require_holdout):
    path = Path(path)
    model, checksum = load_checkpoint(path, device=device)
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


def paired_win_statistics(pairs: dict) -> dict:
    control_only, candidate_only = pairs["control_only"], pairs["candidate_only"]
    discordant = control_only + candidate_only
    difference = candidate_only - control_only
    deals = sum(pairs.values())
    if not deals:
        raise ValueError("paired win statistics require at least one deal")

    # Under equal win rates, either arm wins each discordant pair with probability one half.
    binomial_coefficient = 1
    tail_total = 1
    for count in range(1, min(control_only, candidate_only) + 1):
        binomial_coefficient = binomial_coefficient * (discordant - count + 1) // count
        tail_total += binomial_coefficient
    exact_p_value = min(1.0, 2 * tail_total / (1 << discordant))

    return {
        "distinct_deals": deals,
        "discordant_deals": discordant,
        "candidate_minus_control_wins": difference,
        "candidate_minus_control_win_rate": difference / deals,
        "mcnemar_exact_two_sided_p_value": exact_p_value,
    }


def compare_policies(
    seeds, control_model, candidate_model, output_dir, *, max_steps=500, max_backtracks=0,
    scoring="combined", collapse_symmetries=False, device="cpu", require_holdout=False,
    backtrack_extension: BacktrackExtension | None = None, on_game_finished=None,
) -> dict:
    settings = _backtrack_settings(max_backtracks, backtrack_extension)
    reports = _compare_at_budgets(
        seeds, control_model, candidate_model, output_dir, {max_backtracks: settings}, sweep=False,
        max_steps=max_steps, scoring=scoring, collapse_symmetries=collapse_symmetries, device=device,
        require_holdout=require_holdout, backtrack_extension=backtrack_extension, on_game_finished=on_game_finished,
    )
    return reports[max_backtracks]


def compare_policy_backtrack_sweep(
    seeds, control_model, candidate_model, output_dir, budgets, *, max_steps=500,
    scoring="combined", collapse_symmetries=False, device="cpu", require_holdout=False, on_game_finished=None,
) -> dict:
    budget_settings = {budget: _backtrack_settings(budget, None) for budget in _fixed_backtrack_budgets(budgets)}
    reports = _compare_at_budgets(
        seeds, control_model, candidate_model, output_dir, budget_settings, sweep=True,
        max_steps=max_steps, scoring=scoring, collapse_symmetries=collapse_symmetries, device=device,
        require_holdout=require_holdout, on_game_finished=on_game_finished,
    )
    index = {
        "version": 1,
        "budgets": [
            {
                "max_backtracks": budget,
                "comparison": f"backtracks_{budget}/comparison.json",
                "summary": report["summary"],
                "paired_win_statistics": report["paired_win_statistics"],
            }
            for budget, report in reports.items()
        ],
    }
    write_text_atomically(Path(output_dir) / "sweep.json", json.dumps(index, indent=2) + "\n", newline=linesep)
    return index


def _compare_at_budgets(
    seeds, control_model, candidate_model, output_dir, budget_settings, *, sweep, max_steps, scoring,
    collapse_symmetries, device, require_holdout, backtrack_extension=None, on_game_finished=None,
) -> dict:
    seeds = list(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("evaluation requires distinct integer deal seeds")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")
    if scoring not in MODEL_SCORING:
        raise ValueError(f"unsupported scoring mode for checkpoint comparison: {scoring}")

    models, checkpoints = {}, {}
    seed_set = set(seeds)
    for arm, path in zip(ARMS, (control_model, candidate_model), strict=True):
        models[arm], checkpoints[arm] = _load_checkpoint(path, device, seed_set, require_holdout)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    visited_identity = "symmetric" if collapse_symmetries else "exact"
    budgets = tuple(budget_settings)
    destinations = {budget: (output_dir / f"backtracks_{budget}" if sweep else output_dir) for budget in budgets}
    if sweep:
        for path in destinations.values():
            path.mkdir()
    options = dict(max_steps=max_steps, scoring=scoring, collapse_symmetries=collapse_symmetries)
    results = {budget: [] for budget in budgets}
    for index, seed in enumerate(seeds):
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        rows = {budget: {"deal_seed": seed, "run_order": list(order)} for budget in budgets}
        for arm in order:
            if sweep:
                played = play_game_backtrack_sweep(seed, models[arm], budgets, **options)
            else:
                budget = budgets[0]
                played = {budget: _play_game_with_moves(
                    seed, models[arm], max_backtracks=budget, backtrack_extension=backtrack_extension, **options,
                )}
            for budget, (result, moves) in played.items():
                row = {**asdict(result), "backtracks": result.steps - len(moves), "won_trace": None}
                if result.won:
                    destination = destinations[budget]
                    path = _save_won_play_trace(
                        destination / arm, result, moves, max_steps=max_steps, max_backtracks=budget,
                        visited_identity=visited_identity, scoring=scoring, backtrack_extension=backtrack_extension,
                        checkpoint_sha256=checkpoints[arm]["sha256"],
                    )
                    size, digest = file_fingerprint(path)
                    row["won_trace"] = path.relative_to(destination).as_posix()
                    row["won_trace_fingerprint"] = {"bytes": size, "sha256": digest}
                rows[budget][arm] = row
        for budget, row in rows.items():
            results[budget].append(row)
        if on_game_finished is not None:
            on_game_finished(index + 1, seed)

    reports = {}
    for budget, rows in results.items():
        pairs = dict.fromkeys(WIN_OUTCOMES.values(), 0)
        for row in rows:
            pairs[WIN_OUTCOMES[(row["control"]["won"], row["candidate"]["won"])]] += 1
        path = destinations[budget] / "comparison.json"
        report = {
            "version": 1, "deals": seeds,
            "checkpoints": {
                arm: {**checkpoint, "reference": manifest_file_reference(checkpoint["path"], path)}
                for arm, checkpoint in checkpoints.items()
            },
            "settings": {
                "scoring": scoring, "visited_identity": visited_identity,
                "max_steps": max_steps, **budget_settings[budget], "require_holdout": require_holdout,
            },
            "summary": {arm: _summarize([row[arm] for row in rows]) for arm in ARMS},
            "paired_wins": pairs, "paired_win_statistics": paired_win_statistics(pairs), "rows": rows,
        }
        write_text_atomically(path, json.dumps(report, indent=2) + "\n", newline=linesep)
        reports[budget] = report
    return reports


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
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument("--max-backtracks", type=int, default=0)
    budget_group.add_argument(
        "--backtrack-budgets", type=int, nargs="+", metavar="LIMIT",
        help="Compare strictly increasing fixed backtrack limits in one rollout per checkpoint and deal.",
    )
    add_backtrack_extension_argument(parser)
    parser.add_argument("--scoring", choices=MODEL_SCORING, default="combined")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--collapse-symmetries", action="store_true")
    parser.add_argument("--progress", action="store_true", help="Show completed paired games on standard error.")
    parser.add_argument(
        "--require-holdout", action="store_true",
        help="Require complete checkpoint split lists that exclude every evaluation deal.",
    )
    args = parser.parse_args(argv)
    if args.seed_start is not None and (args.seed_count is None or args.seed_count < 1):
        parser.error("--seed-start requires a positive --seed-count")
    if args.seed_file is not None and args.seed_count is not None:
        parser.error("--seed-count can only be used with --seed-start")
    if args.backtrack_budgets is not None and args.extend_backtracks is not None:
        parser.error("--backtrack-budgets cannot be combined with --extend-backtracks")

    try:
        seeds = load_seeds(args.seed_file) if args.seed_file else range(args.seed_start, args.seed_start + args.seed_count)

        def announce_pair(index, seed):
            print(f"compared {index}/{len(seeds)} seed {seed}", file=sys.stderr, flush=True)

        inputs = (seeds, args.control_model, args.candidate_model, args.output_dir)
        options = dict(
            max_steps=args.max_steps, scoring=args.scoring,
            collapse_symmetries=args.collapse_symmetries, device=args.device, require_holdout=args.require_holdout,
            on_game_finished=announce_pair if args.progress else None,
        )
        if args.backtrack_budgets is not None:
            index = compare_policy_backtrack_sweep(*inputs, args.backtrack_budgets, **options)
        else:
            report = compare_policies(
                *inputs, max_backtracks=args.max_backtracks,
                backtrack_extension=BacktrackExtension(*args.extend_backtracks) if args.extend_backtracks else None,
                **options,
            )
    except (OSError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
        print(f"policy comparison failed: {exc}", file=sys.stderr)
        return 1
    if args.backtrack_budgets is not None:
        for entry in index["budgets"]:
            for arm, summary in entry["summary"].items():
                print(f"{entry['max_backtracks']} backtracks, {arm}: {summary['wins']}/{summary['games']} won")
        print(f"report: {args.output_dir / 'sweep.json'}")
    else:
        for arm, summary in report["summary"].items():
            print(f"{arm}: {summary['wins']}/{summary['games']} won")
        print(f"report: {args.output_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
