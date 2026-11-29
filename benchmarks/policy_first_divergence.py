"""Swap the first differing move in an exact, zero-backtrack policy comparison."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import learned_policy_eval as policy
from compare_policy import ARMS
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from game_model import FreeCellGame
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from main import describe_move
from trace_io import load_trace, move_to_dict, moves_from_trace
from verify_policy_comparison import _recorded_play_options, verify_comparison_data


def _reproduce_original(seed, row, directory, bundles, options):
    paths = {}
    for arm in ARMS:
        expected = row[arm]
        result, moves = policy._play_game_with_moves(seed, bundles[arm], **options)
        actual = {**asdict(result), "backtracks": result.steps - len(moves)}
        if any(expected.get(field) != value for field, value in actual.items()):
            raise ValueError(f"seed {seed}, {arm}: original play counts no longer match")
        if result.won and moves != moves_from_trace(load_trace(directory / expected["won_trace"])):
            raise ValueError(f"seed {seed}, {arm}: original winning path no longer matches")
        paths[arm] = moves
    return paths


def _visit_path(seed, moves):
    game = FreeCellGame(seed=seed)
    visited = {game.state_key()}
    for move in moves:
        if not game.apply_move(move) or game.state_key() in visited:
            raise ValueError(f"seed {seed}: illegal or repeated position in zero-backtrack path")
        visited.add(game.state_key())
    return game, visited


def _move_rankings(game, visited, chosen, bundles):
    legal_moves = game.generate_legal_moves()
    game_key = game.state_key()
    eligible = set()
    for move in legal_moves:
        successor = game.clone()
        if successor.apply_move(move) and successor.state_key() not in visited:
            eligible.add(move)

    rankings = {}
    for arm, bundle in bundles.items():
        scorer = prepare_legal_move_scorer(bundle, "cpu")
        scored = dict(scorer(game, legal_moves, state_key=game_key))
        model_order = sorted(scored, key=scored.__getitem__, reverse=True)
        combined_order = list(policy._ranked_moves(
            game, bundle, "cpu", "combined", legal_moves=legal_moves,
            score_moves=scorer, game_key=game_key,
        ))
        eligible_order = [move for move in combined_order if move in eligible]
        if not eligible_order or eligible_order[0] != chosen[arm]:
            raise ValueError(f"{arm}: ranking and visited history do not reproduce the original choice")
        rankings[arm] = {
            label: {
                "model_score": scored[move],
                "combined_score": policy._reranked_score(game, move, scored[move]),
                "model_rank": model_order.index(move) + 1,
                "combined_rank": combined_order.index(move) + 1,
                "eligible_rank": eligible_order.index(move) + 1,
            }
            for label, move in chosen.items()
        }
    return len(legal_moves), len(eligible), rankings


def _play_with_swap(seed, bundle, options, prefix, intervention):
    result, moves = policy._play_game_with_moves(seed, bundle, **options, intervention=intervention)
    if moves[:intervention.step] != [*prefix, intervention.move]:
        raise ValueError(f"seed {seed}: replay did not apply exactly one swap after the shared prefix")
    game, visited = _visit_path(seed, moves)
    if (result.steps != len(moves) or result.visited_states != len(visited) or result.won != game.is_won()
            or result.home_cards != sum(map(len, game.home_cells.values()))):
        raise ValueError(f"seed {seed}: swapped path does not match its terminal counts")
    return result, moves


def _record_path(result, moves):
    return {**result, "moves": [move_to_dict(move) for move in moves]}


def _diagnose(row, directory, bundles, options, *, on_swapped_win=None):
    seed = row["deal_seed"]
    paths = _reproduce_original(seed, row, directory, bundles, options)
    control_path, candidate_path = (paths[arm] for arm in ARMS)
    first_difference = next(
        (index for index, pair in enumerate(zip(control_path, candidate_path)) if pair[0] != pair[1]), None,
    )
    original = {arm: _record_path(row[arm], moves) for arm, moves in paths.items()}
    if first_difference is None:
        if control_path != candidate_path:
            raise ValueError(f"seed {seed}: one model stopped at a common position with an available next move")
        return {
            "seed": seed, "common_prefix_steps": len(control_path), "first_different_step": None,
            "original": original, "swapped": None,
        }
    prefix = control_path[:first_difference]
    chosen = {arm: paths[arm][first_difference] for arm in ARMS}
    game, visited = _visit_path(seed, prefix)
    legal_count, eligible_count, rankings = _move_rankings(game, visited, chosen, bundles)

    swapped = {}
    for arm, other in (ARMS, ARMS[::-1]):
        intervention = policy.PolicyIntervention(first_difference + 1, chosen[other])
        result, moves = _play_with_swap(seed, bundles[arm], options, prefix, intervention)
        if result.won and on_swapped_win is not None:
            on_swapped_win(arm, result, moves, intervention)
        swapped[arm] = {"first_move_from": other, **_record_path(asdict(result), moves)}
    return {
        "seed": seed,
        "common_prefix_steps": len(prefix),
        "first_different_step": len(prefix) + 1,
        "remaining_steps_including_swap": options["max_steps"] - len(prefix),
        "visited_before_swap": len(visited),
        "board": state_to_dict(game),
        "legal_actions": legal_count,
        "unvisited_actions": eligible_count,
        "choices": {arm: {**move_to_dict(move), "description": describe_move(game, move)} for arm, move in chosen.items()},
        "rankings": rankings,
        "original": original,
        "swapped": swapped,
    }


def _summarize_play(records):
    home = [record["home_cards"] for record in records]
    return {
        "games": len(records),
        "wins": sum(record["won"] for record in records),
        "mean_home_cards": mean(home) if home else None,
        "reasons": dict(Counter(record["reason"] for record in records)),
    }


def _summarize_cases(cases):
    swapped_cases = [case for case in cases if case["swapped"] is not None]
    steps = [case["first_different_step"] for case in swapped_cases]
    arms = {}
    for arm in ARMS:
        before = [case["original"][arm] for case in swapped_cases]
        after = [case["swapped"][arm] for case in swapped_cases]
        pairs = list(zip(before, after, strict=True))
        home_delta = [changed["home_cards"] - original["home_cards"] for original, changed in pairs]
        reasons = Counter((original["reason"], changed["reason"]) for original, changed in pairs)
        arms[arm] = {
            "original_all": _summarize_play([case["original"][arm] for case in cases]),
            "original_swapped_deals": _summarize_play(before),
            "after_swap": _summarize_play(after),
            "wins_gained": sum(not original["won"] and changed["won"] for original, changed in pairs),
            "wins_lost": sum(original["won"] and not changed["won"] for original, changed in pairs),
            "mean_home_card_delta": mean(home_delta) if home_delta else None,
            "home_cards_increased": sum(delta > 0 for delta in home_delta),
            "home_cards_unchanged": sum(delta == 0 for delta in home_delta),
            "home_cards_decreased": sum(delta < 0 for delta in home_delta),
            "reason_transitions": [
                {"original": original, "after_swap": changed, "games": count}
                for (original, changed), count in sorted(reasons.items())
            ],
        }
    return {
        "deals": len(cases),
        "identical_paths": len(cases) - len(steps),
        "divergent_paths": len(steps),
        "first_different_step": {"min": min(steps), "median": median(steps), "max": max(steps)} if steps else None,
        "arms": arms,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Paired comparison.json with portable references")
    deals = parser.add_mutually_exclusive_group(required=True)
    deals.add_argument("--seeds", type=int, nargs="+", help="Deal seeds to diagnose")
    deals.add_argument("--all-deals", action="store_true", help="Diagnose all deals in report order")
    parser.add_argument("--save-swapped-wins", type=Path, help="Save intervention wins to a new directory by arm")
    args = parser.parse_args(argv)

    try:
        source_bytes = args.report.read_bytes()
        report = json.loads(source_bytes)
        if not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1:
            raise ValueError("unsupported policy comparison report")
        directory = args.report.resolve().parent
        verification = verify_comparison_data(report, directory)
        if not verification["verified"]:
            raise ValueError(f"comparison archive verification failed: {verification['issues']}")
        options = _recorded_play_options(report["settings"])
        if (options["max_backtracks"] or options["backtrack_extension"] is not None
                or options["collapse_symmetries"] or options["scoring"] != "combined"):
            raise ValueError("requires exact positions, combined scoring and zero backtracks")
        rows = {row["deal_seed"]: row for row in report["rows"]}
        seeds = report["deals"] if args.all_deals else args.seeds
        if len(set(seeds)) != len(seeds) or not set(seeds).issubset(rows):
            raise ValueError("provide distinct deal seeds present in the comparison report")

        torch = _import_torch()
        torch.set_num_threads(1)
        bundles = {}
        for arm in ARMS:
            checkpoint = report["checkpoints"][arm]
            bundles[arm], _ = load_checkpoint(
                directory / checkpoint["reference"], device="cpu", expected_sha256=checkpoint["sha256"],
            )
        on_swapped_win = None
        if args.save_swapped_wins is not None:
            args.save_swapped_wins.mkdir(parents=True, exist_ok=False)

            def on_swapped_win(arm, result, moves, intervention):
                policy._save_won_play_trace(
                    args.save_swapped_wins / arm, result, moves, max_steps=options["max_steps"], max_backtracks=0,
                    visited_identity="exact", scoring="combined", checkpoint_sha256=report["checkpoints"][arm]["sha256"],
                    intervention=intervention,
                )

        results = [_diagnose(rows[seed], directory, bundles, options, on_swapped_win=on_swapped_win) for seed in seeds]
    except (OSError, ValueError, KeyError, ModuleNotFoundError, RuntimeError) as exc:
        print(f"diagnosis failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({
        "source": {"path": str(args.report), "size_bytes": len(source_bytes), "sha256": sha256(source_bytes).hexdigest()},
        "checkpoints": report["checkpoints"],
        "settings": report["settings"],
        "device": "cpu", "pytorch_version": torch.__version__, "pytorch_threads": torch.get_num_threads(),
        "summary": _summarize_cases(results),
        "cases": results,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
