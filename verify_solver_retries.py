import argparse
import json
import sys
from pathlib import Path

from artifact_integrity import file_fingerprint, manifest_file_reference
from compare_solver_retries import _search, _search_prefix, _summarize, _trace_moves, _trace_stage_settings
from dataset_jsonl import write_json
from game_model import FreeCellGame
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY
from trace_io import load_trace, moves_from_trace, trace_search_start_step, verify_trace


def _validate_settings(report, *, allow_trace_free=False):
    if not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError("unsupported retry comparison report")
    saved_traces = report.get("saved_traces", False)
    if type(saved_traces) is not bool:
        raise ValueError("invalid saved_traces flag in retry report")
    if not saved_traces and not allow_trace_free:
        raise ValueError("expected a retry comparison report produced with --save-traces")
    first, total, retry, depth = (report.get(key) for key in ("first_nodes", "total_nodes", "retry_nodes", "max_depth"))
    if (any(type(budget) is not int for budget in (first, total, retry, depth)) or not 0 < first < total
            or retry != total - first or depth < 0 or report.get("collapse_symmetries") is not True
            or report.get("retry_priority") != BURIED_FIRST_SEARCH_PRIORITY):
        raise ValueError("invalid retry comparison search settings")
    extra = report.get("additional_priority_retry_budgets", [])
    if (not isinstance(extra, list) or any(type(budget) is not int or budget <= 0 for budget in extra)
            or extra != sorted(set(extra)) or retry in extra):
        raise ValueError("invalid additional retry budgets")
    return extra


def _verify_trace(directory, report, game, stage, budget, priority, reproduce):
    reference = stage.get("trace")
    relative = reference.get("path") if isinstance(reference, dict) else None
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("missing relative trace reference")
    path = (directory / relative).resolve()
    if directory not in path.parents:
        raise ValueError(f"trace reference escapes the report directory: {relative}")
    size, digest = reference.get("size_bytes"), reference.get("sha256")
    if type(size) is not int or file_fingerprint(path) != (size, digest):
        raise ValueError(f"trace size or SHA-256 mismatch: {relative}")
    trace = load_trace(path)
    if not verify_trace(trace):
        raise ValueError(f"trace cannot be replayed to a win: {relative}")
    moves = moves_from_trace(trace)
    if (trace["seed"] != game["seed"] or type(trace.get("max_nodes")) is not int or trace["max_nodes"] != budget
            or type(trace.get("max_depth")) is not int or trace["max_depth"] != report["max_depth"]
            or trace.get("collapse_symmetries") is not True or type(stage.get("prefix_length")) is not int
            or trace.get("search_priority", DEFAULT_SEARCH_PRIORITY) != priority
            or trace_search_start_step(trace, len(moves)) != stage["prefix_length"]
            or moves != _trace_moves(game, stage) or trace.get("reason") != stage["reason"]):
        raise ValueError(f"trace settings or moves differ from the report: {relative}")

    counters = ("explored_nodes", "generated_nodes", "max_frontier")
    expected_stats = {"path_length": len(moves), **{key: stage[key] for key in counters}}
    stats = trace.get("stats")
    if (not isinstance(stats, dict) or any(type(value) is not int or type(stats.get(key)) is not int
                                          or stats[key] != value for key, value in expected_stats.items())):
        raise ValueError(f"trace counters differ from the report: {relative}")
    if reproduce is not None:
        result = reproduce(trace)
        if (not result.solved or result.moves != moves or result.reason != stage["reason"]
                or any(getattr(result, key) != stage[key] for key in (*counters, "expanded_nodes"))):
            raise ValueError(f"reproduced moves or counters differ from the report: {relative}")


def _verify_reproduced_search(report, game, stage, budget, priority, *, allow_legacy_counts=False):
    result = _search(
        FreeCellGame(seed=game["seed"]), budget, report["max_depth"],
        search_priority=priority, prefix=_search_prefix(game, stage),
    )
    result.pop("elapsed_seconds")
    if allow_legacy_counts and "expanded_nodes" not in stage:
        result.pop("expanded_nodes")
    differences = [key for key, value in result.items() if stage.get(key) != value]
    if differences:
        raise ValueError(f"reproduced search differs in {', '.join(differences)}")


def verify_retry_report(path, *, reproduce_search=False, reproduce_all_searches=False, on_game_finished=None):
    path = Path(path).resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    budgets = _validate_settings(report, allow_trace_free=reproduce_all_searches)
    archived = report.get("saved_traces") is True
    games = report.get("games")
    if not isinstance(games, list) or any(not isinstance(game, dict) or type(game.get("seed")) is not int for game in games):
        raise ValueError("retry report must contain a list of games with integer seeds")
    stages = _trace_stage_settings(report)
    reproduce = None
    if archived and (reproduce_search or reproduce_all_searches):
        from replay import reproduce_search as reproduce

    issues = []
    traces = verified = 0
    reproduced_records = reproduced_failures = 0
    for index, game in enumerate(games, start=1):
        if game["single"] is None or game["first"] is None:
            raise ValueError(f"missing primary search for seed {game['seed']}")
        for name, (budget, priority) in stages.items():
            stage = game[name]
            if stage is None:
                continue
            if not isinstance(stage, dict) or type(stage.get("solved")) is not bool:
                raise ValueError(f"invalid {name} stage for seed {game['seed']}")
            if stage["solved"] and archived:
                traces += 1
                try:
                    _verify_trace(path.parent, report, game, stage, budget, priority, reproduce)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    issues.append({"seed": game["seed"], "stage": name, "reason": str(exc)})
                else:
                    verified += 1
            elif stage.get("trace") is not None:
                reason = "non-winning stage has a trace" if not stage["solved"] else "trace archive flag is missing"
                issues.append({"seed": game["seed"], "stage": name, "reason": reason})
            elif reproduce_all_searches:
                try:
                    _verify_reproduced_search(report, game, stage, budget, priority, allow_legacy_counts=not archived)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    issues.append({"seed": game["seed"], "stage": name, "reason": str(exc)})
                else:
                    reproduced_records += 1
                    reproduced_failures += not stage["solved"]
        if on_game_finished is not None:
            on_game_finished(index, len(games), game["seed"])
    summary = _summarize(games, report.get("model") is not None, budgets)
    reported_summary = report.get("summary")
    if not archived and isinstance(reported_summary, dict):
        for name, item in summary.items():
            recorded = reported_summary.get(name)
            if item["expanded_nodes"] is None and isinstance(recorded, dict) and "expanded_nodes" not in recorded:
                del item["expanded_nodes"]
    if summary != reported_summary:
        issues.append({"reason": "summary differs from the game records"})
    result = {
        "verified": not issues, "games": len(games), "winning_traces": traces,
        "verified_traces": verified, "reproduced_traces": verified if reproduce is not None else 0, "issues": issues,
    }
    if reproduce_all_searches:
        result["reproduced_searches"] = verified + reproduced_records
        result["reproduced_failures"] = reproduced_failures
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a solver retry report and its archived winning traces.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Save the verification and source report fingerprint as JSON.")
    parser.add_argument("--progress", action="store_true", help="Show checked game counts on standard error.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reproduce-search", action="store_true", help="Repeat each winning search and compare its results.")
    mode.add_argument(
        "--reproduce-all-searches", action="store_true",
        help="Repeat every solver search, including reports without archived traces.",
    )
    args = parser.parse_args(argv)

    def show_progress(index, total, seed):
        print(f"checked {index}/{total} seed {seed}", file=sys.stderr, flush=True)

    try:
        if args.output is not None:
            if args.report.resolve() == args.output.resolve():
                raise ValueError("verification output must differ from the source report")
            fingerprint = file_fingerprint(args.report)
        result = verify_retry_report(
            args.report, reproduce_search=args.reproduce_search, reproduce_all_searches=args.reproduce_all_searches,
            on_game_finished=show_progress if args.progress else None,
        )
        if args.output is not None:
            if file_fingerprint(args.report) != fingerprint:
                raise ValueError("source report changed while it was being verified")
            size, digest = fingerprint
            mode = "replay"
            if args.reproduce_all_searches:
                mode = "all_searches"
            elif args.reproduce_search:
                mode = "winning_searches"
            write_json(args.output, {
                "report": {"path": manifest_file_reference(args.report, args.output), "size_bytes": size, "sha256": digest},
                "mode": mode,
                **result,
            })
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"retry archive verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
