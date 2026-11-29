import argparse
import json
import re
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError

from artifact_integrity import file_fingerprint, manifest_file_reference, same_file_path
from compare_policy import ARMS, MODEL_SCORING
from dataset_jsonl import write_json
from learned_policy import load_checkpoint
from learned_policy_eval import BacktrackExtension, _backtrack_settings, _play_game_with_moves
from trace_io import moves_from_trace, verify_trace


def verify_comparison(
    report_path, *, reproduce_wins=False, reproduce_all_games=False, device="cpu", on_progress=None, _inputs=None,
) -> dict:
    report_path = Path(report_path).resolve()
    report = _read_comparison(report_path, _inputs)
    return verify_comparison_data(
        report, report_path.parent, reproduce_wins=reproduce_wins, reproduce_all_games=reproduce_all_games, device=device,
        on_progress=on_progress,
    )


def _read_report(path, kind, inputs):
    if inputs is not None:
        inputs.setdefault(path, None)
    content = path.read_bytes()
    if inputs is not None:
        fingerprint = (len(content), sha256(content).hexdigest())
        if inputs[path] not in (None, fingerprint):
            raise ValueError(f"source report changed while it was being verified: {path}")
        inputs[path] = fingerprint
    report = json.loads(content.decode("utf-8"))
    if not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError(f"unsupported {kind}")
    return report


def _read_comparison(path, inputs):
    report = _read_report(path, "policy comparison report", inputs)
    if inputs is not None:
        # Protect references even if a later sweep setting or summary check fails.
        for artifact in comparison_artifact_paths(report, path.parent):
            inputs.setdefault(artifact, None)
    return report


def comparison_artifact_paths(report, directory):
    checkpoints = report.get("checkpoints")
    if isinstance(checkpoints, dict):
        for arm in ARMS:
            checkpoint = checkpoints.get(arm)
            if not isinstance(checkpoint, dict):
                continue
            reference = checkpoint.get("reference")
            if _is_path_reference(reference):
                yield (directory / reference).resolve()
            elif _is_path_reference(checkpoint.get("path")):
                # Older comparisons stored the checkpoint argument relative to the working directory.
                yield Path(checkpoint["path"]).resolve()

    rows = report.get("rows")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            for arm in ARMS:
                result = row.get(arm)
                reference = result.get("won_trace") if isinstance(result, dict) else None
                if _is_path_reference(reference):
                    yield (directory / reference).resolve()


def _is_path_reference(value):
    return isinstance(value, str) and bool(value) and "\0" not in value


def verify_comparison_data(
    report, directory: Path, *, reproduce_wins=False, reproduce_all_games=False, device="cpu", on_progress=None,
):
    if reproduce_wins and reproduce_all_games:
        raise ValueError("select only one policy reproduction mode")
    settings, checkpoints, deals, rows = (report.get(name) for name in ("settings", "checkpoints", "deals", "rows"))
    if not isinstance(settings, dict) or not isinstance(checkpoints, dict):
        raise ValueError("comparison report is missing settings or checkpoints")
    if (not isinstance(deals, list) or not deals or any(type(seed) is not int for seed in deals)
            or len(set(deals)) != len(deals) or not isinstance(rows, list) or len(rows) != len(deals)):
        raise ValueError("comparison report must have one row per distinct integer deal seed")

    if on_progress is not None:
        on_progress("checking checkpoints and traces")
    issues = []
    for arm in ARMS:
        checkpoint = checkpoints.get(arm)
        reference = checkpoint.get("reference") if isinstance(checkpoint, dict) else None
        if not isinstance(reference, str) or not reference:
            raise ValueError(f"missing portable checkpoint reference for {arm}")
        checksum = _read_digest(checkpoint)
        issue = {"role": "checkpoint", "arm": arm, "path": reference}
        try:
            _, actual = file_fingerprint(directory / reference)
        except FileNotFoundError:
            issues.append({**issue, "reason": "missing"})
        except OSError:
            issues.append({**issue, "reason": "unreadable"})
        else:
            if checksum != actual:
                issues.append({**issue, "reason": "content_mismatch"})

    traces = 0
    wins_to_reproduce = []
    for index, (seed, row) in enumerate(zip(deals, rows, strict=True), start=1):
        if not isinstance(row, dict) or type(row.get("deal_seed")) is not int or row["deal_seed"] != seed:
            raise ValueError(f"comparison row does not match deal seed {seed}")
        for arm in ARMS:
            result = row.get(arm)
            if not isinstance(result, dict) or type(result.get("won")) is not bool:
                raise ValueError(f"missing {arm} result for deal seed {seed}")
            if not result["won"]:
                if result.get("won_trace") is not None:
                    raise ValueError(f"non-winning {arm} result has a trace for deal seed {seed}")
                continue
            traces += 1
            reference = result.get("won_trace")
            if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
                raise ValueError(f"missing relative trace reference for {arm}, deal seed {seed}")
            path = (directory / reference).resolve()
            if directory not in path.parents:
                raise ValueError(f"trace reference escapes comparison directory: {reference}")
            reason = _inspect_trace(path, seed, result, checkpoints[arm]["sha256"], settings)
            if reason is not None:
                issues.append({"role": "trace", "arm": arm, "deal_seed": seed, "path": reference, "reason": reason})
            elif reproduce_wins:
                wins_to_reproduce.append((arm, seed, path, result))
        if on_progress is not None:
            on_progress(f"checked {index}/{len(deals)} seed {seed}")

    files = len(ARMS) + traces
    verification = {
        "verified": not issues, "files": files, "win_traces": traces,
        "verified_files": files - len(issues), "issues": issues,
    }
    if reproduce_wins and not issues:
        verification["reproduction"] = _reproduce_wins(wins_to_reproduce, checkpoints, directory, device, on_progress)
    if reproduce_all_games and not issues:
        verification["game_reproduction"] = _reproduce_games(rows, checkpoints, settings, directory, device, on_progress)
    return verification


def verify_sweep(
    index_path, *, reproduce_wins=False, reproduce_all_games=False, device="cpu", on_progress=None, _inputs=None,
) -> dict:
    index_path = Path(index_path).resolve()
    directory = index_path.parent
    index = _read_report(index_path, "policy comparison sweep", _inputs)
    budgets = index.get("budgets")
    if not isinstance(budgets, list) or not budgets:
        raise ValueError("policy sweep has no budgets")
    previous = -1
    checks = []
    sweep_identity = None
    for index, entry in enumerate(budgets, start=1):
        budget = entry.get("max_backtracks") if isinstance(entry, dict) else None
        if type(budget) is not int or budget <= previous:
            raise ValueError("policy sweep budgets must be non-negative and strictly increasing")
        previous = budget
        reference = entry.get("comparison")
        if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
            raise ValueError(f"missing relative comparison reference for budget {budget}")
        path = (directory / reference).resolve()
        if directory not in path.parents:
            raise ValueError(f"comparison reference escapes sweep directory: {reference}")
        check = {"max_backtracks": budget, "comparison": reference, "verified": False}
        checks.append(check)
        prefix = f"budget {budget} ({index}/{len(budgets)})"

        def budget_progress(message):
            on_progress(f"{prefix} {message}")

        if on_progress is not None:
            budget_progress("checking report")
        try:
            report = _read_comparison(path, _inputs)
            settings = report.get("settings")
            if (not isinstance(settings, dict) or type(settings.get("max_backtracks")) is not int
                    or settings["max_backtracks"] != budget or "backtrack_extension" in settings):
                raise ValueError("comparison settings do not match the sweep budget")
            for field in ("summary", "paired_win_statistics"):
                if not isinstance(entry.get(field), dict) or entry[field] != report.get(field):
                    raise ValueError(f"comparison {field} does not match the sweep index")
            result = verify_comparison_data(
                report, path.parent, reproduce_wins=reproduce_wins, reproduce_all_games=reproduce_all_games, device=device,
                on_progress=budget_progress if on_progress is not None else None,
            )
            identity = (
                report["deals"], {name: value for name, value in settings.items() if name != "max_backtracks"},
                tuple(report["checkpoints"][arm]["sha256"] for arm in ARMS),
            )
            if sweep_identity is not None and identity != sweep_identity:
                raise ValueError("comparison uses different deals, models, or settings from the sweep")
            sweep_identity = identity
        except (OSError, ValueError) as exc:
            check["error"] = str(exc)
            continue
        check["verified"] = result["verified"]
        check["result"] = result
    return {
        "verified": all(check["verified"] for check in checks),
        "matched": all(check["verified"] and _matches(check["result"]) for check in checks),
        "verified_budgets": sum(check["verified"] for check in checks),
        "budgets": checks,
    }


def _read_digest(record):
    digest = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("comparison report has a missing or invalid SHA-256 fingerprint")
    return digest


def _load_verified_trace(path, result):
    fingerprint = result.get("won_trace_fingerprint")
    digest = _read_digest(fingerprint)
    size = fingerprint.get("bytes")
    if type(size) is not int or size < 0:
        raise ValueError(f"invalid byte count for trace: {path}")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "unreadable"
    if len(data) != size or sha256(data).hexdigest() != digest:
        return None, "content_mismatch"

    try:
        trace = json.loads(data.decode("utf-8"))
    except ValueError:
        return None, "invalid_trace"
    if not verify_trace(trace):
        return None, "invalid_trace"
    return trace, None


def _inspect_trace(path, seed, result, model_digest, settings):
    trace, reason = _load_verified_trace(path, result)
    if reason is not None:
        return reason
    policy = trace.get("policy_play")
    expected = {
        "checkpoint_sha256": model_digest, "played_steps": result.get("steps"), "backtracks": result.get("backtracks"),
        **{name: settings.get(name) for name in ("max_steps", "max_backtracks", "visited_identity", "backtrack_extension")},
    }
    if (trace["seed"] != seed or not isinstance(policy, dict) or "intervention" in policy
            or any(policy.get(name) != value for name, value in expected.items())
            or policy.get("scoring", "combined") != settings.get("scoring")):
        return "trace_metadata_mismatch"
    return None


def _reproduce_wins(wins, checkpoints, directory, device, on_progress):
    from replay import reproduce_policy

    checks = []
    for index, (arm, seed, path, result) in enumerate(wins, start=1):
        if on_progress is not None:
            on_progress(f"replaying win {index}/{len(wins)} {arm} seed {seed}")
        check = {"arm": arm, "deal_seed": seed, "path": result["won_trace"], "same_path": False, "same_counts": False}
        checks.append(check)
        trace, reason = _load_verified_trace(path, result)
        if reason is not None:
            check["reason"] = reason
            continue
        try:
            replayed, moves = reproduce_policy(trace, directory / checkpoints[arm]["reference"], device=device)
        except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as exc:
            check["reason"] = "reproduction_failed"
            check["detail"] = str(exc)
            continue
        check["same_path"] = replayed.won and moves == moves_from_trace(trace)
        check["same_counts"] = replayed.steps == result["steps"] and replayed.steps - len(moves) == result["backtracks"]
    return {"traces": len(checks), "matched": sum(item["same_path"] and item["same_counts"] for item in checks), "results": checks}


def _recorded_play_options(settings):
    max_steps = settings.get("max_steps")
    identity, scoring = settings.get("visited_identity"), settings.get("scoring")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("comparison report requires a non-negative max_steps")
    if identity not in ("exact", "symmetric") or scoring not in MODEL_SCORING:
        raise ValueError("comparison report requires a valid visited identity and model scoring mode")
    max_backtracks = settings.get("max_backtracks")
    extension = None
    if "backtrack_extension" in settings:
        rules = settings["backtrack_extension"]
        if not isinstance(rules, dict):
            raise ValueError("comparison report has invalid backtrack extension settings")
        extension = BacktrackExtension(max_backtracks, rules.get("min_home_cards"))
        max_backtracks = rules.get("initial_max_backtracks")
    _backtrack_settings(max_backtracks, extension)
    return {"max_steps": max_steps, "max_backtracks": max_backtracks, "collapse_symmetries": identity == "symmetric",
            "scoring": scoring, "backtrack_extension": extension}


def _reproduce_games(rows, checkpoints, settings, directory, device, on_progress):
    options = _recorded_play_options(settings)
    issues = []
    matched = 0
    for arm in ARMS:
        checkpoint = checkpoints[arm]
        if on_progress is not None:
            on_progress(f"loading {arm} checkpoint")
        try:
            bundle, _ = load_checkpoint(directory / checkpoint["reference"], device=device, expected_sha256=checkpoint["sha256"])
        except (OSError, ValueError, RuntimeError, ModuleNotFoundError, EOFError, UnpicklingError, KeyError, TypeError) as exc:
            issues.append({"arm": arm, "reason": "checkpoint_load_failed", "detail": str(exc)})
            continue
        for index, row in enumerate(rows, start=1):
            seed = row["deal_seed"]
            issue = _compare_reproduced_game(seed, bundle, row[arm], directory, options)
            if issue is None:
                matched += 1
            else:
                issues.append({"arm": arm, "deal_seed": seed, **issue})
            if on_progress is not None:
                on_progress(f"replayed {arm} {index}/{len(rows)} seed {seed}")
    return {"games": len(ARMS) * len(rows), "matched": matched, "issues": issues}


def _compare_reproduced_game(seed, bundle, expected, directory, options):
    try:
        played, moves = _play_game_with_moves(seed, bundle, **options)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"reason": "reproduction_failed", "detail": str(exc)}

    actual = {**asdict(played), "backtracks": played.steps - len(moves)}
    differences = {field: {"expected": expected.get(field), "actual": value} for field, value in actual.items()
                   if type(expected.get(field)) is not type(value) or expected[field] != value}
    if expected["won"]:
        reference = expected["won_trace"]
        trace, reason = _load_verified_trace(directory / reference, expected)
        if reason is not None or moves != moves_from_trace(trace):
            return {"reason": reason or "path_mismatch", "path": reference, "differences": differences}
    if differences:
        return {"reason": "result_mismatch", "differences": differences}
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a FreeCell policy comparison and its winning traces.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path)
    source.add_argument("--sweep", type=Path, help="Verify all comparison reports referenced by a sweep index.")
    parser.add_argument("--output", type=Path, help="Save the verification and source fingerprints as JSON.")
    parser.add_argument("--progress", action="store_true", help="Show verification and reproduction progress on standard error.")
    reproduction = parser.add_mutually_exclusive_group()
    reproduction.add_argument("--reproduce-wins", action="store_true", help="Also rerun the model for each verified win.")
    reproduction.add_argument("--reproduce-all-games", action="store_true", help="Rerun both models on every archived deal.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Device for reproduction, default CPU.")
    args = parser.parse_args(argv)
    if args.device is not None and not (args.reproduce_wins or args.reproduce_all_games):
        parser.error("--device requires a reproduction mode")

    def show_progress(message):
        print(message, file=sys.stderr, flush=True)

    action, path = (verify_sweep, args.sweep) if args.sweep is not None else (verify_comparison, args.report)
    try:
        options = {"reproduce_wins": args.reproduce_wins, "reproduce_all_games": args.reproduce_all_games,
                   "device": args.device or "cpu", "on_progress": show_progress if args.progress else None}
        if args.output is None:
            result = action(path, **options)
        else:
            path, output = path.resolve(), args.output.resolve()
            if same_file_path(path, output):
                raise ValueError("verification output must differ from every archive input")
            inputs = {}
            result = action(path, _inputs=inputs, **options)
            _write_verification_record(output, path, args, inputs, result)
    except (OSError, ValueError) as exc:
        print(f"failed to verify policy comparison: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if _matches(result) else 1


def _write_verification_record(output, source, args, inputs, result):
    if any(same_file_path(output, path) for path in inputs):
        raise ValueError("verification output must differ from every archive input")
    reports = {}
    for path, fingerprint in inputs.items():
        if fingerprint is not None:
            if file_fingerprint(path) != fingerprint:
                raise ValueError(f"source report changed while it was being verified: {path}")
            size, digest = fingerprint
            reports[path] = {"path": manifest_file_reference(path, output), "size_bytes": size, "sha256": digest}

    source_kind = "sweep" if args.sweep is not None else "report"
    mode = "replay"
    if args.reproduce_all_games:
        mode = "reproduce_all_games"
    elif args.reproduce_wins:
        mode = "reproduce_wins"
    write_json(output, {
        "version": 1,
        "source": {"kind": source_kind, **reports.pop(source)},
        "reports": list(reports.values()),
        "mode": mode,
        "device": (args.device or "cpu") if mode != "replay" else None,
        "matched": _matches(result),
        **result,
    })


def _matches(result):
    reproduction = result.get("reproduction")
    games = result.get("game_reproduction")
    return (result["verified"] and result.get("matched", True)
            and (reproduction is None or reproduction["matched"] == reproduction["traces"])
            and (games is None or games["matched"] == games["games"]))


if __name__ == "__main__":
    sys.exit(main())
