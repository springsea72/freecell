import argparse
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from artifact_integrity import file_fingerprint
from compare_policy import ARMS
from trace_io import moves_from_trace, verify_trace


def verify_comparison(report_path, *, reproduce_wins=False, device="cpu") -> dict:
    report_path = Path(report_path).resolve()
    report = _read_report(report_path, "policy comparison report")
    return verify_comparison_data(report, report_path.parent, reproduce_wins=reproduce_wins, device=device)


def _read_report(path, kind):
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError(f"unsupported {kind}")
    return report


def verify_comparison_data(report, directory: Path, *, reproduce_wins=False, device="cpu"):
    settings, checkpoints, deals, rows = (report.get(name) for name in ("settings", "checkpoints", "deals", "rows"))
    if not isinstance(settings, dict) or not isinstance(checkpoints, dict):
        raise ValueError("comparison report is missing settings or checkpoints")
    if (not isinstance(deals, list) or not deals or any(type(seed) is not int for seed in deals)
            or len(set(deals)) != len(deals) or not isinstance(rows, list) or len(rows) != len(deals)):
        raise ValueError("comparison report must have one row per distinct integer deal seed")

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
    for seed, row in zip(deals, rows, strict=True):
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

    files = len(ARMS) + traces
    verification = {
        "verified": not issues, "files": files, "win_traces": traces,
        "verified_files": files - len(issues), "issues": issues,
    }
    if reproduce_wins and not issues:
        verification["reproduction"] = _reproduce_wins(wins_to_reproduce, checkpoints, directory, device)
    return verification


def verify_sweep(index_path, *, reproduce_wins=False, device="cpu") -> dict:
    index_path = Path(index_path).resolve()
    directory = index_path.parent
    index = _read_report(index_path, "policy comparison sweep")
    budgets = index.get("budgets")
    if not isinstance(budgets, list) or not budgets:
        raise ValueError("policy sweep has no budgets")
    previous = -1
    checks = []
    sweep_identity = None
    for entry in budgets:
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
        try:
            report = _read_report(path, "policy comparison report")
            settings = report.get("settings")
            if (not isinstance(settings, dict) or type(settings.get("max_backtracks")) is not int
                    or settings["max_backtracks"] != budget or "backtrack_extension" in settings):
                raise ValueError("comparison settings do not match the sweep budget")
            for field in ("summary", "paired_win_statistics"):
                if not isinstance(entry.get(field), dict) or entry[field] != report.get(field):
                    raise ValueError(f"comparison {field} does not match the sweep index")
            result = verify_comparison_data(report, path.parent, reproduce_wins=reproduce_wins, device=device)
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
    if (trace["seed"] != seed or not isinstance(policy, dict)
            or any(policy.get(name) != value for name, value in expected.items())
            or policy.get("scoring", "combined") != settings.get("scoring")):
        return "trace_metadata_mismatch"
    return None


def _reproduce_wins(wins, checkpoints, directory, device):
    from replay import reproduce_policy

    checks = []
    for arm, seed, path, result in wins:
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a FreeCell policy comparison and its winning traces.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path)
    source.add_argument("--sweep", type=Path, help="Verify all comparison reports referenced by a sweep index.")
    parser.add_argument("--reproduce-wins", action="store_true", help="Also rerun the model for each verified win.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Device for --reproduce-wins, default CPU.")
    args = parser.parse_args(argv)
    if args.device is not None and not args.reproduce_wins:
        parser.error("--device requires --reproduce-wins")
    action, path = (verify_sweep, args.sweep) if args.sweep is not None else (verify_comparison, args.report)
    try:
        result = action(path, reproduce_wins=args.reproduce_wins, device=args.device or "cpu")
    except (OSError, ValueError) as exc:
        print(f"failed to verify policy comparison: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if _matches(result) else 1


def _matches(result):
    reproduction = result.get("reproduction")
    return (result["verified"] and result.get("matched", True)
            and (reproduction is None or reproduction["matched"] == reproduction["traces"]))


if __name__ == "__main__":
    sys.exit(main())
