"""Verify real autoplay and interactive hint commands against the staged-search archive."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import manifest_file_reference
from benchmarks.rank_divergent_successors import _fingerprint
from benchmarks.search_all_divergent_successors import _read_reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from main import describe_move
from replay import reproduce_search
from session_io import load_session, session_moves
from trace_io import load_trace, moves_from_trace, verify_trace


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_batches(path):
    payload = path.read_bytes()
    confirmation = json.loads(payload)
    seen = set()
    batches = []
    for batch in confirmation["batches"]:
        source, data = _read_reference(path, batch["report"])
        proof, proof_data = _read_reference(path, batch["verification"])
        verified, _ = _read_reference(proof, json.loads(proof_data)["report"])
        report = json.loads(data)
        settings = {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                    "nodes_per_branch": FALLBACK_NODES, "branch_depth": INITIAL_DEPTH - 1,
                    "fallback_branches_per_strategy": 1, "fallback_ranks": [1, 2]}
        if source.resolve() != verified.resolve() or any(report["settings"].get(k) != v for k, v in settings.items()):
            raise ValueError("source report does not match the verified single-branch settings")
        seeds = list(range(batch["seeds"][0], batch["seeds"][1] + 1))
        if (not seeds or report["deals"] != seeds
                or [case["seed"] for case in report["cases"]] != seeds or seen.intersection(seeds)):
            raise ValueError("missing, repeated or unexpected source deal")
        seen.update(seeds)
        batches.append((source, report["cases"]))
    if not batches:
        raise ValueError("confirmation contains no batches")
    return batches, _fingerprint(payload)


def _cli(script, args, *, commands=None):
    result = subprocess.run(
        [sys.executable, "-B", "-S", script, *map(str, args)], cwd=PROJECT_ROOT,
        input=commands, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=30, check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"{script} failed: {result.stderr.strip()}")
    return result.stdout


def _verify_autoplay(source, case, destination, target):
    seed = case["seed"]
    first = case["first_stage"]
    fallback = case["fallback"]
    branch = None
    if fallback is not None:
        index = fallback["heuristic"]["indices"][1]
        branch = next(row for row in fallback["successors"] if row["index"] == index)
    final = branch["outcome"] if branch is not None else first
    expanded = first["expanded_nodes"] + (final["expanded_nodes"] if branch is not None else 0)
    budget = FIRST_STAGE_NODES if branch is None else FALLBACK_NODES
    start_step = int(branch is not None)
    output = _cli(
        "autoplay.py", ["--seed", seed, "--staged-initial", "--save-trace", destination],
    )
    fields = dict(line.split(": ", 1) for line in output.splitlines() if ": " in line)
    expected = {"search_strategy": "staged_initial", "first_stage_nodes": FIRST_STAGE_NODES,
                "first_stage_reason": first["reason"], "fallback_attempted": branch is not None,
                "search_start_step": start_step, "total_expanded_nodes": expanded}
    expected.update({key: final[key] for key in ("solved", "reason", "explored_nodes", "expanded_nodes",
                                                "generated_nodes", "max_frontier")})
    if branch is not None:
        expected["fallback_nodes"] = budget
    expected["path_length"] = len(final["moves"]) + start_step if final["solved"] else 0
    if any(fields.get(key) != str(value) for key, value in expected.items()):
        raise ValueError("autoplay counters or search stage differ from the archive")
    evidence = {"phase": "fallback" if branch is not None else "first_stage", "solved": final["solved"],
                "total_expanded_nodes": expanded, "path_length": expected["path_length"]}
    if not final["solved"]:
        if destination.exists():
            raise ValueError("unsolved autoplay wrote a trace")
        return None, evidence

    archived, contents = _read_reference(source, final["trace"])
    if destination.read_bytes() != contents or fields.get("verified_won") != "True":
        raise ValueError("autoplay trace differs from the archived win")
    trace = load_trace(destination)
    moves = moves_from_trace(trace)
    result = reproduce_search(trace)
    if (not verify_trace(trace) or not result.solved or result.moves != moves
            or any(getattr(result, key) != final[key] for key in ("explored_nodes", "expanded_nodes", "generated_nodes", "max_frontier"))):
        raise ValueError("autoplay trace did not reproduce its moves and counts")
    printed = [line for line in output.splitlines() if line.partition(": ")[0].isdigit()]
    if printed != [f"{index}: {move}" for index, move in enumerate(moves, 1)]:
        raise ValueError("autoplay printed a different winning path")
    evidence["trace"] = {"path": manifest_file_reference(archived, target), **_fingerprint(contents)}
    return moves[0], evidence


def _verify_hint(seed, move, destination):
    game = FreeCellGame(seed=seed)
    commands = "hs\nq\n"
    index = None
    expected_hint = "当前求解预算内未找到走牌提示。"
    if move is not None:
        index = game.generate_legal_moves().index(move)
        expected_hint = f"走牌提示：输入 {index}，{describe_move(game, move)}。"
        commands = f"hs\n{index}\nq\n"
        if not game.apply_move(move):
            raise ValueError("archived first move is illegal")
    output = _cli("main.py", ["--seed", seed, "--save-session", destination], commands=commands)
    if not any(line.endswith(expected_hint) for line in output.splitlines()):
        raise ValueError("interactive hs hint differs from the archived first move")
    saved_seed, saved_game, history = load_session(destination)
    if (saved_seed != seed or saved_game.state_key() != game.state_key()
            or session_moves(history) != ([] if move is None else [move])):
        raise ValueError("interactive session does not contain the expected hinted move")
    return index


def run(confirmation_path, output_dir):
    batches, fingerprint = _load_batches(confirmation_path)
    target = output_dir / "verification.json"
    output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    with TemporaryDirectory(dir=output_dir.resolve()) as temporary:
        scratch = Path(temporary).resolve()
        if scratch.parent != output_dir.resolve():
            raise ValueError("temporary verification directory must be inside the output directory")
        for source, cases in batches:
            for case in cases:
                seed = case["seed"]
                try:
                    move, evidence = _verify_autoplay(source, case, scratch / f"trace-{seed}.json", target)
                    index = _verify_hint(seed, move, scratch / f"session-{seed}.json")
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    raise ValueError(f"seed {seed}: {exc}") from exc
                results.append({"seed": seed, "hint_index": index, **evidence})
            print(f"verified through seed {cases[-1]['seed']}", file=sys.stderr, flush=True)
    return {
        "confirmation": {"path": manifest_file_reference(confirmation_path, target), **fingerprint},
        "summary": {"deals": len(results), "solved": sum(row["solved"] for row in results),
                    "first_stage_wins": sum(row["solved"] and row["phase"] == "first_stage" for row in results),
                    "fallback_wins": sum(row["solved"] and row["phase"] == "fallback" for row in results),
                    "total_expanded_nodes": sum(row["total_expanded_nodes"] for row in results)},
        "cases": results,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", required=True, type=Path, help="Three-batch confirmation with verified outcomes")
    parser.add_argument("--output-dir", required=True, type=Path, help="New verification directory")
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.confirmation, args.output_dir))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"terminal verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
