import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from artifact_integrity import read_file_reference, same_file_path
from console_io import configure_console_encoding
from fusion_routing import (
    FUSION_TAIL_EXPANSIONS, MATCHED_OPENING_READOUT_SHA256, OPENING_FINALIST_60_NODES, OPENING_FINALIST_60_READOUT_SHA256,
    fusion_opening_search, fusion_opening_selector, load_fusion_routing, load_opening_finalist_60, load_opening_first_probe_readout,
)
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH, TOP_PENDING,
    solve_foundation_routed_initial, solve_staged_initial, solve_tail_progress_initial,
)
from opening_retry import (
    EXTENDED_INITIAL_QUEUE_NODES, extend_original_queue, original_queue_progress, resume_selected_opening_retry, split_opening_retry,
)
from session_io import load_session, session_moves
from solver import DEFAULT_SEARCH_PRIORITY, SEARCH_PRIORITIES, solve
from trace_io import save_trace


# Bind deserialization to the exact checkpoint used to calibrate the rule.
FOUNDATION_MODEL_SHA256 = "12af560a5226d3ae65c331d62564a63b824c7ffc372c7a6198db02864772f1d1"


def _frozen_model_scorer(model_path):
    payload = model_path.read_bytes()
    if sha256(payload).hexdigest() != FOUNDATION_MODEL_SHA256:
        raise ValueError(f"checkpoint SHA-256 mismatch for {model_path}")
    scorer = None

    def score(game, legal_moves, *, state_key=None):
        nonlocal scorer
        if scorer is None:
            from learned_policy import _import_torch, load_model, prepare_legal_move_scorer

            bundle = load_model(BytesIO(payload), device="cpu")
            _import_torch().set_num_threads(1)
            scorer = prepare_legal_move_scorer(bundle, "cpu")
        return scorer(game, legal_moves, state_key=state_key)

    return score


def _foundation_scorer(verification, model_path, trace_path):
    proof = json.loads(verification.read_bytes())
    calibration_path, payload = read_file_reference(verification, proof["report"])
    calibration = json.loads(payload)
    expected = {
        "signal": "peak_foundation_cards_among_first_stage_expansions",
        "threshold": FOUNDATION_CONTINUATION_THRESHOLD,
        "at_or_above": "continuation",
        "below": "original_no_value",
        "selection_order": ["most_solved", "fewest_extra_expanded_nodes", "highest_threshold"],
    }
    if (calibration["rule"] != expected
            or calibration["selected"]["threshold"] != expected["threshold"]
            or proof["threshold"] != expected["threshold"]
            or proof["byte_identical_reproduction"] is not True
            or proof["reserved_validation_deals_used"] != []
            or calibration["model_checkpoint_sha256"] != FOUNDATION_MODEL_SHA256):
        raise ValueError("calibration does not match the frozen foundation rule and checkpoint")

    if trace_path is not None:
        for source in (verification, calibration_path, model_path):
            if same_file_path(trace_path, source):
                raise ValueError(f"--save-trace must use a different path from the foundation routing input {source}")

    return _frozen_model_scorer(model_path)


def verify_solution(game, moves):
    verification = game.clone()
    for move in moves:
        if not verification.apply_move(move):
            return False
    return verification.is_won()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Run an offline FreeCell search.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=None)
    source.add_argument("--resume", type=Path, help="Search from a saved FreeCell session.")
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument("--save-trace", default=None)
    parser.add_argument("--search-priority", choices=SEARCH_PRIORITIES, default=DEFAULT_SEARCH_PRIORITY)
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument(
        "--staged-initial", action="store_true",
        help="Search an initial deal with 3,750 nodes, then 1,250 on the second distinct heuristic successor.",
    )
    strategy.add_argument(
        "--foundation-routed", type=Path, metavar="CALIBRATION_VERIFICATION",
        help="Continue the initial queue or select a model branch using the verified foundation threshold.",
    )
    strategy.add_argument(
        "--tail-progress-routed", action="store_true",
        help="Continue the initial queue if the foundation peak improved in the last 250 expansions.",
    )
    strategy.add_argument(
        "--fusion-tail-routed", type=Path, metavar="WINDOW_VERIFICATION",
        help="Use the verified 2,500-expansion window and the first fused opening on a fresh deal.",
    )
    strategy.add_argument(
        "--fusion-two-stage", type=Path, metavar="WINDOW_VERIFICATION",
        help="Use the fusion window and frozen 20- and 50-node opening probes on a fresh deal.",
    )
    opening_readout = parser.add_mutually_exclusive_group()
    opening_readout.add_argument(
        "--opening-first-probe-readout", type=Path, metavar="FIT_VERIFICATION",
        help="Try the verified 74-deal pairwise score at the 20-node probe of --fusion-two-stage.",
    )
    opening_readout.add_argument(
        "--opening-finalist-60", type=Path, metavar="HOLDOUT_VERIFICATION",
        help="Try verified learned partner selection and frozen 60-node finalist scoring with --fusion-two-stage.",
    )
    opening_retry = parser.add_mutually_exclusive_group()
    opening_retry.add_argument("--split-opening-retry", action="store_const", dest="opening_retry", const="split_700_550",
                               help="After a failed --fusion-two-stage model branch, retry with a shared 700/550-node budget.")
    opening_retry.add_argument("--resume-selected-opening-700", action="store_const", dest="opening_retry", const="selected_700",
                               help="After a failed --fusion-two-stage model branch, resume its selected queue with 700 nodes.")
    original_queue = parser.add_mutually_exclusive_group()
    original_queue.add_argument("--extend-original-queue", action="store_true",
                                help="After --fusion-two-stage exhausts its original queue, continue to 6,250 nodes.")
    original_queue.add_argument("--extend-original-queue-on-progress", action="store_true",
                                help="Continue to 6,250 nodes only if the original queue is making foundation progress.")
    parser.add_argument("--model", type=Path, help="Frozen checkpoint for --foundation-routed.")
    parser.add_argument(
        "--collapse-symmetries",
        action="store_true",
        help="Treat column permutations and free-cell permutations as equivalent during search.",
    )
    args = parser.parse_args(argv)

    if args.save_trace is not None and args.seed is None and args.resume is None:
        print("--save-trace requires --seed or --resume", file=sys.stderr)
        return 1

    foundation_routed = args.foundation_routed is not None
    fusion_two_stage = args.fusion_two_stage is not None
    fusion_routed = args.fusion_tail_routed is not None or fusion_two_stage
    if args.opening_first_probe_readout is not None and not fusion_two_stage:
        print("--opening-first-probe-readout requires --fusion-two-stage", file=sys.stderr)
        return 1
    if args.opening_finalist_60 is not None and not fusion_two_stage:
        print("--opening-finalist-60 requires --fusion-two-stage", file=sys.stderr)
        return 1
    if args.opening_retry is not None and not fusion_two_stage:
        option = "--split-opening-retry" if args.opening_retry == "split_700_550" else "--resume-selected-opening-700"
        print(f"{option} requires --fusion-two-stage", file=sys.stderr)
        return 1
    extend_original = args.extend_original_queue or args.extend_original_queue_on_progress
    if extend_original and not fusion_two_stage:
        option = "--extend-original-queue-on-progress" if args.extend_original_queue_on_progress else "--extend-original-queue"
        print(f"{option} requires --fusion-two-stage", file=sys.stderr)
        return 1
    if foundation_routed != (args.model is not None):
        print("--foundation-routed and --model must be used together", file=sys.stderr)
        return 1

    routed_strategy = foundation_routed or args.tail_progress_routed or fusion_routed
    initial_strategy = routed_strategy or args.staged_initial
    if initial_strategy and (
        args.resume is not None or args.max_nodes not in (None, FIRST_STAGE_NODES + FALLBACK_NODES)
        or args.max_depth != INITIAL_DEPTH or args.search_priority != DEFAULT_SEARCH_PRIORITY
    ):
        option = "--staged-initial"
        if foundation_routed:
            option = "--foundation-routed"
        elif args.tail_progress_routed:
            option = "--tail-progress-routed"
        elif fusion_routed:
            option = "--fusion-two-stage" if fusion_two_stage else "--fusion-tail-routed"
        print(f"{option} requires an initial deal, a 5,000-node total, depth 200 and default priority", file=sys.stderr)
        return 1

    if foundation_routed:
        try:
            scorer = _foundation_scorer(args.foundation_routed, args.model, args.save_trace)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            print(f"failed to load foundation routing: {exc}", file=sys.stderr)
            return 1
    elif fusion_routed:
        opening_search = opening_selector = None
        label = "fusion two-stage routing" if fusion_two_stage else "fusion tail routing"
        try:
            if any(option is not None for option in (args.opening_retry, args.opening_first_probe_readout, args.opening_finalist_60)):
                routing = load_fusion_routing(args.fusion_two_stage)
                if args.opening_first_probe_readout is not None:
                    routing = load_opening_first_probe_readout(routing, args.opening_first_probe_readout)
                elif args.opening_finalist_60 is not None:
                    routing = load_opening_finalist_60(routing, args.opening_finalist_60)
                if args.save_trace is not None:
                    routing.check_output(args.save_trace)
                opening_search = partial(routing.search_opening, retain_continuation=args.opening_retry is not None)
            elif fusion_two_stage:
                opening_search = fusion_opening_search(args.fusion_two_stage, args.save_trace)
            else:
                opening_selector = fusion_opening_selector(args.fusion_tail_routed, args.save_trace)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            print(f"failed to load {label}: {exc}", file=sys.stderr)
            return 1

    if args.resume is None:
        seed = args.seed
        game = FreeCellGame(seed=seed)
        prefix = []
    else:
        try:
            if args.save_trace is not None and same_file_path(args.save_trace, args.resume):
                raise ValueError("--save-trace must use a different path from --resume")
            seed, game, history = load_session(args.resume)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"failed to load session: {exc}", file=sys.stderr)
            return 1
        prefix = session_moves(history)
        print(f"seed: {seed}")
        print(f"search_start_step: {len(prefix)}")

    max_nodes = args.max_nodes if args.max_nodes is not None else 10000
    max_depth = args.max_depth
    collapse_symmetries = args.collapse_symmetries
    if routed_strategy:
        strategy_name, label = "tail_progress_routed", "tail progress routing"
        retry = ()
        extension = None
        extension_progress = None

        def observe_original_queue(pause, stats):
            nonlocal extension_progress
            extension_progress = original_queue_progress(pause, stats)

        try:
            if foundation_routed:
                strategy_name, label = "foundation_routed", "foundation routing"
                routed = solve_foundation_routed_initial(game, scorer)
            elif fusion_routed:
                strategy_name = "fusion_two_stage" if fusion_two_stage else "fusion_tail_routed"
                label = "fusion two-stage routing" if fusion_two_stage else "fusion tail routing"
                continuation_options = {"retain_continuation": extend_original}
                if args.extend_original_queue_on_progress:
                    continuation_options["on_original_queue_pause"] = observe_original_queue
                    continuation_options["original_queue_pause_frontier_limit"] = TOP_PENDING
                routed = solve_tail_progress_initial(game, opening_selector=opening_selector, opening_search=opening_search,
                                                     tail_expansions=FUSION_TAIL_EXPANSIONS, **continuation_options)
                if (args.opening_retry is not None and routed.route == "model_branch" and routed.opening_branch is not None
                        and not routed.result.solved and routed.result.reason != "cancelled"):
                    retry_opening = split_opening_retry if args.opening_retry == "split_700_550" else resume_selected_opening_retry
                    retry = retry_opening(routed.opening_branch, routing.select_opening(game))
                elif args.extend_original_queue or (extension_progress is not None and extension_progress.should_extend):
                    extension = extend_original_queue(routed)
            else:
                routed = solve_tail_progress_initial(game)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            print(f"failed to run {label}: {exc}", file=sys.stderr)
            return 1
        result = retry[-1].result if retry else routed.result
        if extension is not None:
            result = extension
        opening_move = retry[-1].move if retry else routed.opening_move
        max_nodes = FIRST_STAGE_NODES
        collapse_symmetries = True
        expanded = result.expanded_nodes
        print(f"search_strategy: {strategy_name}")
        print(f"first_stage_nodes: {FIRST_STAGE_NODES}")
        print(f"first_stage_reason: {routed.first.reason}")
        print(f"peak_foundation_cards: {routed.peak_foundation_cards}")
        if args.tail_progress_routed or fusion_routed:
            print(f"first_peak_expansion: {routed.first_peak_expansion}")
        if fusion_routed:
            print(f"tail_expansions: {FUSION_TAIL_EXPANSIONS}")
        if args.opening_first_probe_readout is not None:
            print("opening_first_probe_score: matched_pairwise_74")
            print(f"opening_first_probe_readout_sha256: {MATCHED_OPENING_READOUT_SHA256}")
        elif args.opening_finalist_60 is not None:
            print("opening_first_probe_score: frozen_leader_plus_updated_partner")
            print(f"opening_first_probe_readout_sha256: {OPENING_FINALIST_60_READOUT_SHA256}")
            print(f"opening_second_probe_nodes: {OPENING_FINALIST_60_NODES}")
        print(f"route: {routed.route}")
        if routed.route == "continuation":
            max_nodes += FALLBACK_NODES
        elif opening_move is not None:
            prefix = [opening_move]
            max_depth = INITIAL_DEPTH - 1
            max_nodes = FALLBACK_NODES
            print(f"fallback_move: {opening_move}")
        if routed.opening_branch is not None:
            branch = routed.opening_branch
            expanded = routed.first.expanded_nodes + branch.expanded_nodes
            print(f"opening_probe_phase: {branch.phase}")
            print(f"opening_nodes_allocated: {branch.node_limit}")
            if args.opening_finalist_60 is not None:
                print(f"opening_promoted_indices: {list(branch.promoted_indices)}")
                if branch.selected_index is not None:
                    print(f"opening_selected_index: {branch.selected_index}")
            if branch.selected_limit is not None:
                max_nodes = branch.selected_limit
                print(f"selected_opening_nodes: {max_nodes}")
        elif routed.opening_move is not None:
            expanded += routed.first.expanded_nodes
        if args.extend_original_queue_on_progress:
            print("original_queue_extension_policy: progress")
            if extension_progress is not None:
                print(f"original_queue_extension_peak_foundation_cards: {extension_progress.peak_foundation_cards}")
                print(f"original_queue_extension_expansions_since_peak: {extension_progress.expansions_since_peak}")
                print(f"original_queue_extension_recent_peak: {extension_progress.recent_peak}")
                print(f"original_queue_extension_pending_near_peak_home: {extension_progress.pending_near_peak_home}")
                print(f"original_queue_extension_progress_matched: {extension_progress.should_extend}")
        if extend_original:
            print(f"original_queue_extension_attempted: {extension is not None}")
        if extension is not None:
            max_nodes = EXTENDED_INITIAL_QUEUE_NODES
            print(f"original_queue_extension_node_limit: {max_nodes}")
            print(f"original_queue_extension_nodes_allocated: {FALLBACK_NODES}")
            print(f"original_queue_extension_expanded_nodes: {extension.expanded_nodes - routed.result.expanded_nodes}")
        if args.opening_retry is not None:
            print(f"opening_retry: {args.opening_retry}")
            print(f"opening_retry_attempted: {bool(retry)}")
        if retry:
            extra = sum(stage.expanded_nodes for stage in retry)
            expanded += extra
            max_nodes = retry[-1].node_limit
            for stage in retry:
                key = f"retry_{stage.method}"
                print(f"{key}_move: {stage.move}")
                print(f"{key}_node_limit: {stage.node_limit}")
                print(f"{key}_nodes_allocated: {stage.additional_nodes}")
                print(f"{key}_expanded_nodes: {stage.expanded_nodes}")
                print(f"{key}_reason: {stage.result.reason}")
            print(f"retry_total_nodes_allocated: {sum(stage.additional_nodes for stage in retry)}")
            print(f"retry_extra_expanded_nodes: {extra}")
            print(f"retry_final_stage: {retry[-1].method}")
        print(f"search_start_step: {len(prefix)}")
        print(f"total_expanded_nodes: {expanded}")
    elif args.staged_initial:
        first, move, fallback = solve_staged_initial(game)
        max_nodes = FIRST_STAGE_NODES
        collapse_symmetries = True
        result = first
        expanded = first.expanded_nodes
        print("search_strategy: staged_initial")
        print(f"first_stage_nodes: {FIRST_STAGE_NODES}")
        print(f"first_stage_reason: {first.reason}")
        print(f"fallback_attempted: {fallback is not None}")
        if fallback is not None:
            result = fallback
            expanded += fallback.expanded_nodes
            prefix = [move]
            max_nodes = FALLBACK_NODES
            max_depth = INITIAL_DEPTH - 1
            print(f"fallback_nodes: {max_nodes}")
            print(f"fallback_move: {move}")
        print(f"search_start_step: {len(prefix)}")
        print(f"total_expanded_nodes: {expanded}")
    else:
        result = solve(
            game, max_nodes=max_nodes, max_depth=max_depth, collapse_symmetries=collapse_symmetries,
            search_priority=args.search_priority,
        )

    moves = prefix + result.moves if initial_strategy and result.solved else result.moves

    print(f"solved: {result.solved}")
    print(f"explored_nodes: {result.explored_nodes}")
    if result.expanded_nodes is not None:
        print(f"expanded_nodes: {result.expanded_nodes}")
    print(f"generated_nodes: {result.generated_nodes}")
    print(f"max_frontier: {result.max_frontier}")
    print(f"path_length: {len(moves)}")
    print(f"reason: {result.reason}")

    if result.solved:
        for index, move in enumerate(moves, start=1):
            print(f"{index}: {move}")
        verified_won = verify_solution(game, moves)
        print(f"verified_won: {verified_won}")
        if not verified_won:
            return 1
        if args.save_trace is not None:
            try:
                trace_result = replace(result, moves=prefix + result.moves) if prefix else result
                save_trace(
                    args.save_trace, seed, max_nodes, max_depth, trace_result,
                    collapse_symmetries=collapse_symmetries,
                    search_priority=args.search_priority,
                    search_start_step=len(prefix) if initial_strategy or prefix else None,
                )
            except (OSError, ValueError) as exc:
                print(f"failed to save trace: {exc}", file=sys.stderr)
                return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
