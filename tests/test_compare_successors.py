import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from artifact_integrity import file_fingerprint
from autoplay import verify_solution
from benchmarks.compare_heuristic_branches import _distinct_heuristic_successors
from benchmarks.compare_initial_branches import _measure_deal
from benchmarks.compare_staged_initial_branches import _measure_deal as measure_staged_deal
from benchmarks.compare_staged_initial_branches import _summarize as summarize_staged_deals
from benchmarks.policy_divergence_search import _probe_alternate_case, _probe_case, _summarize_searches
from benchmarks.policy_divergence_search import main as search_main
from benchmarks.rank_divergent_successors import _check_split, _select
from benchmarks.search_all_divergent_successors import _measure_successors as measure_all_successors
from benchmarks.summarize_divergence_search import summarize_search_reports
from benchmarks.time_initial_branch_search import _trial as time_initial_search
from compare_successors import compare_successors
from dataset_builder import state_to_dict
from dataset_jsonl import write_json
from game_model import FreeCellGame, Move, MoveType, symmetric_state_key
from learned_policy_eval import PlayResult
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, SolveResult, solve
from trace_io import move_from_dict, move_to_dict


class CompareSuccessorsTests(unittest.TestCase):
    def test_timed_single_branch_search_solves_only_the_second_distinct_successor(self):
        unfinished = SolveResult(False, [], 3750, 3750, 500, "max_nodes_exceeded", expanded_nodes=1800)
        won = SolveResult(True, [], 100, 120, 40, "won", expanded_nodes=90)
        second = Move(MoveType.COL_TO_FREE, 2, 0)
        child = FreeCellGame(seed=1)
        self.assertTrue(child.apply_move(second))

        with patch("benchmarks.time_initial_branch_search.solve", side_effect=[unfinished, won]) as search:
            result, timing = time_initial_search(1, "heuristic", None)

        self.assertEqual((unfinished, second, won), result)
        first_call, second_call = search.call_args_list
        self.assertEqual({"max_nodes": 3750, "max_depth": 200, "collapse_symmetries": True}, first_call.kwargs)
        self.assertEqual({"max_nodes": 1250, "max_depth": 199, "collapse_symmetries": True}, second_call.kwargs)
        self.assertEqual(child.state_key(), second_call.args[0].state_key())
        self.assertEqual(timing["total_ns"], timing["first_ns"] + timing["selection_ns"] + timing["fallback_ns"])

    def test_single_branch_summaries_charge_only_the_selected_rank(self):
        first = {"solved": False, "expanded_nodes": 1800}
        baseline = {"solved": False, "expanded_nodes": 2400}
        fallback = {
            "heuristic": {"indices": [4, 9], "solved": True, "expanded_nodes": 940},
            "successors": [
                {"index": 4, "outcome": {"solved": False, "expanded_nodes": 850}},
                {"index": 9, "outcome": {"solved": True, "expanded_nodes": 90}},
            ],
        }
        result = summarize_staged_deals(
            [{"seed": 56, "baseline_direct": baseline, "first_stage": first, "fallback": fallback}],
            [], single_branch=True,
        )

        rank_one, rank_two = (result["by_fallback_rank"][rank]["heuristic"] for rank in (1, 2))
        self.assertEqual((0, 2650, []), (rank_one["solved"], rank_one["expanded_nodes"], rank_one["staged_only_seeds"]))
        self.assertEqual((1, 1890, [56]), (rank_two["solved"], rank_two["expanded_nodes"], rank_two["staged_only_seeds"]))

    def test_staged_initial_comparison_skips_branches_after_the_first_search_solves(self):
        first = {"solved": True, "expanded_nodes": 150}
        baseline = {"seed": 56, "direct": {"solved": True, "expanded_nodes": 155}}
        with patch("benchmarks.compare_staged_initial_branches._search", return_value=first) as search, patch(
            "benchmarks.compare_staged_initial_branches._measure_branches",
        ) as branches:
            result = measure_staged_deal(baseline, [123], {}, Path("unused"))

        branches.assert_not_called()
        self.assertEqual((2500, 200), search.call_args.args[2:4])
        self.assertEqual(first, result["first_stage"])
        self.assertIsNone(result["fallback"])
        self.assertEqual(baseline["direct"], result["baseline_direct"])

    def test_initial_comparison_reuses_exact_branches_and_charges_each_selected_strategy(self):
        first = Move(MoveType.COL_TO_FREE, 0, 0)
        equivalent = Move(MoveType.COL_TO_FREE, 0, 1)
        second = Move(MoveType.COL_TO_FREE, 2, 0)

        def scorer(preferred):
            def score(board, legal, *, state_key):
                priorities = {preferred: 100.0, second: 80.0}
                return [(move, priorities.get(move, 0.0)) for move in legal]
            return score

        def search(seed, board, budget, depth, target, output_dir, prefix=()):
            if not prefix:
                self.assertEqual((5000, 200), (budget, depth))
                return {"solved": False, "expanded_nodes": 40}
            self.assertEqual((2500, 199), (budget, depth))
            move, = prefix
            return {"solved": move == equivalent, "expanded_nodes": {first: 9, equivalent: 6, second: 11}[move]}

        scorers = {(123, "control"): scorer(first), (123, "candidate"): scorer(equivalent)}
        with patch("benchmarks.compare_initial_branches._search", side_effect=search) as measure:
            result = _measure_deal(1, [123], scorers, Path("unused"))

        self.assertEqual(4, measure.call_count)
        self.assertEqual(20, result["heuristic"]["expanded_nodes"])
        for outcomes in result["choices_by_training_seed"][123].values():
            self.assertEqual(result["heuristic"], outcomes["control"])
            self.assertEqual(17, outcomes["candidate"]["expanded_nodes"])
            self.assertTrue(outcomes["candidate"]["solved"])

    def test_branch_ranking_uses_the_exact_selected_coordinate_to_determine_coverage(self):
        moves = [Move(MoveType.COL_TO_FREE, 0, 0), Move(MoveType.COL_TO_FREE, 0, 1), Move(MoveType.COL_TO_FREE, 2, 0)]
        branches = {
            moves[0]: {"index": 1, "symmetry_class": 1, "solved": False, "expanded_nodes": 9},
            moves[1]: {"index": 2, "symmetry_class": 1, "solved": True, "expanded_nodes": 6},
            moves[2]: {"index": 3, "symmetry_class": 2, "solved": False, "expanded_nodes": 11},
        }
        tied = dict(zip(moves, (2.0, 2.0, 1.0), strict=True))

        self.assertEqual({"indices": [1, 3], "solved": False, "expanded_nodes": 20}, _select(branches, tied))
        self.assertEqual({"indices": [2, 3], "solved": True, "expanded_nodes": 17}, _select(branches, {**tied, moves[1]: 3.0}))

    def test_ranking_rejects_value_training_overlaps_with_validation_or_evaluation(self):
        split = {"train_seeds": [1], "validation_seeds": [2], "comparison_train_seeds": [1], "value_train_seeds": [1]}
        self.assertEqual(split, _check_split({"seed": 123, "data_split": split}, 123, {51}))
        for seed, expected in ((2, "validation split"), (51, "value_train_seeds overlaps")):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, expected):
                _check_split({"seed": 123, "data_split": {**split, "value_train_seeds": [seed]}}, 123, {51})

    def test_heuristic_branches_skip_reordered_free_cells_before_taking_the_second_choice(self):
        board = FreeCellGame(seed=1)
        start = board.state_key()
        first = Move(MoveType.COL_TO_FREE, 0, 0)
        second = Move(MoveType.COL_TO_FREE, 2, 0)
        alternate_free_cell = board.clone()
        self.assertTrue(alternate_free_cell.apply_move(Move(MoveType.COL_TO_FREE, 0, 1)))

        choices = _distinct_heuristic_successors(board)
        first_move, first_child = next(choices)
        second_move, second_child = next(choices)

        self.assertEqual((first, second), (first_move, second_move))
        self.assertEqual(symmetric_state_key(alternate_free_cell.state_key()), symmetric_state_key(first_child.state_key()))
        self.assertNotEqual(symmetric_state_key(first_child.state_key()), symmetric_state_key(second_child.state_key()))
        self.assertEqual(start, board.state_key())

    def test_all_successor_search_keeps_different_outcomes_in_the_same_symmetry_class(self):
        board = FreeCellGame(seed=1)
        control = Move(MoveType.COL_TO_FREE, 0, 0)
        candidate = Move(MoveType.COL_TO_FREE, 0, 1)
        other = Move(MoveType.COL_TO_FREE, 2, 0)
        choices = {"control": move_to_dict(control), "candidate": move_to_dict(candidate)}
        case = {
            "seed": 1, "first_different_step": 1, "common_prefix_steps": 0, "board": state_to_dict(board),
            "original": {arm: {"moves": [move]} for arm, move in choices.items()}, "choices": choices,
        }
        winning_child = board.clone()
        self.assertTrue(winning_child.apply_move(candidate))
        lost = SolveResult(False, [], 2500, 2500, 500, "max_nodes_exceeded", expanded_nodes=1200)
        won = SolveResult(True, [], 10, 20, 10, "won", expanded_nodes=9)
        previous = {
            "common_prefix": [], "model_choices": choices, "split": {"solved": True},
            "heuristic_choices": {"rank_1": move_to_dict(control), "rank_2": move_to_dict(other)},
            "heuristic": {"solved": False, "branches": {"rank_1": asdict(lost), "rank_2": asdict(lost)}},
        }
        split = {"branches": {"control": asdict(lost), "candidate": asdict(won)}}

        def outcome(child, *, max_nodes, max_depth, collapse_symmetries):
            self.assertEqual((2500, 199, True), (max_nodes, max_depth, collapse_symmetries))
            return won if child.state_key() == winning_child.state_key() else lost

        with patch("benchmarks.search_all_divergent_successors.solve", side_effect=outcome) as search, patch(
            "benchmarks.search_all_divergent_successors._save_and_reproduce", return_value={"path": "winning.json"},
        ):
            result = measure_all_successors(case, 123, previous, split, Path("unused"))

        self.assertEqual(len(board.generate_legal_moves()), search.call_count)
        self.assertEqual(1, result["solving_successors"])
        self.assertEqual(1, result["mixed_symmetry_classes"])
        self.assertEqual(["candidate"], result["model_solved"])
        self.assertEqual([], result["heuristic_solved"])

    def test_both_budgets_use_the_same_distinct_legal_successors(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison"
            report = compare_successors([1], output, 5000, (1, 5000), 200, 1, 751800)
            saved = json.loads((output / "comparison.json").read_text(encoding="utf-8"))

        self.assertEqual(1, saved["source_solved"])
        self.assertEqual(report["pairs"], saved["pairs"])
        pair, = saved["pairs"]
        self.assertEqual({"unknown_unknown": 1}, saved["budgets"]["1"]["coverage"])
        deal = FreeCellGame(seed=pair["seed"])
        parent = deal.clone()
        prefix = [move_from_dict(move) for move in pair["prefix"]]
        for move in prefix:
            self.assertTrue(parent.apply_move(move))

        keys = set()
        solutions = 0
        for branch in ("trace_move", "alternative"):
            child = parent.clone()
            move = move_from_dict(pair[branch])
            self.assertTrue(child.apply_move(move))
            self.assertEqual(pair["home_cards_after_move"], sum(map(len, child.home_cells.values())))
            keys.add(symmetric_state_key(child.state_key()))
            outcome = pair["outcomes"]["5000"][branch]
            if outcome["solved"]:
                suffix = [move_from_dict(move) for move in outcome["moves"]]
                self.assertTrue(verify_solution(deal, [*prefix, move, *suffix]))
                solutions += 1

        self.assertEqual(2, len(keys))
        self.assertGreater(solutions, 0)

    def test_policy_source_selects_failed_play_and_prefers_its_latest_eligible_decision(self):
        first_path = solve(FreeCellGame(seed=1), max_nodes=5000, collapse_symmetries=True).moves[:8]
        won = solve(FreeCellGame(seed=3), max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(won.solved)
        records = [
            (PlayResult(1, "learned", False, len(first_path), "max_steps", 0, len(first_path) + 1), first_path),
            (PlayResult(3, "learned", True, len(won.moves), "won", 52, len(won.moves) + 1), won.moves),
        ]
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "policy.pt"
            model.write_bytes(b"checkpoint")
            output = Path(directory) / "comparison"
            with patch("learned_policy.load_model"), patch("learned_policy_eval._play_game_with_moves", side_effect=records):
                report = compare_successors([1, 3], output, 5000, (1,), 200, 2, 801850, model_path=model)

        self.assertEqual("policy", report["source_type"])
        self.assertEqual(1, report["source_won"])
        self.assertEqual([1, 1], [pair["seed"] for pair in report["pairs"]])
        latest, preceding = report["pairs"]
        self.assertGreater(latest["step_index"], preceding["step_index"])

    def test_divergence_probe_keeps_successors_with_different_home_counts(self):
        game = FreeCellGame(seed=56)
        legal = game.generate_legal_moves()
        home = next(move for move in legal if move.move_type == MoveType.COL_TO_HOME)
        free = next(move for move in legal if move.move_type == MoveType.COL_TO_FREE)
        choices = {"control": move_to_dict(home), "candidate": move_to_dict(free)}
        case = {
            "seed": 56, "first_different_step": 1, "common_prefix_steps": 0, "board": state_to_dict(game),
            "original": {arm: {"moves": [move]} for arm, move in choices.items()}, "choices": choices,
        }

        with tempfile.TemporaryDirectory() as directory:
            measured = _probe_case(case, 123, Path(directory))

        self.assertIsNone(measured["home_cards_after_move"])
        self.assertEqual({"control": 1, "candidate": 0}, measured["home_cards_by_arm"])
        self.assertEqual(1, _summarize_searches([measured])["pairs"])
        for budget in ("500", "2000", "5000"):
            self.assertEqual({"control", "candidate"}, set(measured["outcomes"][budget]))

    def test_alternate_retry_restarts_from_the_same_shared_prefix_with_a_separate_budget(self):
        game = FreeCellGame(seed=56)
        move = next(move for move in game.generate_legal_moves() if move.move_type == MoveType.COL_TO_HOME)
        self.assertTrue(game.apply_move(move))
        prefix = [move_to_dict(move)]
        control, candidate = map(move_to_dict, game.generate_legal_moves()[:2])
        choices = {"control": control, "candidate": candidate}
        case = {
            "seed": 56, "first_different_step": 2, "common_prefix_steps": 1, "board": state_to_dict(game),
            "original": {arm: {"moves": [*prefix, choice]} for arm, choice in choices.items()}, "choices": choices,
        }
        first = SolveResult(False, [], 2500, 2500, 900, "max_nodes_exceeded", expanded_nodes=1100)
        retry = SolveResult(False, [], 2500, 2500, 800, "max_nodes_exceeded", expanded_nodes=1300)
        staged = {"direct": asdict(first), "baseline": {}, "solved": False, "expanded_nodes": 2200}

        with patch("benchmarks.policy_divergence_search.solve", side_effect=[first, retry]) as search:
            measured = _probe_alternate_case(case, 123, Path("unused"), staged)

        self.assertEqual(2, search.call_count)
        for call, priority in zip(search.call_args_list, (DEFAULT_SEARCH_PRIORITY, BURIED_FIRST_SEARCH_PRIORITY), strict=True):
            self.assertEqual(game.state_key(), call.args[0].state_key())
            self.assertEqual(
                {"max_nodes": 2500, "max_depth": 200, "collapse_symmetries": True, "search_priority": priority}, call.kwargs,
            )
        self.assertEqual(prefix, measured["common_prefix"])
        self.assertEqual(2400, measured["expanded_nodes"])
        self.assertEqual(asdict(retry), measured["retry"])

    def test_cross_group_summary_counts_a_reused_deal_and_exact_position_once(self):
        game = FreeCellGame(seed=56)
        solved = solve(game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solved.solved)
        prefix = solved.moves[:-2]
        for move in prefix:
            self.assertTrue(game.apply_move(move))
        control, candidate = map(move_to_dict, game.generate_legal_moves()[:2])
        choices = {"control": control, "candidate": candidate}
        case = {
            "seed": 56, "first_different_step": len(prefix) + 1, "common_prefix_steps": len(prefix),
            "board": state_to_dict(game), "choices": choices,
            "original": {arm: {"moves": [*map(move_to_dict, prefix), choice]} for arm, choice in choices.items()},
        }

        training_seeds = (17, 321)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "divergence.json"
            write_json(source, {"cases": [case]})
            size, digest = file_fingerprint(source)
            summary = root / "source.json"
            write_json(summary, {"groups": [
                {"training_seed": training, "first_deal": 56, "last_deal": 56,
                 "summary": {"paired_observations": 1, "divergent_paths": 1},
                 "divergence_report": {"path": source.name, "size_bytes": size, "sha256": digest}}
                for training in training_seeds
            ]})
            reports = []
            with patch("builtins.print"):
                for training in training_seeds:
                    common = ["--summary", str(summary), "--group", str(training), "56"]
                    fixed, staged, alternate = (root / f"{label}-{training}" for label in ("fixed", "staged", "alternate"))
                    self.assertEqual(0, search_main([*common, "--compare-total-budgets", "--output-dir", str(fixed)]))
                    self.assertEqual(0, search_main([
                        *common, "--staged-against", str(fixed / "comparison.json"), "--output-dir", str(staged),
                    ]))
                    self.assertEqual(0, search_main([
                        *common, "--alternate-against", str(staged / "comparison.json"), "--output-dir", str(alternate),
                    ]))
                    reports.append(alternate / "comparison.json")
            target = root / "merged" / "summary.json"
            result = summarize_search_reports(summary, reversed(reports), target)
            with self.assertRaisesRegex(ValueError, "duplicate training seed"):
                summarize_search_reports(summary, [reports[0], reports[0]], target)

        self.assertEqual(list(training_seeds), [group["training_seed"] for group in result["groups"]])
        self.assertEqual(2, result["total"]["divergent_cases"])
        for identity in ("deal_seeds", "exact_positions", "symmetric_positions"):
            self.assertEqual({"distinct": 1, "by_occurrence_count": {2: 1}}, result["total"][identity])
        self.assertEqual(2, result["total"]["methods"]["direct"]["solved"])
