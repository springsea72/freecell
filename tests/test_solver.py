import unittest
from types import SimpleNamespace
from unittest.mock import patch

from game_model import Card, FreeCellGame, Move, MoveType, Suit, symmetric_state_key
from initial_branch_search import solve_foundation_routed_initial, tail_peak_improved
from solver import FoundationStats, SolveResult, _node_limit_result, solve, solve_with_continuation


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


def won_game():
    game = FreeCellGame(deal=empty_deal())
    for suit in Suit:
        game.home_cells[suit] = [card(suit, value) for value in range(1, 14)]
    return game


def two_step_home_game():
    game = won_game()
    game.home_cells[Suit.SPADES] = [card(Suit.SPADES, value) for value in range(1, 12)]
    game.columns[0] = [card(Suit.SPADES, 13), card(Suit.SPADES, 12)]
    return game


class SolverTests(unittest.TestCase):
    def test_solver_solves_already_won_state(self):
        result = solve(won_game())

        self.assertIsInstance(result, SolveResult)
        self.assertTrue(result.solved)
        self.assertEqual([], result.moves)
        self.assertEqual("won", result.reason)
        self.assertEqual(0, result.expanded_nodes)

    def test_solver_solves_simple_home_position(self):
        result = solve(two_step_home_game(), max_nodes=20, max_depth=5)

        self.assertTrue(result.solved)
        self.assertEqual(2, len(result.moves))
        self.assertEqual("won", result.reason)

    def test_solver_does_not_modify_input_game(self):
        game = two_step_home_game()
        before = game.state_key()

        result = solve(game, max_nodes=20, max_depth=5)

        self.assertTrue(result.solved)
        self.assertEqual(before, game.state_key())

    def test_plain_search_reuses_validation_but_observed_search_checks_edited_candidates(self):
        game = two_step_home_game()
        with patch.object(FreeCellGame, "apply_move", autospec=True, side_effect=FreeCellGame.apply_move) as apply:
            plain = solve(game, max_nodes=20, max_depth=5)
            apply.assert_not_called()

        invalid = Move(MoveType.COL_TO_COL, 0, 0)
        rejected = []

        def edit_candidates(node_id, state_key, depth, moves):
            moves.insert(0, invalid)

        def collect_rejected(node_id, move, key, depth, duplicate, applied):
            if not applied:
                rejected.append((move, key, duplicate))

        observer = {"on_expand": edit_candidates, "on_child": collect_rejected}
        observed = solve(game, max_nodes=20, max_depth=5, observer=observer)

        self.assertEqual(plain, observed)
        self.assertEqual([(invalid, None, False)] * plain.expanded_nodes, rejected)

    def test_custom_game_keeps_its_move_application_rules(self):
        class RejectingGame(FreeCellGame):
            def apply_move(self, move):
                return False

        subclass_game = RejectingGame(seed=1)
        instance_game = FreeCellGame(seed=1)
        instance_game.apply_move = lambda move: False

        for game in (subclass_game, instance_game):
            with self.subTest(game_type=type(game)):
                self.assertTrue(game.generate_legal_moves())
                result = solve(game, max_nodes=20, max_depth=5)
                self.assertEqual("frontier_exhausted", result.reason)
                self.assertEqual(0, result.generated_nodes)

    def test_solver_returned_moves_are_legal_on_clone(self):
        game = two_step_home_game()
        result = solve(game, max_nodes=20, max_depth=5)
        clone = game.clone()

        self.assertTrue(result.solved)
        for move in result.moves:
            self.assertTrue(clone.apply_move(move), msg=str(move))
        self.assertTrue(clone.is_won())

    def test_solver_parent_pointer_preserves_move_order(self):
        result = solve(two_step_home_game(), max_nodes=20, max_depth=5)

        self.assertTrue(result.solved)
        self.assertEqual(
            [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)],
            result.moves,
        )

    def test_solver_node_limit_returns_clear_failure(self):
        result = solve(two_step_home_game(), max_nodes=1, max_depth=5)

        self.assertFalse(result.solved)
        self.assertEqual([], result.moves)
        self.assertEqual("max_nodes_exceeded", result.reason)
        self.assertLessEqual(result.generated_nodes + 1, 1)
        self.assertEqual(1, result.explored_nodes)
        self.assertEqual(0, result.expanded_nodes)

    def test_search_continuation_preserves_result_across_node_limits(self):
        game = two_step_home_game()
        settings = dict(max_depth=5, collapse_symmetries=True)
        stats = FoundationStats()
        first, continuation = solve_with_continuation(game, max_nodes=1, foundation_stats=stats, **settings)
        self.assertEqual(solve(game, max_nodes=1, **settings), first)
        self.assertIsNone(stats.peak_cards)
        self.assertIsNone(stats.first_peak_expansion)
        with self.assertRaisesRegex(ValueError, "greater node limit"):
            continuation.resume(1)
        self.assertEqual(solve(game, max_nodes=2, **settings), continuation.resume(2))
        self.assertEqual(50, stats.peak_cards)
        self.assertEqual(1, stats.first_peak_expansion)
        self.assertEqual(solve(game, max_nodes=20, **settings), continuation.resume(20))
        self.assertEqual(51, stats.peak_cards)
        self.assertEqual(2, stats.first_peak_expansion)
        with self.assertRaisesRegex(ValueError, "already finished"):
            continuation.resume(30)

    def test_foundation_stats_reset_before_a_search_with_no_expansion(self):
        stats = FoundationStats()
        solve(two_step_home_game(), foundation_stats=stats)
        self.assertEqual(51, stats.peak_cards)
        self.assertEqual(2, stats.first_peak_expansion)
        self.assertTrue(solve(won_game(), foundation_stats=stats).solved)
        self.assertIsNone(stats.peak_cards)
        self.assertIsNone(stats.first_peak_expansion)

    def test_tail_peak_only_triggers_on_a_strict_peak_in_the_final_window(self):
        self.assertTrue(tail_peak_improved(8, 751, 1000))
        self.assertFalse(tail_peak_improved(8, 750, 1000))
        self.assertFalse(tail_peak_improved(0, 1, 1))
        self.assertFalse(tail_peak_improved(None, None, 0))

    def test_foundation_routing_skips_model_for_first_stage_win_or_cancellation(self):
        def unexpected_scoring(*args, **kwargs):
            self.fail("the model should not score a finished or cancelled search")

        won = solve_foundation_routed_initial(two_step_home_game(), unexpected_scoring)
        self.assertEqual("first_stage", won.route)
        self.assertIs(won.first, won.result)
        self.assertTrue(won.result.solved)
        self.assertEqual(51, won.peak_foundation_cards)
        cancelled = solve_foundation_routed_initial(FreeCellGame(seed=1), unexpected_scoring, cancel_requested=lambda: True)
        self.assertEqual("first_stage", cancelled.route)
        self.assertEqual("cancelled", cancelled.result.reason)
        self.assertIsNone(cancelled.peak_foundation_cards)

    def test_pause_observer_reports_active_node_and_heap_without_changing_resume(self):
        game = FreeCellGame(seed=56)
        pauses = []
        settings = {"collapse_symmetries": True}
        first, continuation = solve_with_continuation(game, 1, on_pause=pauses.append, **settings)

        before_expansion = pauses[0]
        self.assertEqual(first.expanded_nodes, before_expansion.expanded_nodes)
        self.assertFalse(before_expansion.during_expansion)
        self.assertEqual(game.state_key(), before_expansion.active.state_key)
        self.assertEqual(0, before_expansion.active.depth)
        self.assertEqual((), before_expansion.frontier)

        self.assertEqual(solve(game, 2, **settings), continuation.resume(2))
        during_expansion = pauses[1]
        self.assertTrue(during_expansion.during_expansion)
        self.assertEqual(1, during_expansion.expanded_nodes)
        self.assertEqual(before_expansion.active, during_expansion.active)
        (pending,) = during_expansion.frontier
        self.assertEqual(1, pending.depth)
        self.assertEqual(1, pending.node_id)
        self.assertEqual((), before_expansion.frontier)

        self.assertEqual(solve(game, 5000, **settings), continuation.resume(5000))
        self.assertEqual(2, len(pauses))

    def test_search_continuation_checks_cancellation_before_next_move(self):
        game = two_step_home_game()
        first, continuation = solve_with_continuation(game, max_nodes=2, collapse_symmetries=True)
        self.assertEqual("max_nodes_exceeded", first.reason)
        with patch.object(FreeCellGame, "_apply_legal_move", side_effect=AssertionError("search should be cancelled")):
            cancelled = continuation.resume(20, cancel_requested=lambda: True)
        self.assertEqual("cancelled", cancelled.reason)
        self.assertEqual(first.generated_nodes, cancelled.generated_nodes)
        self.assertEqual(first.expanded_nodes, cancelled.expanded_nodes)
        with self.assertRaisesRegex(ValueError, "already finished"):
            continuation.resume(30)

    def test_resume_can_replace_and_clear_the_pause_observer(self):
        game = FreeCellGame(seed=56)
        original, replacement = [], []
        settings = {"collapse_symmetries": True}
        _, continuation = solve_with_continuation(game, 1, on_pause=original.append, **settings)

        self.assertEqual(solve(game, 2, **settings), continuation.resume(2, on_pause=replacement.append))
        self.assertEqual((1, 1), (len(original), len(replacement)))
        self.assertEqual(solve(game, 3, **settings), continuation.resume(3))
        self.assertEqual((1, 2), (len(original), len(replacement)))
        self.assertEqual(solve(game, 4, **settings), continuation.resume(4, on_pause=None))
        self.assertEqual(solve(game, 5, **settings), continuation.resume(5))
        self.assertEqual((1, 2), (len(original), len(replacement)))

    def test_finished_search_has_no_continuation(self):
        for limit, depth in ((0, 5), (1, 0), (20, 5)):
            with self.subTest(limit=limit, depth=depth):
                game = two_step_home_game()
                result, continuation = solve_with_continuation(game, max_nodes=limit, max_depth=depth)
                self.assertEqual(solve(game, max_nodes=limit, max_depth=depth), result)
                self.assertIsNone(continuation)

    def test_bounded_pause_preserves_live_heap_order_and_explored_count(self):
        nodes = [SimpleNamespace(state_key=(i,), superseded=i in (1, 3)) for i in range(6)]
        frontier = [((0,), 1, 1, 1), ((0,), 2, 3, 0), ((0,), 2, 2, 2), ((1,), 1, 4, 3), ((1,), 3, 5, 4)]
        active = ((0,), 1, 0, 5)
        full, limited = [], []

        reference = _node_limit_result(nodes, frontier, 8, 12, 6, 7, on_pause=full.append,
                                       active_entry=active, during_expansion=False)
        result = _node_limit_result(nodes, frontier, 8, 12, 6, 7, on_pause=limited.append,
                                    active_entry=active, during_expansion=False, pause_frontier_limit=2)

        self.assertEqual([2, 0, 4], [node.node_id for node in full[0].frontier])
        self.assertEqual(full[0].frontier[:2], limited[0].frontier)
        self.assertEqual(full[0].active, limited[0].active)
        self.assertEqual(11, result.explored_nodes)
        self.assertEqual(reference, result)

    def test_continuation_keeps_snapshot_limit_with_its_observer_and_replaces_it(self):
        game = FreeCellGame(seed=56)
        limited, full = [], []
        _, continuation = solve_with_continuation(game, 1, collapse_symmetries=True)
        with self.assertRaisesRegex(ValueError, "requires a replacement observer"):
            continuation.resume(30, pause_frontier_limit=2)
        self.assertEqual(solve(game, 30, collapse_symmetries=True),
                         continuation.resume(30, on_pause=limited.append, pause_frontier_limit=2))
        continuation.resume(45)
        continuation.resume(60, on_pause=full.append)
        continuation.resume(75, on_pause=None)
        self.assertEqual([2, 2], [len(pause.frontier) for pause in limited])
        self.assertEqual(1, len(full))
        self.assertGreater(len(full[0].frontier), 2)

    def test_solver_cancels_before_expanding_the_next_node(self):
        expanded = []
        observer = {"on_expand": lambda node_id, *args: expanded.append(node_id)}
        game = FreeCellGame(seed=1)
        before = game.state_key()

        result = solve(game, observer=observer, cancel_requested=lambda: bool(expanded))

        self.assertEqual([0], expanded)
        self.assertEqual(1, result.explored_nodes)
        self.assertEqual(len(expanded), result.expanded_nodes)
        self.assertEqual("cancelled", result.reason)
        self.assertFalse(result.solved)
        self.assertEqual([], result.moves)
        self.assertEqual(before, game.state_key())

    def test_symmetry_key_ignores_column_and_free_cell_positions_but_keeps_card_order(self):
        game = FreeCellGame(seed=1)
        game.free_cells[0] = game.columns[1].pop()
        permuted = game.clone()
        permuted.columns[0], permuted.columns[1] = permuted.columns[1], permuted.columns[0]
        permuted.free_cells.reverse()

        self.assertNotEqual(game.state_key(), permuted.state_key())
        self.assertEqual(symmetric_state_key(game.state_key()), symmetric_state_key(permuted.state_key()))
        permuted.columns[1].reverse()
        self.assertNotEqual(symmetric_state_key(game.state_key()), symmetric_state_key(permuted.state_key()))

    def test_symmetry_search_conserves_budget_and_preserves_trace_coordinates(self):
        game = two_step_home_game()
        game.columns[6], game.columns[0] = game.columns[0], game.columns[6]

        ordinary = solve(game, max_nodes=5, max_depth=2)
        symmetric = solve(game, max_nodes=5, max_depth=2, collapse_symmetries=True)

        self.assertFalse(ordinary.solved)
        self.assertTrue(symmetric.solved)
        self.assertLessEqual(symmetric.generated_nodes + 1, 5)
        self.assertEqual([Move(MoveType.COL_TO_HOME, 6)] * 2, symmetric.moves)
        replay = game.clone()
        for move in symmetric.moves:
            self.assertTrue(replay.apply_move(move))
        self.assertTrue(replay.is_won())

    def test_observer_cannot_mutate_cards_or_piles_shared_with_search(self):
        game = two_step_home_game()
        before = game.state_key()

        class MutatingObserver:
            def on_expand_state(self, node_id, snapshot, depth, legal_moves):
                snapshot.columns[0][-1].value = 1
                snapshot.columns[0].clear()
                snapshot.home_cells[Suit.SPADES].clear()

        result = solve(game, max_nodes=20, max_depth=5, observer=MutatingObserver())

        self.assertTrue(result.solved)
        self.assertEqual([Move(MoveType.COL_TO_HOME, 0)] * 2, result.moves)
        self.assertEqual(before, game.state_key())

    def test_skipping_equivalent_moves_keeps_the_result_and_observer_events(self):
        game = two_step_home_game()
        clone_layout = FreeCellGame._clone_search_layout
        duplicates = []

        def on_child(parent, move, key, depth, duplicate, applied):
            if duplicate and applied:
                duplicates.append((move, key))

        with patch.object(FreeCellGame, "_clone_search_layout", autospec=True, side_effect=clone_layout) as clone:
            result = solve(game, max_nodes=20, max_depth=5, collapse_symmetries=True)
            probes_without_observer = clone.call_count
            moves = [call.args[1:] for call in clone.call_args_list]
            clone.reset_mock()
            stats = FoundationStats()
            measured = solve(game, max_nodes=20, max_depth=5, collapse_symmetries=True, foundation_stats=stats)
            self.assertEqual(moves, [call.args[1:] for call in clone.call_args_list])
            self.assertEqual(result, measured)
            self.assertEqual(51, stats.peak_cards)
            clone.reset_mock()
            observed = solve(
                game, max_nodes=20, max_depth=5, collapse_symmetries=True, observer={"on_child": on_child},
            )
            probes_with_observer = clone.call_count

        self.assertEqual(observed, result)
        self.assertTrue(result.solved)
        self.assertLess(probes_without_observer, probes_with_observer)
        self.assertTrue(any(move.move_type == MoveType.COL_TO_FREE and key is not None for move, key in duplicates))


if __name__ == "__main__":
    unittest.main()
