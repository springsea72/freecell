import json
import tempfile
import unittest
from pathlib import Path

from game_model import Card, FreeCellGame, Move, MoveType, Suit
from solver import solve
from solver_observer import JsonlSolverObserver
from tests.test_solver import empty_deal, two_step_home_game


def card(suit, value):
    return Card(suit, value)


class RecordingObserver:
    def __init__(self):
        self.events = []
        self.solution_moves = None
        self.finish_result = None

    def on_start(self, root_key, max_nodes, max_depth):
        self.events.append(("start", root_key, max_nodes, max_depth))

    def on_expand(self, node_id, state_key, depth, legal_moves):
        self.events.append(("expand", node_id, state_key, depth, list(legal_moves)))

    def on_child(self, parent_id, move, child_state_key, depth, duplicate, applied):
        self.events.append(("child", parent_id, move, child_state_key, depth, duplicate, applied))

    def on_solution(self, moves):
        self.solution_moves = list(moves)
        self.events.append(("solution", list(moves)))

    def on_finish(self, result):
        self.finish_result = result
        self.events.append(("finish", result.reason))


class SolverObserverTests(unittest.TestCase):
    def test_observer_receives_start_expand_child_and_finish(self):
        observer = RecordingObserver()

        result = solve(two_step_home_game(), max_nodes=20, max_depth=5, observer=observer)

        event_names = [event[0] for event in observer.events]
        self.assertTrue(result.solved)
        self.assertIn("start", event_names)
        self.assertIn("expand", event_names)
        self.assertIn("child", event_names)
        self.assertEqual("finish", event_names[-1])
        self.assertIs(observer.finish_result, result)

    def test_solved_observer_receives_solution_moves_in_result_order(self):
        observer = RecordingObserver()

        result = solve(two_step_home_game(), max_nodes=20, max_depth=5, observer=observer)

        self.assertTrue(result.solved)
        self.assertEqual(result.moves, observer.solution_moves)
        self.assertEqual(
            [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)],
            observer.solution_moves,
        )

    def test_duplicate_child_is_reported(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 7), card(Suit.HEARTS, 6)]
        observer = RecordingObserver()

        solve(game, max_nodes=30, max_depth=2, observer=observer)

        child_events = [event for event in observer.events if event[0] == "child"]
        self.assertTrue(any(event[5] is True and event[6] is True for event in child_events))

    def test_observer_exception_propagates(self):
        class FailingObserver:
            def on_expand(self, node_id, state_key, depth, legal_moves):
                raise RuntimeError("observer failed")

        with self.assertRaisesRegex(RuntimeError, "observer failed"):
            solve(two_step_home_game(), max_nodes=20, max_depth=5, observer=FailingObserver())

    def test_expand_state_hook_exception_propagates(self):
        class FailingObserver:
            def on_expand_state(self, node_id, game, depth, legal_moves):
                raise RuntimeError("state observer failed")

        with self.assertRaisesRegex(RuntimeError, "state observer failed"):
            solve(two_step_home_game(), max_nodes=20, max_depth=5, observer=FailingObserver())

    def test_dict_observer_callbacks_are_supported(self):
        events = []

        result = solve(
            two_step_home_game(),
            max_nodes=20,
            max_depth=5,
            observer={"on_finish": lambda result: events.append(("finish", result.reason))},
        )

        self.assertTrue(result.solved)
        self.assertEqual([("finish", "won")], events)

    def test_jsonl_solver_observer_writes_parseable_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "solver_events.jsonl"
            observer = JsonlSolverObserver(path)
            try:
                result = solve(two_step_home_game(), max_nodes=20, max_depth=5, observer=observer)
            finally:
                observer.close()

            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        self.assertTrue(result.solved)
        self.assertEqual("start", rows[0]["event"])
        self.assertIn("expand", {row["event"] for row in rows})
        self.assertIn("child", {row["event"] for row in rows})
        self.assertEqual("finish", rows[-1]["event"])
        expand = next(row for row in rows if row["event"] == "expand")
        self.assertNotIn("state", expand)
        child = next(row for row in rows if row["event"] == "child")
        self.assertIn("move", child)
        self.assertIn("duplicate", child)
        self.assertIn("applied", child)

    def test_jsonl_solver_observer_can_include_state_on_expand(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "solver_events.jsonl"
            observer = JsonlSolverObserver(path, include_state=True)
            try:
                solve(two_step_home_game(), max_nodes=20, max_depth=5, observer=observer)
            finally:
                observer.close()

            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        expand = next(row for row in rows if row["event"] == "expand")
        state = expand["state"]
        self.assertIn("columns", state)
        self.assertIn("free_cells", state)
        self.assertIn("home_cells", state)
        self.assertEqual(8, len(state["columns"]))
        self.assertEqual(4, len(state["free_cells"]))
        self.assertEqual({"SPADES", "HEARTS", "CLUBS", "DIAMONDS"}, set(state["home_cells"]))


if __name__ == "__main__":
    unittest.main()
