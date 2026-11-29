import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import audit_dataset
from dataset_builder import state_to_dict
from game_model import FreeCellGame, Move, MoveType
from trace_io import move_to_dict, trace_provenance


class AuditDatasetTests(unittest.TestCase):
    def test_audit_distinguishes_verified_untracked_and_invalid_rows(self):
        move = Move(MoveType.COL_TO_HOME, 0)
        action = move_to_dict(move)
        trace = {"seed": 251, "moves": [action], "max_nodes": 5000, "collapse_symmetries": False}
        provenance = trace_provenance(trace, [move])
        row = {"seed": 251, "step_index": 0, "trace_provenance": provenance}
        source_sample = f"{provenance['id']}:0"
        rows = [
            {**row, "action": action},
            {**row, "preferred_action": action, "source_sample": source_sample},
            {"seed": 251, "step_index": 0, "action": action},
            {**row, "action": action, "trace_provenance": {**provenance, "id": "missing"}},
            {**row, "action": action, "step_index": 1},
            {**row, "action": {**action, "from_idx": 1}},
            {**row, "preferred_action": action, "source_sample": "wrong"},
            {**row, "action": action, "trace_provenance": {**provenance, "collapse_symmetries": 0}},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            trace_path = root / "trace.json"
            trace_path.write_text(json.dumps(trace), encoding="utf-8")
            dataset = root / "samples.jsonl"
            dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n{\n", encoding="utf-8")
            with patch("audit_dataset.verify_trace", return_value=True), redirect_stdout(io.StringIO()) as stdout:
                code = audit_dataset.main(["--dataset", str(dataset), "--trace", str(trace_path)])
            report = json.loads(stdout.getvalue())

        self.assertEqual(1, code)
        self.assertEqual(1, report["unique_traces"])
        self.assertEqual(9, report["rows"])
        self.assertEqual(2, report["verified_rows"])
        self.assertEqual(1, report["untracked_rows"])
        self.assertEqual(6, report["invalid_rows"])
        self.assertEqual({
            issue: {"count": 1, "first_line": line}
            for line, issue in enumerate(
                ("trace_not_supplied", "invalid_step", "action_mismatch", "source_sample_mismatch",
                 "trace_metadata_mismatch", "invalid_json"),
                start=4,
            )
        }, report["issues"])

    def test_strict_audit_checks_position_in_supervision_and_comparisons(self):
        seed = 56
        move = Move(MoveType.COL_TO_HOME, 2)
        action = move_to_dict(move)
        provenance = trace_provenance({"seed": seed}, [move])
        trace_id = provenance["id"]
        index = {trace_id: (seed, provenance, [action])}
        row = {"seed": seed, "step_index": 0, "trace_provenance": provenance}
        actions = ({"action": action}, {"preferred_action": action, "source_sample": f"{trace_id}:0"})

        for fields in actions:
            with self.subTest(fields=fields):
                state = state_to_dict(FreeCellGame(seed=seed))
                sample = {**row, **fields, "state": state}
                self.assertEqual("verified", audit_dataset.check_row(sample, index, verify_state=True))
                card = state["columns"][0][0]
                card["value"] = float(card["value"])
                self.assertEqual("verified", audit_dataset.check_row(sample, index))
                self.assertEqual("state_mismatch", audit_dataset.check_row(sample, index, verify_state=True))

    def test_strict_audit_handles_repeated_and_decreasing_step_numbers(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        moves = game.clone().move_available_home_cards()
        self.assertEqual(2, len(moves))
        provenance = trace_provenance({"seed": seed}, moves)
        actions = [move_to_dict(move) for move in moves]
        rows = []
        for step, move in enumerate(moves):
            rows.append({"seed": seed, "step_index": step, "trace_provenance": provenance,
                         "state": state_to_dict(game), "action": actions[step]})
            self.assertTrue(game.apply_move(move))
        index = {provenance["id"]: (seed, provenance, actions)}

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "out_of_order.jsonl"
            dataset.write_text("\n".join(json.dumps(rows[step]) for step in (1, 1, 0, 1)), encoding="utf-8")
            with patch.object(audit_dataset, "load_trace_index", return_value=index):
                result = audit_dataset.audit_dataset(dataset, [], verify_state=True)

        self.assertEqual(4, result["verified_rows"])
        self.assertEqual({}, result["issues"])


if __name__ == "__main__":
    unittest.main()
