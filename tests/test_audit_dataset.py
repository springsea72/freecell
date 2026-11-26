import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import audit_dataset
from game_model import Move, MoveType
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


if __name__ == "__main__":
    unittest.main()
