import json
import tempfile
import unittest
from pathlib import Path

from audit_dataset import audit_dataset
from build_winning_action_sets import build_datasets
from comparison_dataset_builder import load_samples
from dataset_builder import write_jsonl
from game_model import FreeCellGame
from solver import solve
from trace_io import move_to_dict


class WinningActionSetsTests(unittest.TestCase):
    def test_matched_rows_keep_a_reference_and_verify_alternative_at_the_same_state(self):
        seed = 1
        game = FreeCellGame(seed=seed)
        solved = solve(game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solved.solved)
        for step, (original, alternate) in enumerate(zip(solved.moves, solved.moves[1:])):
            regular, reversed_order = game.clone(), game.clone()
            self.assertTrue(regular.apply_move(original) and regular.apply_move(alternate))
            if (original != alternate and reversed_order.apply_move(alternate)
                    and reversed_order.apply_move(original) and reversed_order == regular):
                break
            self.assertTrue(game.apply_move(original))
        else:
            self.fail("expected two interchangeable moves in the fixed solution")

        prefix = [move_to_dict(move) for move in solved.moves[:step]]
        tail = [move_to_dict(move) for move in solved.moves[step + 2:]]
        selected, other = move_to_dict(original), move_to_dict(alternate)
        stats = dict(observed="solved", solved=True, reason="won", explored_nodes=1, generated_nodes=1, max_frontier=1)
        pair = dict(seed=seed, step_index=step, prefix=prefix, trace_move=selected, alternative=other, outcomes={
            "5000": {"trace_move": {**stats, "moves": [other, *tail]},
                     "alternative": {**stats, "moves": [selected, *tail]}},
        })
        report = dict(version=1, source_type="policy", probe_max_depth=200, probe_collapse_symmetries=True,
                      budgets={"5000": {}}, pairs=[pair, pair],
                      source_records=[dict(seed=seed, won=False, moves=[*prefix, selected])])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source, base = root / "report.json", root / "base.jsonl"
            source.write_text(json.dumps(report), encoding="utf-8")
            write_jsonl(base, [])
            manifest = build_datasets([source], base, root / "out", 5000)
            single, = load_samples(manifest["datasets"]["single_action"]["path"])
            multi, = load_samples(manifest["datasets"]["multiple_actions"]["path"])
            traces = [row["path"] for row in manifest["traces"]]
            self.assertEqual(2, len(traces))
            proof, = multi.pop("winning_alternatives")
            self.assertEqual(single, multi)
            self.assertEqual(other, multi["legal_moves"][proof["action_index"]])
            audited = audit_dataset(manifest["datasets"]["multiple_actions"]["path"], traces)
            self.assertEqual(1, audited["verified_rows"])

            shortest = build_datasets([source], base, root / "shortest", 5000, reference="shortest")
            self.assertEqual("shortest", shortest["reference"])
            tied, = load_samples(shortest["datasets"]["single_action"]["path"])
            self.assertEqual(single, tied)

            wrong = root / "wrong.jsonl"
            later = {**proof, "step_index": step + 1, "trace_provenance": single["trace_provenance"]}
            write_jsonl(wrong, [{**single, "winning_alternatives": [later]}])
            failed = audit_dataset(wrong, traces)
            self.assertEqual({"winning_alternative_state_mismatch"}, set(failed["issues"]))
