import json
import tempfile
import unittest
from os import linesep
from pathlib import Path
from unittest.mock import patch

from benchmark import BenchmarkRecord
import compare_solver


class CompareSolverTests(unittest.TestCase):
    def test_pairs_same_seeds_and_budgets_in_alternating_order(self):
        order = []

        def run(seeds, max_nodes, max_depth, save_solved_traces, collapse_symmetries):
            seed, = seeds
            order.append((seed, collapse_symmetries))
            self.assertEqual(100, max_nodes)
            self.assertEqual(20, max_depth)
            mode = "symmetry" if collapse_symmetries else "original"
            self.assertEqual(output / mode, save_solved_traces)
            solved = collapse_symmetries == (seed == 251)
            return [BenchmarkRecord(
                seed, solved, "won" if solved else "max_nodes_exceeded",
                5, 6, 2, 3 if solved else 0, 0.1,
            )]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seed_file = root / "发牌.txt"
            seed_file.write_text("# benchmark\n251\n\n252 # second deal\n", encoding="utf-8")
            output = root / "run"
            with patch("compare_solver.run_benchmark", side_effect=run):
                report = compare_solver.compare(seed_file, output, max_nodes=100, max_depth=20)
            saved = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            legacy_bytes = (json.dumps(report, indent=2) + "\n").replace("\n", linesep).encode("utf-8")
            self.assertEqual(legacy_bytes, (output / "comparison.json").read_bytes())
            with self.assertRaises(FileExistsError):
                compare_solver.compare(seed_file, output, max_nodes=100, max_depth=20)

        self.assertEqual(report, saved)
        self.assertEqual([(251, False), (251, True), (252, True), (252, False)], order)
        self.assertEqual([251], report["only_symmetry"])
        self.assertEqual([252], report["only_original"])
        self.assertEqual(1, report["summary"]["original"]["solved_games"])
        self.assertEqual("symmetry/seed_000251.json", report["games"][0]["symmetry"]["trace"])
        self.assertIsNone(report["games"][0]["original"]["trace"])

    def test_rejects_invalid_seed_lists_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seed_file = root / "seeds.txt"
            output = root / "run"
            for contents, message in (
                ("# empty\n", "no seeds found"),
                ("251\n251\n", "duplicate seed 251"),
                ("251\ninvalid\n", "expected an integer seed"),
            ):
                with self.subTest(contents=contents):
                    seed_file.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        compare_solver.compare(seed_file, output, max_nodes=100, max_depth=20)
                    self.assertFalse(output.exists())

    def test_failed_publication_leaves_no_partial_comparison(self):
        record = BenchmarkRecord(251, False, "max_nodes_exceeded", 1, 1, 1, 0, 0.1)
        with tempfile.TemporaryDirectory() as tmpdir, patch("compare_solver.run_benchmark", return_value=[record]):
            root = Path(tmpdir)
            seed_file = root / "seeds.txt"
            seed_file.write_text("251\n", encoding="utf-8")
            output = root / "run"
            with patch.object(Path, "replace", side_effect=PermissionError("report could not be published")):
                with self.assertRaisesRegex(PermissionError, "report could not be published"):
                    compare_solver.compare(seed_file, output, max_nodes=100, max_depth=20)

            self.assertEqual([], list(output.iterdir()))


if __name__ == "__main__":
    unittest.main()
