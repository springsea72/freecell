from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from os import utime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from fusion_routing import CHECKPOINT_DIGESTS, FusionRouting
from game_model import FreeCellGame
from initial_branch_search import solve_tail_progress_initial


class FusionRoutingCacheTests(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        directory = Path(contexts.enter_context(TemporaryDirectory()))
        self.action_path = directory / "action.pt"
        self.value_path = directory / "value.pt"
        self.action_path.write_bytes(b"action weights")
        self.value_path.write_bytes(b"value weights")
        contexts.enter_context(patch.dict(CHECKPOINT_DIGESTS, {
            "frozen": sha256(self.action_path.read_bytes()).hexdigest(),
            "shared_encoder": sha256(self.value_path.read_bytes()).hexdigest(),
        }))
        self.import_torch = contexts.enter_context(patch("learned_policy._import_torch"))
        self.load = contexts.enter_context(patch("learned_policy.load_model", side_effect=lambda *_a, **_kw: object()))
        self.prepare = contexts.enter_context(patch("learned_policy.prepare_legal_move_scorer", side_effect=lambda *_a, **_kw: Mock()))
        self.routing = FusionRouting(self.action_path, self.value_path, ())

    def test_concurrent_first_solves_share_models_and_get_separate_scorers(self):
        starting = Barrier(2)

        def load_models():
            starting.wait(timeout=5)
            return self.routing._opening_models()

        with ThreadPoolExecutor(max_workers=2) as workers:
            jobs = [workers.submit(load_models) for _ in range(2)]
            first, second = [job.result(timeout=10) for job in jobs]

        self.assertEqual(2, self.load.call_count)
        self.assertIs(first[0], second[0])
        self.assertIsNot(first[1], second[1])
        self.assertIs(self.prepare.call_args_list[0].args[0], self.prepare.call_args_list[1].args[0])
        for call in self.prepare.call_args_list:
            self.assertEqual({"reuse_prepared_model": True}, call.kwargs)

        another_session = FusionRouting(self.action_path, self.value_path, ())
        self.assertIsNot(another_session._opening_models()[0], first[0])
        self.assertEqual(4, self.load.call_count)

    def test_failed_second_checkpoint_load_keeps_the_pair_unpublished(self):
        self.value_path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
            self.routing._opening_models()
        self.assertEqual(1, self.load.call_count)
        self.prepare.assert_not_called()

        self.value_path.write_bytes(b"value weights")
        first = self.routing._opening_models()
        second = self.routing._opening_models()
        self.assertEqual(3, self.load.call_count)
        self.assertIs(first[0], second[0])

    def test_warm_session_checks_checkpoint_contents_even_with_same_timestamp(self):
        originally_loaded = self.routing._opening_models()[0]
        original_stat = self.value_path.stat()
        self.value_path.write_bytes(b"valve weights")
        utime(self.value_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
            self.routing._opening_models()
        self.prepare.assert_called_once()

        self.value_path.write_bytes(b"value weights")
        self.assertIs(originally_loaded, self.routing._opening_models()[0])
        self.assertEqual(2, self.load.call_count)

    def test_cancelled_initial_search_does_not_import_torch_or_load_models(self):
        for opening in ({"opening_selector": self.routing.select_opening}, {"opening_search": self.routing.search_opening}):
            with self.subTest(opening=opening):
                result = solve_tail_progress_initial(FreeCellGame(seed=5764), cancel_requested=lambda: True, **opening)
                self.assertEqual("cancelled", result.result.reason)
        self.import_torch.assert_not_called()
        self.load.assert_not_called()
