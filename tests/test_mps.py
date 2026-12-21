"""Optional Apple GPU checks plus device selection on CPU-only installations."""

from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from model.pretraining import validation_contrast
from model.STCCR import STCCR, STCCR_ModelConfig
from model.STCCR_TP import STCCR_TP, STCCR_TP_ModelConfig
from training import _evaluate, read_options


class DeviceTests(unittest.TestCase):
    def test_unavailable_mps_is_rejected_before_loading_archives(self):
        with patch.object(torch.backends.mps, "is_available", return_value=False), \
                redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            read_options("STCCR_wee_TUL.conf", ["--device", "mps"])


@unittest.skipUnless(torch.backends.mps.is_available(), "Apple GPU required")
class MPSTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.config = dict(paper_mode=True, loc_emb_size=4, tim_emb_size=4, user_emb_size=4,
                           category_size=3, geohash_size=3, category_vector=torch.eye(7),
                           uid_size=3, num_layers=1, hidden_size=6, k=4, theta=.09)
        loc = torch.tensor([[2, 3], [1, 5]], device="mps")
        ids = torch.tensor([2, 0], device="mps")
        self.batch = SimpleNamespace(
            X_all_loc=loc, X_location=loc, X_users=ids, X_user=ids,
            X_lengths=[2, 2], X_length=[2, 2], target_lengths=[1, 2],
            X_tau=torch.tensor([[0., -.5], [0., .5]], device="mps"),
            X_all_tim=loc + 2, X_all_geohash=torch.ones(2, 2, 12, device="mps"),
            Y_location=torch.tensor([1, 5, 6], device="mps"),
            Y_tau=torch.tensor([[0.1, 0.], [2., 5.]], device="mps"),
        )

    def test_validation_preserves_generator_and_queue(self):
        model = STCCR(STCCR_ModelConfig(**self.config, loc_size=7, downstream="TUL"))
        model.enable_bit_geohash()
        model.to("mps")
        queue = torch.randn(2, 5, model.hidden_size, device="mps")
        original = queue.clone()
        state = torch.mps.get_rng_state()
        first = validation_contrast(model, [self.batch], "TUL", queue)
        self.assertTrue(torch.equal(state, torch.mps.get_rng_state()))
        self.assertTrue(torch.equal(original, queue))
        torch.rand(11, device="mps")
        self.assertAlmostEqual(first, validation_contrast(model, [self.batch], "TUL", queue),
                               places=5)

    def test_classification_and_time_metrics_use_full_precision(self):
        for task in ("POI", "TUL", "TP"):
            if task == "TP":
                model = STCCR_TP(STCCR_TP_ModelConfig(**self.config, loc_num=7))
            else:
                model = STCCR(STCCR_ModelConfig(**self.config, loc_size=7, downstream=task))
            model.to("mps").eval()
            values = _evaluate(model, [self.batch], task)
            if task == "TP":
                _, pred, _, truth, nll = model(
                    self.batch, mode="test", return_tensor=True, return_nll=True)
                error = (pred.cpu().flatten().double() - truth.cpu().double()).abs()
                self.assertAlmostEqual(values["mae"], error.mean().item())
                self.assertAlmostEqual(values["nll_nats"], nll.cpu().double().mean().item())
            else:
                ranks = model(self.batch, return_ranks=True)[1].cpu().double()
                self.assertAlmostEqual(values["mrr"], ranks.reciprocal().mean().item())


if __name__ == "__main__":
    unittest.main()
