"""Validation must not leak held-out state into subsequent training."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch.utils.data import DataLoader

from model.pretraining import validation_contrast
from model.STCCR import STCCR, STCCR_ModelConfig
from model.STCCR_TP import STCCR_TP, STCCR_TP_ModelConfig


def examples(indices):
    ids = torch.tensor(indices)
    users = ids % 3
    loc = torch.stack([ids % 7, (ids + 1) % 7], dim=1)
    return SimpleNamespace(
        X_location=loc, X_all_loc=loc, X_length=[2] * len(ids), X_lengths=[2] * len(ids),
        X_user=users, X_users=users, X_all_geohash=torch.randn(len(ids), 2, 12),
        X_tau=torch.randn(len(ids), 2), X_all_tim=loc + 4,
    )


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6)
        self.cfg = dict(paper_mode=True, loc_emb_size=4, tim_emb_size=4, user_emb_size=3,
                        category_size=4, geohash_size=4, category_vector=torch.eye(7),
                        uid_size=3, num_layers=2, hidden_size=6, k=4, theta=.09)

    def test_deterministic_loss_preserves_queue_rng_modes_and_buffers(self):
        for task in ("POI", "TUL", "TP"):
            with self.subTest(task=task):
                if task == "TP":
                    model = STCCR_TP(STCCR_TP_ModelConfig(
                        **self.cfg, loc_num=7, dropout=.5,
                    )).eval()
                else:
                    model = STCCR(STCCR_ModelConfig(
                        **self.cfg, loc_size=7, downstream=task,
                    ))
                loader = DataLoader(range(7), batch_size=3, shuffle=True, collate_fn=examples,
                                    generator=torch.Generator().manual_seed(14))
                queue = torch.randn(2, 8, model.hidden_size)
                original = queue.clone()
                state = deepcopy(model.state_dict())
                modes = [layer.training for layer in model.modules()]
                generator_state = loader.generator.get_state()
                rng = torch.get_rng_state()
                first = validation_contrast(model, loader, task, queue)
                self.assertGreater(first, 0.)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertTrue(torch.equal(generator_state, loader.generator.get_state()))
                self.assertTrue(torch.equal(original, queue))
                self.assertEqual(modes, [layer.training for layer in model.modules()])
                torch.testing.assert_close(state, model.state_dict(), rtol=0, atol=0)
                torch.rand(13)
                self.assertEqual(first, validation_contrast(model, loader, task, queue))

    def test_singletons_skipped_and_error_restores_state(self):
        model = STCCR(STCCR_ModelConfig(**self.cfg, loc_size=7)).eval()
        a, b = examples([2]), examples([1, 4])
        self.assertEqual(validation_contrast(model, [a, b], "POI", None),
                         validation_contrast(model, [b], "POI", None))
        with self.assertRaisesRegex(ValueError, "two sequences"):
            validation_contrast(model, [a], "POI", None)
        rng = torch.get_rng_state()
        with self.assertRaisesRegex(ValueError, "downstream"):
            validation_contrast(model, [b], "TUL", None)
        self.assertFalse(any(layer.training for layer in model.modules()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
