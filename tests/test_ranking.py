"""Causality, optimization and checkpoint tests for the learned ranking heads."""

import math
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from model.contrastive import TargetLayout
from model.ranking import RetrievalHead
from model.STCCR import STCCR, STCCR_ModelConfig


def classifier(task):
    return STCCR(STCCR_ModelConfig(
        loc_size=5, loc_emb_size=4, uid_size=3, user_emb_size=4, hidden_size=6,
        tim_emb_size=4, geohash_size=2, category_size=2, category_vector=torch.eye(5),
        downstream=task, num_layers=1, rnn_type="BiGRU",
    ))


def observations():
    return SimpleNamespace(
        X_all_loc=torch.tensor([[0, 1, 0, 0], [1, 2, 1, 3]]),
        X_all_tim=torch.tensor([[3, 5, 0, 0], [4, 6, 7, 8]]),
        X_tau=torch.zeros(2, 4), X_all_geohash=torch.zeros(2, 4, 12),
        X_lengths=[2, 4], target_lengths=[1, 3], X_users=torch.tensor([0, 2]),
        Y_location=torch.tensor([2, 1, 3, 0]),
    )


class RankingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_learned_return_scores_add_over_the_observed_prefix(self):
        head = RetrievalHead(2, 3, 4, "POI")
        with torch.no_grad():
            head.revisit[:3].copy_(torch.tensor([-1., 2., 3.]) / head.scale)
        loc = torch.tensor([[0, 0, 1]])
        layout = TargetLayout([3], [3], loc)
        scores = head.predict(loc, torch.tensor([0]), layout, torch.ones(3, 4))
        expected = torch.tensor([[-1., 0., 0.], [1., 0., 0.], [5., -1., 0.]])
        torch.testing.assert_close(scores, expected)

    def test_link_attention_ignores_padding_and_retains_venue_zero(self):
        head = RetrievalHead(2, 3, 4, "TUL")
        with torch.no_grad():
            head.venue[:2].copy_(head.user / (2 * head.scale))
            head.attention[1] = math.log(2)
            head.attention[2] = 100
        scores = head.link(torch.tensor([[0, 1, 2], [1, 0, 2]]), torch.tensor([2, 1]))
        torch.testing.assert_close(scores, torch.tensor([[1 / 3, 2 / 3], [0., 1.]]))

    def test_task_cross_entropy_trains_all_retrieval_parameters(self):
        for task in ("POI", "TUL"):
            with self.subTest(task=task):
                batch, model = observations(), classifier(task)
                labels = batch.Y_location if task == "POI" else batch.X_users
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                # Zero-initialized venue factors acquire signal on step one.
                # The second step also updates the query and attention.
                for _ in range(2):
                    optimizer.zero_grad()
                    loss, logits, _ = model(batch, mode="train", return_logits=True)
                    torch.testing.assert_close(loss, F.cross_entropy(logits, labels))
                    loss.backward()
                    optimizer.step()
                for name, parameter in model.retrieval.named_parameters():
                    self.assertGreater(parameter.grad.abs().max().item(), 0., msg=name)
                self.assertIsNone(model.history_prior)

    def test_nonzero_residuals_cannot_see_future_or_tul_labels(self):
        for task in ("POI", "TUL"):
            with self.subTest(task=task), torch.no_grad():
                batch, model = observations(), classifier(task).eval()
                for p in model.retrieval.parameters():
                    p.normal_()
                before = model(batch, return_logits=True)[1]
                batch.X_all_loc[0, 2:] = 4  # padding
                if task == "POI":
                    batch.X_all_loc[1, -1] = 4
                    batch.Y_location.zero_()
                else:
                    batch.X_users.fill_(1)
                after = model(batch, return_logits=True)[1]
                if task == "POI":
                    torch.testing.assert_close(before[:-1], after[:-1])
                    self.assertFalse(torch.equal(before[-1], after[-1]))
                else:
                    torch.testing.assert_close(before, after)

    def test_strict_legacy_migration_resets_only_the_new_branch(self):
        for task in ("POI", "TUL"):
            with self.subTest(task=task), torch.no_grad():
                batch, model = observations(), classifier(task).eval()
                state = {k: v for k, v in model.state_dict().items()
                         if not k.startswith("retrieval.")}
                expected = model(batch, return_logits=True)[1]
                for p in model.retrieval.parameters():
                    p.normal_()
                model.load_state_dict(state, strict=True)
                torch.testing.assert_close(model(batch, return_logits=True)[1], expected)
                damaged = model.state_dict()
                del damaged["retrieval.venue"]
                with self.assertRaisesRegex(RuntimeError, "retrieval.venue"):
                    model.load_state_dict(damaged, strict=True)


if __name__ == "__main__":
    unittest.main()
