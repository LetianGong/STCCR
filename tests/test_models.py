"""Small CPU reference checks for the STCCR paper objectives and task heads."""

import math
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from model.calibration import HistoryPrior, calibrate
from model.contrastive import (
    angular_loss, balanced_assignments, cross_view_loss, reweighted_loss,
)
from model.STCCR import STCCR, STCCR_ModelConfig, target_ranks
from model.STCCR_TP import STCCR_TP, STCCR_TP_ModelConfig


def model_for(task, rnn="GRU", decoder="MAE"):
    args = dict(loc_emb_size=5, hidden_size=8, uid_size=3, user_emb_size=8,
                rnn_type=rnn, num_layers=1, k=3, momentum=0.75)
    if task == "TP":
        return STCCR_TP(STCCR_TP_ModelConfig(
            **args, loc_num=7, decoder_name=decoder, shift_init=1.0,
            scale_init=2.0, dropout=0.2, n_components=2,
        ))
    return STCCR(STCCR_ModelConfig(
        **args, loc_size=7, tim_emb_size=4, geohash_size=3, category_size=2,
        category_vector=torch.randn(7, 1, 768), downstream=task,
    ))


def batch_for(task):
    # Unsorted histories, one singleton, valid POI 0 and zero time gaps.
    fields = dict(target_lengths=[1, 2], X_tau=torch.tensor([[0., 0., 0.], [0., 3., 4.]]),
                  Y_tau=torch.tensor([[0., 0.], [4., 8.]]))
    loc = torch.tensor([[0, 0, 0], [1, 2, 3]])
    users = torch.tensor([2, 0])
    if task == "TP":
        return SimpleNamespace(**fields, X_location=loc, X_user=users,
                               X_length=torch.tensor([1, 3]))
    return SimpleNamespace(**fields, X_all_loc=loc, X_users=users, X_lengths=[1, 3],
                           X_all_tim=torch.tensor([[4, 0, 0], [3, 4, 8]]),
                           X_all_geohash=torch.randn(2, 3, 12),
                           Y_location=torch.tensor([5, 3, 0]))


class ObjectiveTests(unittest.TestCase):
    def test_assignments_have_uniform_prototype_mass_and_are_stable(self):
        logits = torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]], requires_grad=True)
        q = balanced_assignments(logits, epsilon=1e-5)
        self.assertFalse(q.requires_grad)
        torch.testing.assert_close(q.sum(dim=0), torch.full((2,), 1.5))
        torch.testing.assert_close(q.sum(dim=1), torch.ones(3))

    def test_reweighting_excludes_same_topic_and_normalizes(self):
        vectors = torch.eye(3, requires_grad=True)
        assignments = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
        # All eligible distances equal one, so each eligible negative weighs two.
        expected = (2 * math.log1p(2 / math.e) + math.log1p(4 / math.e)) / 3
        loss = reweighted_loss(vectors, vectors, assignments, 1.0)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        empty = reweighted_loss(vectors, vectors, torch.ones(3, 1), 1.0)
        self.assertEqual(empty.item(), 0.0)
        (loss + empty).backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())

    def test_angular_margin_only_affects_positives_and_detaches_keys(self):
        online = torch.tensor([[1., 0.], [1., 1.]], requires_grad=True)
        keys = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        loss = angular_loss(online, keys, temperature=0.5, margin=0.2)
        ref = torch.tensor([[math.cos(0.2), 0.],
                            [2 ** -0.5, math.cos(math.pi / 4 + 0.2)]])
        self.assertAlmostEqual(loss.item(), F.cross_entropy(2 * ref, torch.arange(2)).item(), places=4)
        loss.backward()
        self.assertTrue(torch.isfinite(online.grad).all())
        self.assertIsNone(keys.grad)

    def test_bidirectional_cross_view_and_temperature_grad(self):
        x = torch.eye(2)
        y = torch.tensor([[1., 0.], [0.6, 0.8]])
        log_t = torch.tensor(math.log(0.5), requires_grad=True)
        scores = 2 * x @ y.T
        expected = sum(F.cross_entropy(z, torch.arange(2)) for z in (scores, scores.T)) / 2
        actual = cross_view_loss(x, y, log_t)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertNotEqual(log_t.grad.item(), 0.)

    def test_exact_rank_tie_break(self):
        scores = torch.tensor([[3., 3., 4.], [1., 0., 1.]])
        torch.testing.assert_close(target_ranks(scores, torch.tensor([1, 0])), torch.tensor([3, 1]))


class CalibrationTests(unittest.TestCase):
    def test_sparse_frequency_prior_excludes_padding_and_tul_labels(self):
        train = batch_for("TUL")
        prior = HistoryPrior([train], 3, 7, "TUL")
        query = SimpleNamespace(X_all_loc=torch.tensor([[0, 3], [1, 2]]), X_lengths=[1, 2])
        # Training user 2 visited 0 once. User 0 visited 1, 2 and 3.
        self.assertEqual(len(prior.keys), 4)
        scores = prior(query)
        self.assertEqual(scores.argmax(dim=1).tolist(), [2, 0])
        query.X_users = torch.tensor([0, 1])
        torch.testing.assert_close(prior(query), scores)
        query.X_all_loc[0, 1] = 4
        torch.testing.assert_close(prior(query), scores)
        self.assertEqual(len(prior.state_dict()), 0)

    def test_poi_fitting_uses_training_inputs_only_and_repeats_per_target(self):
        train = batch_for("POI")
        del train.Y_location
        del train.Y_tau
        prior = HistoryPrior([train], 3, 7, "POI")
        scores = prior(train)
        self.assertEqual(scores.shape, (3, 7))
        torch.testing.assert_close(scores[1], scores[2])
        self.assertAlmostEqual(scores[0, 0].item(), math.log(5), places=6)
        self.assertEqual(scores[0, 5].item(), 0.)

    def test_validation_selects_prior_without_mutating_checkpoint(self):
        model = model_for("TUL")
        with torch.no_grad():
            model.dense.weight.zero_()
            model.dense.bias.zero_()
        state = deepcopy(model.state_dict())
        batch = batch_for("TUL")
        result = calibrate(model, [batch], [batch])
        self.assertGreater(result["history_weight"], 0.)
        self.assertEqual(model(batch, return_ranks=True)[1].tolist(), [1, 1])
        torch.testing.assert_close(model.state_dict(), state)
        logits = model(batch, return_logits=True)[1]
        batch.X_users = (batch.X_users + 1) % model.user_size
        torch.testing.assert_close(logits, model(batch, return_logits=True)[1])
        model.load_state_dict(state)
        self.assertIsNone(model.history_prior)
        self.assertEqual(model.history_weight, 0.)

    def test_time_adjustment_is_validation_weighted_median(self):
        class FixedTimeModel(torch.nn.Module):
            downstream = "TP"

            def forward(self, batch, **kwargs):
                return None, torch.tensor([1., 2., 10.]), None, torch.tensor([9., 2., 20.])

        model = FixedTimeModel()
        result = calibrate(model, [], [None])
        self.assertEqual(result["time_scale"], 2.)
        self.assertFalse(model.training)


class TaskTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)

    def test_backward_all_tasks_queue_overflow_and_ema(self):
        for task in ("POI", "TUL", "TP"):
            for rnn in ("GRU", "LSTM", "BiGRU", "BiLSTM"):
                with self.subTest(task=task, rnn=rnn):
                    model = model_for(task, rnn)
                    online = next(model.temporal_encoder.parameters())
                    key = next(model.temporal_encoder_momentum.parameters())
                    torch.testing.assert_close(online, key)
                    self.assertFalse(key.requires_grad)
                    queue = torch.zeros(2, 1, 8)
                    for _ in range(2):
                        loss, pred, aux, returned, *_ = model(
                            batch_for(task), mode="train", cont_conf=[1, 1, 0, 1], queue=queue)
                        self.assertIs(returned, queue)
                        self.assertTrue(queue.any())
                        self.assertEqual(len(pred), 2 if task == "TUL" else 3)
                        (loss + sum(aux)).backward()
                        self.assertTrue(all(torch.isfinite(p.grad).all()
                                            for p in model.parameters() if p.grad is not None))
                        self.assertIsNotNone(model.log_temperature.grad)
                        self.assertIsNone(key.grad)
                    before = key.clone()
                    with torch.no_grad():
                        online.add_(1)
                    model.update_momentum()
                    torch.testing.assert_close(key, before + 0.25)

    def test_no_target_or_future_leakage(self):
        for task in ("POI", "TP", "TUL"):
            for rnn in ("GRU", "BiGRU"):
                with self.subTest(task=task, rnn=rnn):
                    model = model_for(task, rnn).eval()
                    batch = batch_for(task)
                    changed = deepcopy(batch)
                    changed.Y_tau.add_(42)
                    observed = []
                    head = model.linear0 if task == "TP" else model.dense
                    head.register_forward_hook(lambda _, args, out: observed.append(out.detach()))
                    if task == "TUL":
                        changed.X_users.fill_(1)
                    else:
                        changed.X_tau[1, 2] = 1200
                        if task == "TP":
                            changed.X_location[1, 2] = 6
                        else:
                            changed.X_all_loc[1, 2] = 6
                            changed.X_all_tim[1, 2] = 42
                    model(batch)
                    model(changed)
                    # Only the final target may depend on the last check-in.
                    torch.testing.assert_close(observed[0][:2], observed[1][:2])

    def test_eval_cannot_mutate_queue_or_buffers(self):
        for task in ("POI", "TP", "TUL"):
            model = model_for(task).eval()
            initial = deepcopy(model.state_dict())
            queue = torch.zeros(2, 4, 8)
            batch = batch_for(task)
            with torch.no_grad():
                loss, pred, *_ = model(batch, mode="train", cont_conf=[1, 1, 1, 1], queue=queue)
                self.assertFalse(loss.requires_grad)
                model.update_momentum()
                torch.testing.assert_close(pred, model(batch, mode="test")[1])
            torch.testing.assert_close(initial, model.state_dict())
            self.assertFalse(queue.any())

    def test_singleton_preserves_dimensions_and_rank_modes(self):
        model = model_for("POI")
        batch = batch_for("POI")
        for key, value in vars(batch).items():
            setattr(batch, key, value[:1, :1] if torch.is_tensor(value) and value.ndim > 1
                    else value[:1])
        _, ids, aux, _ = model(batch, mode="train", cont_conf=[1, 1, 0, 1])
        self.assertTrue(torch.isfinite(sum(aux)))
        self.assertEqual(ids.shape, (1, 7))
        rank = model(batch, return_ranks=True)[1]
        torch.testing.assert_close(rank, (ids == 5).nonzero()[:, 1] + 1)
        self.assertIsNone(model(batch, skip_ranking=True)[1])
        self.assertNotIn("category_vector", model.state_dict())

    def test_pretraining_requires_no_downstream_targets(self):
        for task in ("POI", "TUL", "TP"):
            model = model_for(task)
            batch = batch_for(task)
            del batch.Y_tau
            if task != "TP":
                del batch.Y_location
            if task == "TUL":
                del batch.X_users
            losses, queue = model(batch, mode="pretrain")
            self.assertIsNone(queue)
            sum(losses).backward()
            head = model.linear0 if task == "TP" else model.dense
            self.assertIsNone(head.weight.grad)
            self.assertIsNotNone(model.emb_loc.weight.grad)

    def test_legacy_gru_checkpoint_requires_active_layers(self):
        for task in ("POI", "TUL", "TP"):
            model = model_for(task)
            state = model.state_dict()
            state.pop("log_temperature")
            state["projection.0.weight"] = torch.randn(5, 5)
            if task == "TP":
                state["hypernet.first_bias"] = torch.randn(6)
                state["temporal_encoder.weight_ih_l0"] = torch.randn(5, 1)
                with self.assertRaisesRegex(ValueError, "MAE"):
                    model_for(task, decoder="LogNormMix").load_state_dict(state)
            model.load_state_dict(state, strict=True)
            state.pop("emb_loc.weight")
            with self.assertRaisesRegex(RuntimeError, "emb_loc"):
                model.load_state_dict(state, strict=True)

    def test_tp_log_normal_mixture_and_valid_zero(self):
        model = model_for("TP", decoder="LogNormMix")
        with torch.no_grad():
            model.hypernet.first_linear.weight.zero_()
            model.hypernet.first_bias.copy_(torch.tensor([0., 0., 0., 1., 0., 0.]))
        loss, means, _, truth = model(batch_for("TP"), return_tensor=True)
        expected = (math.exp(1 + 2) + math.exp(3 + 2)) / 2
        torch.testing.assert_close(means, torch.full((3, 1), expected))
        torch.testing.assert_close(truth, torch.tensor([0., 4., 8.]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.hypernet.first_linear.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
