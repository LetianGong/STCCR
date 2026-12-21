"""Paper-mode inputs, prefix packing, downstream heads and time likelihood."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch.distributions import Categorical, LogNormal, MixtureSameFamily
from torch.nn.utils.rnn import pack_padded_sequence

from model.contrastive import TargetLayout
from model.STCCR import STCCR, STCCR_ModelConfig
from model.STCCR_TP import STCCR_TP, STCCR_TP_ModelConfig


def paper_model(task):
    config = dict(paper_mode=True, loc_emb_size=4, tim_emb_size=3, user_emb_size=4,
                  category_size=2, geohash_size=3, category_vector=torch.eye(7),
                  uid_size=3, num_layers=1, hidden_size=6, k=4, theta=.09)
    if task == "TP":
        return STCCR_TP(STCCR_TP_ModelConfig(
            **config, loc_num=7, shift_init=1.25, scale_init=1.2, n_components=2,
        ))
    return STCCR(STCCR_ModelConfig(**config, loc_size=7, downstream=task))


def sample():
    loc = torch.tensor([[1, 4, 0], [0, 3, 2]])
    users = torch.tensor([1, 0])
    return SimpleNamespace(
        X_all_loc=loc, X_location=loc, X_users=users, X_user=users,
        X_lengths=[2, 3], X_length=torch.tensor([2, 3]), target_lengths=[1, 2],
        X_tau=torch.tensor([[0., -.75, 0.], [0., .75, .125]]),
        X_all_tim=torch.tensor([[23, 0, 0], [12, 24, 47]]),
        X_all_geohash=torch.randn(2, 3, 12),
        Y_location=torch.tensor([6, 2, 0]), Y_tau=torch.tensor([[0., 0.], [1., 8.]]),
    )


class PaperModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(104)

    def test_pretraining_uses_one_view_pair_per_sequence_without_targets(self):
        for task in ("POI", "TUL", "TP"):
            model = paper_model(task)
            inputs = sample()
            del inputs.target_lengths, inputs.Y_tau, inputs.Y_location
            if task == "TUL":
                del inputs.X_user, inputs.X_users
            self.assertTrue(model.temporal_encoder.bidirectional)
            self.assertEqual(model.emb_tim.num_embeddings, 48)
            self.assertEqual(model.temporal_encoder.input_size, 4)
            self.assertFalse(hasattr(model, "retrieval") or hasattr(model, "rhythm"))
            spatial = model.rnn if task == "TP" else model.spatial_encoder
            first = model.projection_head1 if task == "TP" else model.projection_head[0]
            self.assertEqual(first.out_features, 512)
            self.assertTrue(spatial.bidirectional)
            self.assertEqual(spatial.input_size, 9)
            queue = torch.zeros(2, 5, model.hidden_size)
            losses, _ = model(inputs, mode="pretrain", queue=queue)
            self.assertTrue(queue[:, :2].norm(dim=2).gt(0).all())
            self.assertFalse(queue[:, 2:].any())
            sum(losses).backward()
            for layer in (model.category_dense, model.geohash_dense, model.emb_tim):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(layer.weight.grad.abs().sum(), 0)
            self.assertIsNone(next(model.temporal_encoder_momentum.parameters()).grad)
            head = model.hypernet if task == "TP" else model.dense
            self.assertTrue(all(param.grad is None for param in head.parameters()))

    def test_classification_is_the_linear_head_and_tul_never_sees_identity(self):
        for task in ("POI", "TUL"):
            model = paper_model(task).eval()
            inputs = sample()
            outputs = []
            hook = model.dense.register_forward_hook(lambda layer, args, y: outputs.append(y))
            logits = model(inputs, return_logits=True)[1]
            hook.remove()
            torch.testing.assert_close(logits, outputs[0], rtol=0, atol=0)
            if task == "TUL":
                inputs.X_users.add_(1)
                torch.testing.assert_close(logits, model(inputs, return_logits=True)[1])
            restored = paper_model(task).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(logits, restored(inputs, return_logits=True)[1])

    def test_bidirectional_prefix_masks_future_locations_clocks_and_targets(self):
        original = sample()
        changed = deepcopy(original)
        changed.X_all_loc[1, 2] = 6
        changed.X_all_geohash[1, 2] += 100
        changed.X_all_tim[1, 2] = 1
        changed.X_tau[1, 2] = -2.
        changed.Y_tau.add_(25)
        changed.Y_location.zero_()
        for task in ("POI", "TP"):
            model = paper_model(task).eval()
            kwargs = {"return_logits": True} if task == "POI" else {"mode": "test"}
            a = model(original, **kwargs)[1]
            b = model(changed, **kwargs)[1]
            torch.testing.assert_close(a[:2], b[:2])
            self.assertFalse(torch.allclose(a[2], b[2]))

    def test_time_density_and_mean_match_log_normal_mixture_in_minutes(self):
        model = paper_model("TP").eval()
        logits = torch.tensor([.2, -.7])
        means = torch.tensor([-.5, .4])
        log_scales = torch.tensor([-.3, .2])
        with torch.no_grad():
            model.hypernet.first_linear.weight.zero_()
            model.hypernet.first_bias.copy_(torch.cat([logits, means, log_scales]))
        mixture = MixtureSameFamily(Categorical(logits=logits),
                                    LogNormal(1.25 + 1.2 * means, 1.2 * log_scales.exp()))
        inputs = sample()
        loss, prediction, _, target, nll = model(
            inputs, mode="test", return_tensor=True, return_nll=True,
        )
        torch.testing.assert_close(target, torch.tensor([0., 1., 8.]))
        torch.testing.assert_close(prediction, mixture.mean.expand(3, 1))
        torch.testing.assert_close(nll, -mixture.log_prob(target.clamp_min(.01)))
        expected = (target - mixture.mean).abs().mean()
        torch.testing.assert_close(loss, expected)
        restored = paper_model("TP").eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(inputs, mode="test", return_nll=True)[-1], nll)

    def test_packing_indices_matches_expanded_prefix_values_and_gradients(self):
        x = torch.randn(3, 6, 4, requires_grad=True)
        layout = TargetLayout([3, 6, 4], [2, 3, 2], x)
        rnn = torch.nn.GRU(4, 5, batch_first=True, bidirectional=True)
        packed = layout.pack(x, rnn)
        reference = pack_padded_sequence(x[layout.rows], layout.prefixes, batch_first=True,
                                         enforce_sorted=False)
        self.assertEqual(len(packed.data), int(layout.prefixes.sum()))
        actual = layout.encode(rnn, packed)
        expected = layout.encode(rnn, reference)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                                   torch.autograd.grad(expected.sum(), x)[0])


if __name__ == "__main__":
    unittest.main()
