"""Paper-mode inputs, prefix packing, downstream heads and time likelihood."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch.distributions import Categorical, LogNormal, MixtureSameFamily
from torch.nn.utils.rnn import pack_padded_sequence

from model.contrastive import TargetLayout
from model.geohash import GeohashBits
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

    def test_tul_pool_counts_repeats_and_valid_zero_venues_only(self):
        model = paper_model("TUL")
        model.enable_tul_pool()
        embeddings = torch.eye(4, requires_grad=True)
        visits = embeddings[torch.tensor([[0, 0, 1, 2], [3, 0, 0, 0]])]
        summary = model.pooled_venues(visits, torch.tensor([3, 1]))
        expected = torch.tensor([[2., 1., 0., 0.], [0., 0., 0., 1.]])
        torch.testing.assert_close(summary, 2 * torch.nn.functional.normalize(expected))
        summary.sum().backward()
        self.assertGreater(embeddings.grad[0].norm(), 0)
        self.assertEqual(embeddings.grad[2].norm(), 0)

    def test_tul_pool_is_label_free_and_reloads_strictly(self):
        model = paper_model("TUL")
        model.enable_bit_geohash()
        rng = torch.get_rng_state()
        model.enable_tul_pool()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        inputs = sample()
        inputs.X_all_geohash.fill_(11)
        model.eval()
        loss, logits, _ = model(inputs, return_logits=True)
        loss.backward()
        self.assertGreater(model.tul_pool.weight.grad.norm(), 0.)
        self.assertGreater(model.emb_loc.weight.grad.norm(), 0.)
        modified = deepcopy(inputs)
        modified.X_all_loc[0, 2] = 6
        modified.X_users.add_(1)
        del modified.Y_tau, modified.Y_location, modified.target_lengths
        torch.testing.assert_close(model(modified, return_logits=True)[1], logits)
        restored = paper_model("TUL")
        restored.enable_bit_geohash()
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(model.state_dict())
        restored.enable_tul_pool()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored.eval()(modified, return_logits=True)[1], logits)
        with self.assertRaisesRegex(ValueError, "TUL"):
            paper_model("POI").enable_tul_pool()

    def test_tul_pool_changes_only_supervised_readout(self):
        model = paper_model("TUL")
        pooled = deepcopy(model)
        pooled.enable_tul_pool()
        inputs = sample()
        del inputs.X_users, inputs.X_user, inputs.Y_location, inputs.Y_tau
        rng = torch.get_rng_state()
        base_losses = model(inputs, mode="pretrain")[0]
        torch.set_rng_state(rng)
        losses = pooled(inputs, mode="pretrain")[0]
        torch.testing.assert_close(losses, base_losses, rtol=0, atol=0)
        sum(losses).backward()
        self.assertIsNone(pooled.tul_pool.weight.grad)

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

    def test_binary_geohash_decodes_the_release_alphabet(self):
        layer = GeohashBits(60)
        with torch.no_grad():
            layer.projection.weight.copy_(torch.eye(60))
        alphabet = "0123456789bcdefghjkmnpqrstuvwxyz"
        digits = torch.tensor([int(char, 36) for char in alphabet])
        observed = layer(digits[:, None].expand(32, 12)).view(32, 12, 5)
        expected = torch.tensor([[1. if b == "1" else -1. for b in f"{i:05b}"]
                                 for i in range(32)])
        torch.testing.assert_close(observed, expected[:, None].expand_as(observed))
        for invalid in (10, 18, 21, 24, .5, -1, 36):
            with self.assertRaisesRegex(ValueError, "geohash"):
                layer(torch.full((1, 12), invalid))

    def test_binary_geohash_locality_identity_safety_and_replay(self):
        inputs = sample()
        inputs.X_all_geohash.fill_(11)
        changed = deepcopy(inputs)
        changed.X_all_geohash[1, 2] = 35
        for task in ("POI", "TUL", "TP"):
            model = paper_model(task)
            rng = torch.get_rng_state()
            model.enable_bit_geohash()
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            model.prefix_budget = 2
            kwargs = {"mode": "test"} if task == "TP" else {"return_logits": True}
            model.eval()
            loss, prediction, _ = model(inputs, **kwargs)[:3]
            loss.backward()
            self.assertGreater(model.geohash_dense.projection.weight.grad.abs().sum(), 0.)
            restored = paper_model(task)
            with self.assertRaises(RuntimeError):
                restored.load_state_dict(model.state_dict())
            restored.enable_bit_geohash()
            restored.load_state_dict(model.state_dict())
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(prediction, restored(inputs, **kwargs)[1])
                if task == "TUL":
                    altered = deepcopy(inputs)
                    altered.X_users.add_(1)
                    torch.testing.assert_close(prediction, restored(altered, **kwargs)[1])
                else:
                    result = model(changed, **kwargs)[1]
                    torch.testing.assert_close(prediction[:2], result[:2])
                    self.assertFalse(torch.allclose(prediction[2], result[2]))

    def test_prefix_budget_matches_predictions_and_parameter_gradients(self):
        inputs = sample()
        for task in ("POI", "TUL", "TP"):
            model = paper_model(task)
            budgeted = deepcopy(model)
            budgeted.prefix_budget = 2
            kwargs = {"mode": "train", "return_tensor": True} if task == "TP" else {
                "mode": "train", "return_logits": True,
            }
            lengths = []
            hook = budgeted.temporal_encoder.register_forward_pre_hook(
                lambda layer, args: lengths.append(len(args[0].data)))
            expected = model(inputs, **kwargs)
            actual = budgeted(inputs, **kwargs)
            hook.remove()
            # Each target prefix is indivisible, including one longer than two.
            self.assertEqual(lengths, [2, 3] if task == "TUL" else [2, 2, 3])
            torch.testing.assert_close(actual[0], expected[0])
            torch.testing.assert_close(actual[1], expected[1])
            actual[0].backward()
            expected[0].backward()
            for a, b in zip(model.parameters(), budgeted.parameters()):
                torch.testing.assert_close(a.grad, b.grad)

    def test_checkpoint_reuses_recurrent_dropout_and_saves_less_storage(self):
        x = torch.randn(3, 35, 12, requires_grad=True)
        layout = TargetLayout([28, 35, 14], [6, 7, 5], x)
        model = torch.nn.GRU(12, 16, num_layers=2, batch_first=True, bidirectional=True, dropout=.2)
        groups = list(layout.groups(100))
        self.assertGreater(len(groups), 1)

        def run(checkpointed):
            storage = {}

            def save(tensor):
                data = tensor.untyped_storage()
                storage[data.data_ptr()] = data.nbytes()
                return tensor

            with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
                if checkpointed:
                    out = layout.encode_bounded(x, model, groups)
                else:
                    out = torch.cat([layout.encode(model, layout._pack_prefixes(
                        x, layout.rows[group], layout.prefixes[group])) for group in groups])
            gradients = torch.autograd.grad(out.sum(), [x, *model.parameters()])
            return out, gradients, sum(storage.values())

        rng = torch.get_rng_state()
        expected = run(False)
        torch.set_rng_state(rng)
        actual = run(True)
        torch.testing.assert_close(actual[:2], expected[:2])
        self.assertLess(actual[2], expected[2])

    def test_prefix_budget_preserves_pretraining_negatives_and_queue(self):
        inputs = sample()
        model = paper_model("TP")
        other = deepcopy(model)
        other.prefix_budget = 1
        queue = torch.zeros(2, 4, model.hidden_size)
        rng = torch.get_rng_state()
        expected = model(inputs, mode="pretrain", queue=queue.clone())
        torch.set_rng_state(rng)
        actual = other(inputs, mode="pretrain", queue=queue.clone())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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
