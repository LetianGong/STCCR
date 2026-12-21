"""Regression checks for the learned time residual and legacy TP inputs."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from model.contrastive import TargetLayout
from model.STCCR_TP import STCCR_TP, STCCR_TP_ModelConfig
from model.time_context import fit_mixture_residual
from preprocess.load_data_for_STCCR_TP import SessionBasedSequenceDataset, collate_session_based


def model_for(**options):
    return STCCR_TP(STCCR_TP_ModelConfig(
        loc_num=7, loc_emb_size=4, uid_size=3, user_emb_size=4, hidden_size=8,
        shift_init=1.0, scale_init=2.0, **options,
    ))


def batch():
    return SimpleNamespace(
        X_location=torch.tensor([[0, 0, 0], [1, 2, 3]]),
        X_tau=torch.tensor([[0., 0., 0.], [0., 3., 4.]]),
        X_all_tim=torch.tensor([[21, 0, 0], [22, 23, 24]]),
        X_user=torch.tensor([2, 0]), X_length=torch.tensor([1, 3]),
        target_lengths=torch.tensor([1, 2]), Y_tau=torch.tensor([[0., 0.], [4., 8.]]),
    )


class TimeContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)

    def test_learned_residual_uses_only_observed_prefix(self):
        for kind in ("GRU", "BiLSTM"):
            model = model_for(rnn_type=kind).eval()
            # Exercise the learned path, including late timestamps, rather
            # than relying on the initial zero output to pass a leakage test.
            with torch.no_grad():
                model.rhythm.output.weight.fill_(0.1)
            original = batch()
            changed = deepcopy(original)
            changed.Y_tau.add_(100)
            changed.X_location[:, 2] = 6
            changed.X_tau[:, 2] = 500
            changed.X_all_tim[:, 2] = 12
            before = model(original)[1]
            after = model(changed)[1]
            torch.testing.assert_close(before[:2], after[:2])
            self.assertFalse(torch.allclose(before[2], after[2]))
            changed = deepcopy(original)
            changed.X_all_tim[1, 1] = 8
            self.assertFalse(torch.allclose(before[1], model(changed)[1][1]))

    def test_minutes_and_log1p_have_identical_rhythm_features(self):
        sample = batch()
        layout = TargetLayout(sample.X_length, sample.target_lengths, sample.X_location)
        model = model_for()
        with torch.no_grad():
            model.rhythm.output.weight.fill_(0.1)
        logged = model_for(history_log1p=True)
        logged.load_state_dict(model.state_dict())
        context = torch.randn(3, 12)
        places = model.emb_loc(sample.X_location)
        args = (None, layout, model.shift_init, model.scale_init)
        raw_output = model.rhythm(context, places, sample.X_tau, *args)
        log_output = logged.rhythm(context, places, sample.X_tau.log1p(), *args)
        torch.testing.assert_close(raw_output, log_output)
        self.assertTrue((raw_output.abs() <= 2).all())

    def test_old_checkpoint_restores_exact_predictions_and_remains_trainable(self):
        for decoder in ("MAE", "LogNormMix"):
            model = model_for(decoder_name=decoder).eval()
            state = {k: v for k, v in model.state_dict().items() if not k.startswith("rhythm.")}
            before = model(batch())[1].detach()
            with torch.no_grad():
                model.rhythm.output.weight.fill_(0.2)
                model.rhythm.output.bias.fill_(0.5)
            model.load_state_dict(state, strict=True)
            torch.testing.assert_close(model(batch())[1], before, rtol=0, atol=0)
            model.train()(batch())[0].backward()
            self.assertGreater(model.rhythm.output.weight.grad.abs().sum().item(), 0)
            partial = model.state_dict()
            del partial["rhythm.output.bias"]
            with self.assertRaisesRegex(RuntimeError, "rhythm.output.bias"):
                model.load_state_dict(partial, strict=True)

    def test_overprediction_penalty_is_training_only(self):
        model = model_for(overprediction_weight=0.1)
        sample = batch()
        loss, pred, _, truth = model(sample, return_tensor=True)
        error = pred.flatten().log() - truth.clamp_min(0.01).log()
        base = error.abs().mean() / model.scale_init
        torch.testing.assert_close(loss, base + 0.1 * error.relu().square().mean() / model.scale_init)
        torch.testing.assert_close(model.eval()(sample)[0], base)

    def test_mixture_stage_keeps_a_perfect_validation_checkpoint(self):
        model = model_for(decoder_name="LogNormMix").eval()
        train, val = batch(), batch()
        prediction = model(val)[1].detach().flatten()
        val.Y_tau[0, 0], val.Y_tau[1] = prediction[0], prediction[1:]
        state = deepcopy(model.state_dict())
        self.assertFalse(fit_mixture_residual(model, [train], [val], steps=3))
        for k, value in model.state_dict().items():
            torch.testing.assert_close(value, state[k], rtol=0, atol=0)
        self.assertFalse(fit_mixture_residual(model, [], [], steps=0))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            fit_mixture_residual(model, [], [], steps=-1)

    def test_mixture_stage_trains_only_the_head_and_survives_reload(self):
        model = model_for(decoder_name="LogNormMix").eval()
        sample = batch()
        sample.Y_tau.fill_(0.5)
        old = deepcopy(model.state_dict())
        self.assertTrue(fit_mixture_residual(model, [sample], [deepcopy(sample)], steps=4))
        self.assertTrue(model.rhythm.output.weight.any())
        for k, value in model.state_dict().items():
            if not k.startswith("rhythm."):
                torch.testing.assert_close(value, old[k], rtol=0, atol=0)
        restored = model_for(decoder_name="LogNormMix").eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(sample)[1], model(sample)[1], rtol=0, atol=0)

    def test_loader_handles_optional_observed_clock(self):
        data = dict(trainX_users=[0], trainX_locations=[[1, 0]], trainX_delta_times=[[5]],
                    trainY_locations=[[1]], trainY_delta_times=[[3]])

        def load():
            dataset = SessionBasedSequenceDataset("train", data, "cpu", 1, 2)
            return collate_session_based([dataset[0]])

        self.assertIsNone(load().X_all_tim)
        self.assertTrue(torch.isfinite(model_for()(load())[1]).all())
        data.update(trainX_local_hours=[[23, 0, 1]], trainX_local_weekdays=[[4, 5, 5]])
        self.assertEqual(load().X_all_tim.tolist(), [[23, 24]])
        data["trainX_local_hours"] = [[23]]
        with self.assertRaisesRegex(ValueError, "Missing observed time"):
            load()


if __name__ == "__main__":
    unittest.main()
