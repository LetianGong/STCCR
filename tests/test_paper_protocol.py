"""Protocol, model-selection and aggregation invariants for the publication run."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks import paper, spatial_validation
from paper_protocol import normalize_history
import training


class PaperProtocolTests(unittest.TestCase):
    def test_archive_names_and_shared_hyperparameters(self):
        for dataset, (name, _, _, _) in paper.ARCHIVES.items():
            for task in paper.TARGETS[dataset]:
                with self.subTest(dataset=dataset, task=task), redirect_stdout(StringIO()):
                    args, cfg, actual, _, nni = training.read_options(
                        f"STCCR_{dataset}_{task}.conf", ["--paper", "--device", "cpu"],
                        time_prediction=task == "TP")
                    self.assertIsNone(nni)
                    self.assertFalse(args.calibrate)
                    self.assertEqual(actual, name)
                    self.assertEqual(cfg["Training"].getint("pretrain_epochs"), 100)
                    section = cfg["Training" if task == "TP" else "Model"]
                    for key, value in (("theta", .09), ("momentum", .95), ("queue_length", 2048),
                                       ("k", 512), ("temperature", .1)):
                        self.assertEqual(section.getfloat(key), value)
                    if task == "TP":
                        self.assertEqual(cfg["DecoderT"]["decoder_name"], "LogNormMix")
                    else:
                        self.assertEqual(cfg["Model"]["downstream"], task)

    def test_reject_calibration_and_incompatible_options(self):
        for flag in (["--calibrate"], ["--decoder", "MAE"], ["--batch-size", "1"],
                     ["--smoke", "--epochs", "2"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                training.read_options("STCCR_wee_TP.conf", ["--paper", *flag], time_prediction=True)

    def test_extensions_require_explicit_publication_profile(self):
        for cli in (["--bit-geohash"], ["--prefix-budget", "3"],
                    ["--paper", "--prefix-budget", "-1"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                training.read_options("STCCR_wee_POI.conf", cli)
        with redirect_stdout(StringIO()):
            args, *_ = training.read_options(
                "STCCR_wee_POI.conf", ["--paper", "--bit-geohash", "--prefix-budget", "8"])
        self.assertTrue(args.bit_geohash)
        self.assertEqual(args.prefix_budget, 8)

    def test_tul_pool_cannot_change_another_task_or_enable_calibration(self):
        for task, flags in (("POI", ["--paper"]), ("TP", ["--paper"]),
                            ("TUL", []), ("TUL", ["--paper", "--calibrate"])):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                training.read_options(f"STCCR_wee_{task}.conf", [*flags, "--tul-pool"],
                                      time_prediction=task == "TP")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            paper.main(["--smoke", "--tul-pool", "--tasks", "TUL", "POI"])
        with redirect_stdout(StringIO()):
            args, *_ = training.read_options(
                "STCCR_wee_TUL.conf", ["--paper", "--tul-pool", "--bit-geohash"])
        self.assertTrue(args.bit_geohash and args.tul_pool)
        self.assertFalse(args.calibrate)

    def test_pool_comparison_holds_inputs_fixed_across_pairs(self):
        data = SimpleNamespace(user_cnt=100, X_users=np.arange(100))
        args = ["--dataset", "wee", "--compare-pool", "--all-users", "--tul-session-only"]
        output = StringIO()
        with patch.object(spatial_validation, "datasets", return_value=([data, data], [])) as loader, \
                patch.object(spatial_validation, "trial", return_value={"mrr": .5}) as run, \
                redirect_stdout(output):
            spatial_validation.main(args)
        loader.assert_called_once_with(Path("STCCR_data"), "wee", True)
        expected = [(s, True, p) for s in (11, 23, 47) for p in (False, True)]
        self.assertEqual([c.args[-3:] for c in run.call_args_list], expected)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        for row, (seed, bits, pool) in zip(rows, expected):
            self.assertEqual((row["seed"], row["bit_geohash"], row["tul_pool"]), (seed, bits, pool))
            self.assertEqual((row["train"], row["validation"]), (100, 100))
            self.assertTrue(row["session_only"] and row["all_users"])
        with patch.object(spatial_validation, "datasets", return_value=([data, data], [])), \
                patch.object(spatial_validation, "trial", return_value={}) as run, \
                redirect_stdout(StringIO()):
            spatial_validation.main(["--dataset", "wee"])
        self.assertEqual([c.args[-2:] for c in run.call_args_list], [(False, False), (True, False)] * 3)
        self.assertEqual(len(run.call_args_list[0].args[0]), spatial_validation.COHORTS["wee"])

    def test_statistics_use_history_only(self):
        def dataset(values):
            return SimpleNamespace(X_taus=[np.array(values, dtype=np.float32)],
                                   Y_taus=[np.array([1e6])])
        train, val, test = dataset([0, 1, 4]), dataset([0, 2]), dataset([0, 64])
        mean, std = normalize_history([train, val, test])
        self.assertAlmostEqual(mean, np.log(2))
        self.assertAlmostEqual(std, np.std([0, np.log(4)], ddof=1))
        np.testing.assert_allclose(val.X_taus[0], [0, 0], atol=1e-6)
        self.assertAlmostEqual(test.X_taus[0][1], (np.log(64) - mean) / std, places=5)
        self.assertEqual(train.Y_taus[0][0], 1e6)

    def test_subminute_mape(self):
        class Model(torch.nn.Module):
            paper_mode = True

            def forward(self, batch, **kwargs):
                return (torch.tensor(.25), torch.tensor([.5]), None,
                        torch.tensor([.25]), torch.tensor([2.]))

        scores = training._evaluate(Model(), [None], "TP")
        self.assertEqual(scores["mape"], 1.)
        self.assertEqual(scores["nll_nats"], 2.)

    def test_restore_best_pretrain_before_supervised_epoch(self):
        with redirect_stdout(StringIO()), TemporaryDirectory() as root:
            _, cfg, _, _, _ = training.read_options("STCCR_wee_TUL.conf",
                                                    ["--paper", "--epochs", "1", "--device", "cpu"])
            cfg["Training"]["patience"] = "1"
            model = torch.nn.Linear(1, 1)
            model.paper_mode = True
            model.hidden_size = 1
            steps = []

            def epoch(model, loader, task, optimizer, weights, queue, pretrain):
                if pretrain:
                    self.assertEqual(weights, [1.] * 3)
                    with torch.no_grad():
                        model.weight.fill_(len(steps) + 1)
                else:
                    self.assertEqual(weights, [0.] * 3)
                    self.assertIsNone(queue)
                    self.assertEqual(model.weight.item(), 1.)
                steps.append(pretrain)
                return 1., queue

            with patch.object(training, "_train_epoch", side_effect=epoch), \
                    patch("model.pretraining.validation_contrast", side_effect=[1., 2.]), \
                    patch.object(training, "_evaluate", return_value={"hit_20": .5, "mrr": .1}):
                training._train(model, [], [], "TUL", cfg["Training"], cfg["Model"],
                                Path(root) / "best.params", None)
            self.assertEqual(steps, [True, True, False])

    def test_replay_rejects_replaced_weights_and_different_protocol(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "best.params"
            path.write_bytes(b"weights")
            protocol = {"smoke": True}
            path.with_suffix(".json").write_text(
                json.dumps(dict(protocol=protocol, sha256=paper.file_digest(path))))
            paper.check_run(path, protocol)
            with self.assertRaises(ValueError):
                paper.check_run(path, {"smoke": False})
            path.write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                paper.check_run(path, protocol)

    def test_comparisons_require_five_distinct_finite_runs(self):
        trials = [dict(seed=i, hit_5=i / 10, hit_20=.56, mrr=.29, mae=21, rmse=40,
                       mape=.6, nll_nats=5) for i in range(5)]
        ranks = paper.compare("gow_nyc", "POI", trials)
        self.assertEqual(ranks["hit_5"]["mean"], 20.)
        self.assertFalse(ranks["hit_5"]["meets"])
        self.assertTrue(ranks["hit_20"]["meets"])
        time = paper.compare("gow_nyc", "TP", trials)
        self.assertTrue(time["mae"]["meets"])
        self.assertFalse(time["rmse"]["meets"])
        self.assertIsNone(time["nll_nats"]["meets"])
        self.assertNotIn("meets", time["mape"])
        with self.assertRaises(ValueError):
            paper.compare("gow_nyc", "POI", trials[:4] + trials[:1])
        trials[0]["mrr"] = float("nan")
        with self.assertRaises(ValueError):
            paper.compare("gow_nyc", "POI", trials)

    def test_resume_replays_completed_trials_and_fits_missing_ones(self):
        def simulate(cli):
            path = Path(cli[cli.index("--checkpoint") + 1])
            if "--mode" not in cli:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test checkpoint")
            return {"test": dict(hit_5=.4, hit_20=.55, mrr=.32)}

        with TemporaryDirectory() as root, redirect_stdout(StringIO()), \
                patch.object(paper, "preflight", return_value={}), \
                patch.object(paper.train_STCCR, "main", side_effect=simulate) as model:
            cli = ["--run", "--resume", "--tasks", "POI", "--datasets", "gow_nyc",
                   "--output-dir", root, "--device", "cpu"]
            paper.main(cli)
            self.assertEqual(model.call_count, 5)
            self.assertTrue(all("--mode" not in c.args[0] for c in model.call_args_list))
            model.reset_mock()
            paper.main(cli)
            self.assertEqual(model.call_count, 5)
            self.assertTrue(all("eval" in c.args[0] for c in model.call_args_list))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                paper.main([*cli, "--batch-size", "8"])
            model.reset_mock()
            variant = [*cli, "--bit-geohash", "--prefix-budget", "20"]
            paper.main(variant)
            self.assertEqual(model.call_count, 5)
            for call in model.call_args_list:
                flags = call.args[0]
                self.assertIn("--bit-geohash", flags)
                self.assertEqual(flags[flags.index("--prefix-budget") + 1], "20")
                self.assertNotIn("--mode", flags)
            model.reset_mock()
            paper.main(variant)
            self.assertTrue(all("eval" in c.args[0] for c in model.call_args_list))
            model.reset_mock()
            pooled = [*variant, "--tul-pool"]
            pooled[pooled.index("POI")] = "TUL"
            paper.main(pooled)
            for call in model.call_args_list:
                flags = call.args[0]
                self.assertIn("--tul-pool", flags)
                self.assertIn("tul_pool", Path(flags[flags.index("--checkpoint") + 1]).parts)
                self.assertNotIn("--mode", flags)
            model.reset_mock()
            paper.main(pooled)
            self.assertTrue(all("eval" in c.args[0] for c in model.call_args_list))


if __name__ == "__main__":
    unittest.main()
