"""CPU regression tests using tiny archives in the original STCCR layout."""

import configparser
from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import training
import train_STCCR
import train_STCCR_TP
from preprocess import load_data_for_STCCR as poi
from preprocess import load_data_for_STCCR_TP as tp
from utils import evaluate_location, get_s_baselines_total_loss_s_for_STCCR_DOWN, get_t_for_STCCR_TP_adv


CONFIG = Path(__file__).resolve().parents[1] / "config"
NAME = "www_WEE_30H3600M1440d120s10P10U"


def fixtures(root, split=True):
    def rows(*items):
        return np.asarray(items, dtype=object)

    meta = dict(venue_cnt=4, user_cnt=3, feature_category=[0, 0, 1, 1])
    vectors = np.arange(16, dtype=np.float32).reshape(2, 1, 8) / 16
    for key in ("train", "val", "test"):
        fields = dict(
            X_locations=rows([0, 2], [1, 2, 0], [3]),
            X_delta_times=rows([5], [0, 7, 10], [0]),
            X_local_weekdays=rows([1, 1], [6, 6, 6], [4]),
            X_local_hours=rows([3, 5], [1, 2, 3], [10]),
            X_geohash=rows(np.ones((2, 12)), np.ones((3, 12)), np.ones((1, 12))),
            X_users=[2, 1, 0],
            X_lengths=[3, 4, 2],  # CACSR-style counts include the held-out event
            X_target_lengths=[1, 2, 1],
            Y_locations=rows([1], [0, 1], [0]),
            Y_delta_times=rows([15], [10, 25], [10]),
        )
        members = {key + k: v for k, v in fields.items()}
        if split:
            if key == "test":
                members.update(meta)
            np.savez(root / f"{key}_{NAME}.npz", **members)
        else:
            meta.update(members)
    if split:
        np.savez(root / f"category_{NAME}.npz", categories=vectors)
    else:
        np.savez(root / f"{NAME}.npz", categories=vectors, **meta)


class TrainingTests(unittest.TestCase):
    def test_rank_metrics(self):
        hits, mrr = evaluate_location([1, 1, 5], [[1, 2], [3, 1], [0, 1]], K=3)
        np.testing.assert_allclose(hits, [1 / 3, 2 / 3, 2 / 3])
        self.assertAlmostEqual(mrr, 0.5)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            evaluate_location([], np.empty((0, 2)))

    def test_long_batches_and_event_weighted_loss(self):
        class Model(torch.nn.Module):
            def forward(self, batch, **kwargs):
                assert not self.training and not torch.is_grad_enabled()
                return torch.tensor(batch.loss), torch.tensor(batch.pred), None

        loader = [
            SimpleNamespace(
                X_all_loc=torch.ones(1, 700),
                Y_location=torch.tensor([1, 0]),
                loss=1.0,
                pred=[[1, 0], [0, 1]],
            ),
            SimpleNamespace(
                X_all_loc=torch.ones(1, 3), Y_location=torch.tensor([1]), loss=4.0, pred=[[0, 1]]
            ),
        ]
        loss, hits, mrr = get_s_baselines_total_loss_s_for_STCCR_DOWN(loader, Model())
        self.assertAlmostEqual(loss, 2.0)
        self.assertAlmostEqual(hits[0], 2 / 3)
        self.assertAlmostEqual(mrr, 5 / 6)

    def test_time_metrics(self):
        class Model(torch.nn.Module):
            def forward(self, batch, mode, cont_conf, **kwargs):
                assert not self.training and not torch.is_grad_enabled()
                assert mode == "test" and not any(cont_conf)
                return torch.tensor(batch[0]), torch.tensor(batch[1]), None, np.asarray(batch[2])

        loader = [(1.0, [4.0, 11.0], [2.0, 10.0]), (4.0, [2.0], [0.0])]
        mae, mape, rmse, loss = get_t_for_STCCR_TP_adv(loader, Model())
        self.assertAlmostEqual(mae, 5 / 3)
        self.assertAlmostEqual(mape, (1.0 + 0.1 + 2.0) / 3)
        self.assertAlmostEqual(rmse, math.sqrt(3))
        self.assertAlmostEqual(loss, 2.0)

    def test_both_archive_layouts(self):
        for split in (True, False):
            with self.subTest(split=split), TemporaryDirectory() as directory:
                fixtures(Path(directory), split)
                data = poi.load_dataset_for_STCCR(NAME, directory, split)
                self.assertEqual(data[-1].shape, (4, 1, 8))
                train = data[0]
                batch = poi.collate_session_based([train[0], train[1]])
                self.assertEqual(batch.X_all_tim.tolist()[0], [25, 26, 27])
                self.assertEqual(batch.Y_location.tolist(), [0, 1, 1])
                self.assertEqual(batch.X_tau.tolist()[1], [0.0, 5.0, 0.0])
                self.assertEqual(batch.target_lengths, [2, 1])
                train.restrict_to_current_session()
                current = poi.collate_session_based([train[0], train[1]])
                self.assertEqual(current.X_lengths, [2, 1])
                self.assertEqual(current.X_all_loc.tolist(), [[2, 0], [2, 0]])
                self.assertEqual(current.X_tau.tolist(), [[0., 10.], [0., 0.]])
                train = tp.load_data_for_STCCR_TP(NAME, directory, split, 10)[0]
                batch = tp.collate_session_based([train[2]])
                self.assertEqual(batch.X_tau.shape, (1, 1))
                self.assertEqual(batch.target_lengths.tolist(), [1])
                self.assertEqual(batch.X_location.device.type, "cpu")

    def test_early_stopping_keeps_the_best_epoch(self):
        model = torch.nn.Linear(1, 1)
        config = configparser.ConfigParser()
        config.read(CONFIG / "STCCR_wee_TP.conf")
        train = config["Training"]
        train["patience"] = "1"
        train["adv"] = "0"
        with TemporaryDirectory() as root:
            path = Path(root) / "best.params"
            scores = [{"mae": 3.0}, {"mae": 1.0}, {"mae": 2.0}]

            def fake_epoch(*args):
                with torch.no_grad():
                    model.weight.fill_(fake_epoch.calls)
                    fake_epoch.calls += 1
                return 1.0, None

            fake_epoch.calls = 0
            with patch.object(training, "_train_epoch", side_effect=fake_epoch), patch.object(
                training, "_evaluate", side_effect=scores
            ), redirect_stdout(StringIO()):
                training._train(model, [], [], "TP", train, train, path, None)
            self.assertEqual(fake_epoch.calls, 3)
            self.assertEqual(model.weight.item(), 2.0)
            self.assertEqual(torch.load(path, weights_only=True)["weight"].item(), 1.0)

    def test_training_and_checkpoint_roundtrip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures(root)
            for task in ("POI", "TUL", "TP"):
                with self.subTest(task=task):
                    entry = train_STCCR_TP.main if task == "TP" else train_STCCR.main
                    config = configparser.ConfigParser()
                    config.read(CONFIG / f"STCCR_wee_{task}.conf")
                    config["Training"]["save_results"] = "1"
                    settings = config["Encoder" if task == "TP" else "Model"]
                    for key in (
                        "hidden_size",
                        "loc_emb_size",
                        "tim_emb_size",
                        "user_emb_size",
                        "uid_emb_size",
                        "category_size",
                        "geohash_size",
                    ):
                        if key in settings:
                            settings[key] = "8"
                    options = config["Training"] if task == "TP" else settings
                    options["queue_length"] = "1"
                    path = root / f"{task}.conf"
                    with path.open("w") as stream:
                        config.write(stream)

                    output = root / NAME / f"STCCR_{task}"
                    output.mkdir(parents=True)
                    (output / "keep").touch()
                    args = [
                        "--config",
                        str(path),
                        "--dataroot",
                        directory,
                        "--output-dir",
                        directory,
                        "--device",
                        "cpu",
                        "--batch-size",
                        "2",
                        "--epochs",
                        "2",
                    ]
                    with redirect_stdout(StringIO()):
                        results = entry(args)
                        repeat = entry(args + ["--mode", "eval"])
                        calibrated = entry(args + ["--mode", "eval", "--calibrate"])
                    self.assertTrue(all(map(math.isfinite, calibrated["test"].values())))
                    self.assertEqual(results, repeat)
                    if task != "TUL":
                        edges = root / "edges.npy"
                        np.save(edges, np.array([[0, 1], [1, 2]]))
                        args += ["--social-edges", str(edges)]
                    with redirect_stdout(StringIO()) as output_log:
                        two_stage = entry(args + ["--pretrain-epochs", "1", "--epochs", "1"])
                    self.assertIn("Pretrain epoch 0", output_log.getvalue())
                    self.assertTrue(all(map(math.isfinite, two_stage["test"].values())))
                    self.assertTrue((output / "keep").exists())
                    self.assertTrue((output / "best.params").is_file())
                    self.assertTrue(all(map(math.isfinite, results["test"].values())))
                    with np.load(output / "test_results.npz") as saved:
                        field = "ground_truth_Y_tau" if task == "TP" else "all_ground_truth_users"
                        self.assertEqual(len(saved[field]), 3 if task == "TUL" else 4)


if __name__ == "__main__":
    unittest.main()
