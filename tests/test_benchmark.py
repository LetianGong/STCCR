"""Small CPU checks for the TSMC2014 protocol, independent of external checkouts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from benchmarks import compare_stccr as bench


def observations():
    return (
        torch.tensor([0, 1, 0]),
        torch.tensor([[0, 2, 3], [3, 2, 1], [1, 2, 1]]),
        torch.tensor([[0, 8, 9], [45, 46, 47], [6, 8, 10]]),
        torch.tensor([[0., 10., 20.], [0., 7., 0.], [0., 1., 5.]]).log1p(),
        torch.tensor([1, 3, 2]),
        torch.tensor([200., 300., 500.]),
    )


class BenchmarkTests(unittest.TestCase):
    def test_utc_split_keeps_ties_and_excludes_held_out_metadata(self):
        # 40 unsorted visits, with tied timestamps at both split boundaries.
        records = []
        for i in range(40):
            minute = i - int(i in (28, 34))
            venue = "train" if i < 28 else "tied" if i == 28 else "heldout"
            records.append(f"u\t{venue}\t{venue}\tcategory\t40\t-73\t0\t"
                           f"Tue Jan 01 08:{minute:02d}:00 +0000 2013\n")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "city.txt"
            path.write_text("".join(reversed(records)))
            (train, val, test), features, geo = bench.read_city(path, length=2)
        self.assertEqual(len(features), 3)  # unknown, train and tied
        self.assertEqual(len(geo), 3)
        self.assertEqual(train[0].numel(), 14)
        for split in (val, test):
            self.assertEqual(split[0].numel(), 2)
            self.assertFalse(split[1].any())  # all held-out venues are unknown
            self.assertFalse(split[4].any())
            self.assertEqual(split[3][0].tolist(), [0., 1.])

    def test_batch_features_exclude_the_next_visit(self):
        data = observations()
        idx = torch.arange(3)
        geo = torch.randn(4, 12)
        for legacy in (False, True):
            for task in ("POI", "TUL"):
                batch = bench.make_batch(data, idx, task, legacy, geo)
                torch.testing.assert_close(batch.Y_tau, data[3][:, -1:])
            batch = bench.make_batch(data, idx, "TP", legacy, geo)
            torch.testing.assert_close(batch.X_all_tim, data[2])
            torch.testing.assert_close(batch.X_tau, data[3][:, int(legacy):])
            torch.testing.assert_close(batch.Y_location, torch.ones(3, 1, dtype=torch.long))

    def test_mape_uses_one_minute_floor_and_one_prediction_per_event(self):
        class Fixed(torch.nn.Module):
            def forward(self, batch, **kwargs):
                return None, torch.tensor([2., 1., 3.])

        data = (*observations()[:-1], torch.tensor([0., 0.5, 2.]))
        for legacy in (False, True):
            result = bench.evaluate(Fixed(), data, "TP", legacy, None)
            self.assertAlmostEqual(result["mae"], 3.5 / 3)
            self.assertAlmostEqual(result["mape"], (2 + 0.5 + 0.5) / 3)

    def test_v2_updates_new_weights_without_calibration(self):
        train = observations()
        geo = torch.randn(4, 12)
        for task in ("POI", "TUL", "TP"):
            with self.subTest(task=task), patch.object(bench, "calibrate") as calibrate:
                torch.manual_seed(11)
                args = dict(loc_emb_size=8, hidden_size=32, tim_emb_size=4,
                            uid_size=2, user_emb_size=8, rnn_type="GRU")
                if task == "TP":
                    model = bench.STCCR_TP.STCCR_TP(bench.STCCR_TP.STCCR_TP_ModelConfig(
                        **args, loc_num=4, history_log1p=True))
                    weight = model.rhythm.output.weight
                else:
                    model = bench.STCCR.STCCR(bench.STCCR.STCCR_ModelConfig(
                        **args, loc_size=4, geohash_size=4, category_size=4,
                        category_vector=torch.randn(4, 8), downstream=task))
                    weight = model.retrieval.venue
                # Adam weight decay alone cannot update an all-zero tensor.
                self.assertFalse(weight.any())
                run_args = (model, task, "v2", [train] * 3, geo, 1, 11)
                with self.assertRaisesRegex(ValueError, "v1"):
                    bench.run(*run_args, calibrated=True)
                bench.run(*run_args)
                calibrate.assert_not_called()
                self.assertTrue(weight.any())


if __name__ == "__main__":
    unittest.main()
