"""Small fixtures shaped like the official Gowalla and WeePlace splits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from preprocess import load_data_for_STCCR as classification
from preprocess import load_data_for_STCCR_TP as time


def columns():
    # A previous session, then a new session with two prediction targets.
    # The lengths in the original archives count the held-out final visit.
    return dict(
        X_users=[1, 0], X_lengths=[2, 5], X_target_lengths=[1, 2],
        X_locations=[[2], [1, 0, 3, 0]], Y_locations=[[0], [0, 2]],
        X_delta_times=[[0], [0, 90, 0, 10]], Y_delta_times=[[3], [10, 20]],
        X_local_weekdays=[[6], [4, 4, 5, 5]], X_local_hours=[[23], [2, 3, 0, 0]],
        X_geohash=[[[35] * 12], [[12] * 12] * 4],
    )


class ReleaseLoaderTests(unittest.TestCase):
    def test_release_shapes_and_all_three_task_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                values = {}
                for key, rows in columns().items():
                    numeric = key in ("X_users", "X_lengths", "X_target_lengths")
                    values[split + key] = np.asarray(rows, dtype=np.int64 if numeric else object)
                if split == "test":
                    values.update(venue_cnt=4, user_cnt=2, feature_category=[0, 0, 1, 1])
                np.savez(root / f"{split}_data.npz", **values)
            tp = time.load_data_for_STCCR_TP("data", root, True, 10, load_distances=False)
            for shape in ((4, 1, 768), (4, 768)):
                vectors = np.arange(4 * 768, dtype=np.float32).reshape(shape)
                np.savez(root / "category_data.npz", categories=vectors)
                loaded = classification.load_dataset_for_STCCR("data", root, True, "cpu")
                np.testing.assert_array_equal(loaded[-1], vectors)
                for ds, td in zip(loaded[:3], tp[:3]):
                    self.assertEqual(ds.X_lengths, [1, 4])
                    self.assertEqual(ds.real_length(), 3)
                    a = classification.collate_session_based([ds[0], ds[1]])
                    b = time.collate_session_based([td[0], td[1]])
                    self.assertEqual(a.Y_location.tolist(), [0, 2, 0])
                    self.assertEqual(a.X_all_tim[0].tolist(), [2, 3, 24, 24])
                    self.assertEqual(a.X_all_tim[1, 0], 47)
                    self.assertEqual(a.X_all_geohash[1, 0, 0], 35)
                    torch.testing.assert_close(a.X_all_loc, b.X_location)
                    torch.testing.assert_close(a.X_all_tim, b.X_all_tim)
                    torch.testing.assert_close(a.X_tau, b.X_tau)
                    torch.testing.assert_close(a.Y_tau, b.Y_tau)
                    ds.restrict_to_current_session()
                    self.assertEqual(ds.X_lengths, [1, 2])
                    self.assertEqual(ds.X_taus[1].tolist(), [0, 10])
                    self.assertEqual(ds.X_locations[1].tolist(), [3, 0])

    def test_clock_arrays_truncate_before_combining_and_validate_observations(self):
        values = {"train" + k: v for k, v in columns().items()}
        values["trainX_local_hours"][1].append(99)
        for loader in (classification, time):
            dataset = loader.SessionBasedSequenceDataset("train", values, "cpu", 2, 4)
            self.assertEqual(dataset.X_all_tim[1].tolist(), [2, 3, 24, 24])
        values["trainX_local_hours"][1][2] = 24
        for loader in (classification, time):
            with self.assertRaisesRegex(ValueError, "Invalid local hour"):
                loader.SessionBasedSequenceDataset("train", values, "cpu", 2, 4)

    def test_malformed_geohash_is_detected_before_projection(self):
        values = {"train" + k: v for k, v in columns().items()}
        values["trainX_geohash"][0][0][0] = float("nan")
        dataset = classification.SessionBasedSequenceDataset("train", values, "cpu", 2, 4)
        with self.assertRaisesRegex(ValueError, "geohash"):
            classification.collate_session_based([dataset[0]])
