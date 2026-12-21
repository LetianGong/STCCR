"""Synthetic raw-file regressions. No external downloads required."""

import configparser
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gzip
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from prepare_data.prepare_data import Event, _friendship_edges, geohash, main
from prepare_data.sample_v3 import samples, sessions_for_user, split_sessions
from preprocess.load_data_for_STCCR import load_dataset_for_STCCR
from preprocess.load_data_for_STCCR_TP import load_data_for_STCCR_TP


ROOT = Path(__file__).resolve().parents[1]


class PreparationTests(unittest.TestCase):
    def test_training_config_alignment(self):
        for city, short in (("gow_nyc", "gow_nyc"), ("gow_tky", "gow_tky"), ("weeplaces", "wee")):
            prep = configparser.ConfigParser()
            prep.read(ROOT / "prepare_data" / "prepare_config" / f"prepare_{city}.conf")
            for task in ("POI", "TP", "TUL"):
                training = configparser.ConfigParser()
                training.read(ROOT / "config" / f"STCCR_{short}_{task}.conf")
                for key, val in training["Data"].items():
                    if key in ("localgpu", "country_name"):
                        continue
                    prefix = "www_" if key == "dataset_name" else ""
                    self.assertEqual(prefix + prep["Data"][key], val)

    def test_history_window_and_chronological_split(self):
        events = []
        for day in (0, 1, 2, 3, 60):
            for minute, venue in ((0, "a"), (1, "a"), (10, "b"), (20, "c")):
                ts = day * 86400 + minute * 60
                events.append(Event(ts, venue, datetime.fromtimestamp(ts, timezone.utc)))
        sessions = sessions_for_user(events[::-1], 120, 120, 1440)
        self.assertEqual([len(x) for x in sessions], [3] * 5)
        self.assertEqual(split_sessions(sessions), ["train"] * 3 + ["val", "test"])
        rows = list(samples(sessions, 0, {"a": 0, "b": 1, "c": 2}, 5))
        self.assertEqual(rows[-2][1]["X_lengths"], 11)
        last = rows[-1][1]
        self.assertEqual(last["X_lengths"], 2)
        np.testing.assert_array_equal(last["X_locations"], [0, 1])
        np.testing.assert_array_equal(last["Y_locations"], [1, 2])
        np.testing.assert_array_equal(last["X_delta_times"], [0, 10])
        np.testing.assert_array_equal(last["Y_delta_times"], [10, 10])

    def test_geohash(self):
        self.assertEqual(geohash(42.6, -5.6)[:5], [int(c, 36) for c in "ezs42"])

    def test_local_bert_and_social_edge_export(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "local-bert"
            model_path.mkdir()
            source = root / "raw_gowalla"
            source.mkdir()
            labels = ["store", "park", "park", "", "cafe"]
            (source / "raw_POIs.txt").write_text(
                "".join(f"{i}\t40.7\t-74\t{label}\tUS\n" for i, label in enumerate(labels))
            )
            # Two eligible users in reverse order. The middle user is filtered.
            with (source / "raw_Checkins.txt").open("w") as checkins:
                for user in ("99", "17", "12"):
                    for day in range(1, 2 if user == "17" else 4):
                        for venue in range(5):
                            checkins.write(f"{user}\t{venue}\t2010-07-0{day}T20:0{venue}:00\t-240\n")
            friends = root / "friends.tsv.gz"
            with gzip.open(friends, "wt") as edges:
                edges.write("# src dst\n99\t12\n17\t12\n99\t12\n12\t12\n99\t555\n")
            cfg = configparser.ConfigParser()
            cfg.read(ROOT / "prepare_data" / "prepare_config" / "prepare_gow_nyc.conf")
            cfg["Data"]["least_disuser_count"] = "1"
            config = root / "data.conf"
            with config.open("w") as stream:
                cfg.write(stream)

            ids = {"cafe": 1, "park": 2, "store": 3}

            def tokenize(labels, **kwargs):
                self.assertEqual(kwargs["return_tensors"], "pt")
                self.assertTrue(kwargs["padding"] and kwargs["truncation"])
                return {"input_ids": torch.tensor([[101, ids[key]] for key in labels])}

            def encode(input_ids, return_dict):
                self.assertFalse(torch.is_grad_enabled())
                self.assertTrue(return_dict)
                # Distinguish [CLS] from the second token.
                hidden = torch.stack([input_ids, -input_ids], dim=1)
                return SimpleNamespace(last_hidden_state=hidden)

            tokenizer = Mock(cls_token_id=101, side_effect=tokenize)
            encoder = Mock(config=SimpleNamespace(max_position_embeddings=512), side_effect=encode)
            transformers = SimpleNamespace(AutoTokenizer=Mock(), AutoModel=Mock())
            transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
            transformers.AutoModel.from_pretrained.return_value = encoder
            args = [
                "--dataroot",
                directory,
                "--config",
                str(config),
                "--bert-model",
                str(model_path),
                "--bert-batch-size",
                "2",
                "--friendships",
                str(friends),
            ]
            with patch.dict("sys.modules", {"transformers": transformers}), redirect_stdout(
                StringIO()
            ) as log:
                output = main(args)
            transformers.AutoModel.from_pretrained.assert_called_once_with(
                str(model_path), trust_remote_code=False, use_safetensors=True
            )
            transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
                str(model_path), trust_remote_code=False
            )
            encoder.eval.assert_called_once_with()
            self.assertEqual(
                [call.args[0] for call in tokenizer.call_args_list], [["cafe", "park"], ["store"]]
            )
            loaded = load_dataset_for_STCCR(output.name, output.parent, True)
            self.assertEqual(loaded[0].user_cnt, 2)
            np.testing.assert_array_equal(loaded[-1], [[101, 3], [101, 2], [101, 2], [0, 0], [101, 1]])
            edge_path = output.parent / f"social_edges_{output.stem}.npy"
            self.assertIn(f"--social-edges {edge_path}", log.getvalue())
            edges = np.load(edge_path, allow_pickle=False)
            self.assertEqual(edges.dtype, np.int64)
            np.testing.assert_array_equal(edges, [[1], [0]])

    def test_empty_and_malformed_friendships(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edges.tsv"
            path.write_text("1\t3\n")
            self.assertEqual(_friendship_edges(path, {"1": 0}).shape, (2, 0))
            path.write_text("1 3\n")
            with self.assertRaisesRegex(ValueError, "tab-separated"):
                _friendship_edges(path, {"1": 0})

    def test_snap_and_original_tsv(self):
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "raw_gowalla"
            source.mkdir()
            (source / "raw_POIs.txt").write_text("A\t40.7\t-74\tpark\tUS\nB\t40.8\t-74\tstore\tUS\n")
            path = temp / "snap.gz"
            with gzip.open(path, "wt") as snap, (source / "raw_Checkins.txt").open("w") as original:
                for day in range(1, 6):
                    for minute, venue in ((0, "A"), (30, "B")):
                        stamp = f"2010-07-{day:02}T21:{minute:02}:00"
                        original.write(f"0\t{venue}\t{stamp}\t-240\n")
                        snap.write(f"0\t{stamp}Z\t40.7\t-74\t{venue}\n")
                        snap.write(f"0\t{stamp}Z\t35.69\t139.7\tC\n")
            for raw in (True, False):
                cfg = configparser.ConfigParser()
                cfg.read(ROOT / "prepare_data" / "prepare_config" / "prepare_gow_nyc.conf")
                cfg["Data"]["least_disuser_count"] = "1"
                cfg["Data"]["split_save"] = str(int(raw))
                config = temp / "data.conf"
                with config.open("w") as stream:
                    cfg.write(stream)
                cmd = ["--dataroot", directory, "--config", str(config)]
                if not raw:
                    cmd.extend(["--gowalla", str(path)])
                with redirect_stdout(StringIO()):
                    output = main(cmd)
                data = load_dataset_for_STCCR(output.name, output.parent, raw)
                timed = load_data_for_STCCR_TP(output.name, output.parent, raw, 10)
                self.assertEqual([len(x) for x in data[:3]], [3, 1, 1])
                self.assertEqual(timed[0].venue_cnt, 2)
                self.assertEqual(data[0].X_all_tim[0].tolist(), [17])
                self.assertEqual(data[0].X_all_geohash[0].shape, (1, 12))
                np.testing.assert_array_equal(data[-1], np.eye(2) if raw else np.zeros((2, 1)))


if __name__ == "__main__":
    unittest.main()
