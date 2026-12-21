"""POI and TUL datasets for STCCR."""

from types import SimpleNamespace

import numpy as np
import torch

from preprocess.common import SessionDataset, SPLITS, archives, pad, spatial_features


def tid_list_48(tm):
    return int(tm.hour) + (24 if tm.weekday() >= 5 else 0)


class SessionBasedSequenceDataset(SessionDataset):
    def __init__(self, split, loader, device, user_cnt, venue_cnt, feature_geohash=None):
        super().__init__(split, loader, device, user_cnt, venue_cnt)
        self.X_all_loc = self.X_locations
        self.Y_location = self.Y_locations
        # New archives store geohashes once per venue rather than once per visit.
        if feature_geohash is None:
            self.X_all_geohash = loader[split + "X_geohash"]
        else:
            self.X_all_geohash = [feature_geohash[row] for row in self.X_locations]
        if split + "X_local_weekdays" in loader and split + "X_local_hours" in loader:
            weekdays = loader[split + "X_local_weekdays"]
            hours = loader[split + "X_local_hours"]
            self.X_all_tim = [
                np.asarray(h, dtype=np.int64) + 24 * (np.asarray(w) >= 5)
                for h, w in zip(hours, weekdays)
            ]
        else:
            self.X_all_tim = [[tid_list_48(t) for t in row] for row in loader[split + "X_arrival_times"]]
        if len(self.X_all_tim) != len(self) or len(self.X_all_geohash) != len(self):
            raise ValueError(f"Inconsistent number of {split} spatial and temporal sequences")
        for i, length in enumerate(self.X_lengths):
            if min(len(self.X_all_tim[i]), len(self.X_all_geohash[i])) < length:
                raise ValueError(f"Missing time or geohash in {split} row {i}")

    def restrict_to_current_session(self):
        """Discard earlier sessions so a TUL query never repeats historical sessions."""
        def tail(rows):
            return [row[n-k:n] for row, n, k in zip(rows, self.X_lengths, self.target_lengths)]

        self.X_all_loc = self.X_locations = tail(self.X_locations)
        self.X_all_geohash = tail(self.X_all_geohash)
        self.X_all_tim = tail(self.X_all_tim)
        self.X_taus = [row.copy() for row in tail(self.X_taus)]
        for gaps in self.X_taus:
            gaps[0] = 0
        self.X_lengths = self.target_lengths.copy()

    @property
    def X_tau(self):
        return self.X_taus

    @property
    def Y_tau(self):
        return self.Y_taus


def load_data_from_dataset(
    set_name, loader, device, user_cnt, venue_cnt, save_split=None, name=None, data_root=None
):
    return SessionBasedSequenceDataset(set_name, loader, device, user_cnt, venue_cnt)


def load_dataset_for_STCCR(name, data_root, save_split=False, device=None):
    """Read split or combined NPZ files and one semantic vector per venue."""
    with archives(name, data_root, save_split) as (files, category_path):
        meta = files[-1]
        user_cnt, venue_cnt = int(meta["user_cnt"]), int(meta["venue_cnt"])
        features = spatial_features(meta)
        if "categories" in meta:
            vectors = meta["categories"]
        else:
            with np.load(category_path) as category_file:
                vectors = category_file["categories"]
        if vectors.shape[0] != venue_cnt:
            category_ids = features[0]
            if (
                category_ids is None
                or category_ids.numel() != venue_cnt
                or category_ids.min() < 0
                or category_ids.max() >= len(vectors)
            ):
                raise ValueError("Expected one semantic vector per venue or indexed category")
            vectors = vectors[category_ids.reshape(-1).numpy()]
        geohashes = meta.get("feature_geohash")
        datasets = [
            SessionBasedSequenceDataset(split, file, device, user_cnt, venue_cnt, geohashes)
            for split, file in zip(SPLITS, files)
        ]
    return (*datasets, *features, vectors)


class session_Batch(SimpleNamespace):
    """Padded inputs and flattened targets in descending sequence-length order."""


def collate_session_based(batch):
    dataset = batch[0][0]
    device = dataset.device
    ids = sorted((i for _, i in batch), key=dataset.X_lengths.__getitem__, reverse=True)
    lengths = [dataset.X_lengths[i] for i in ids]
    times = [np.asarray(dataset.X_all_tim[i][:n], dtype=np.int64) for i, n in zip(ids, lengths)]
    geohashes = [
        np.asarray(dataset.X_all_geohash[i][:n], dtype=np.float32) for i, n in zip(ids, lengths)
    ]
    return session_Batch(
        X_all_loc=pad([dataset.X_locations[i] for i in ids], device, torch.long),
        X_all_tim=pad(times, device, torch.long),
        X_all_geohash=pad(geohashes, device, torch.float32),
        X_tau=pad([dataset.X_taus[i] for i in ids], device, torch.float32),
        Y_tau=pad([dataset.Y_taus[i] for i in ids], device, torch.float32),
        X_users=torch.as_tensor(dataset.X_users[ids], dtype=torch.long, device=device),
        Y_location=torch.as_tensor(
            np.concatenate([dataset.Y_locations[i] for i in ids]), dtype=torch.long, device=device
        ),
        target_lengths=[dataset.target_lengths[i] for i in ids],
        X_lengths=lengths,
    )
