"""Shared NPZ readers and ragged, unpadded check-in sequences."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


SPLITS = ("train", "val", "test")


@contextmanager
def archives(name, data_root, save_split):
    """Open only trusted project datasets. Legacy NPZ files contain pickled lists."""
    name = name if name.endswith(".npz") else name + ".npz"
    root = Path(data_root)
    with ExitStack() as stack:

        def read(path):
            return stack.enter_context(np.load(path, allow_pickle=True))

        if save_split:
            files = [read(root / (split + "_" + name)) for split in SPLITS]
        else:
            path = root / name
            # Some previous releases bundled all splits under test_<name>.npz.
            if not path.exists() and (root / ("test_" + name)).exists():
                path = root / ("test_" + name)
            files = [read(path)] * 3
        yield files, root / ("category_" + name)


def spatial_features(meta):
    def tensor(key):
        if key in meta:
            return torch.as_tensor(meta[key], dtype=torch.long)
        return None

    return (
        tensor("feature_category"),
        tensor("feature_lat"),
        tensor("feature_lng"),
        meta.get("latN"),
        meta.get("lngN"),
        meta.get("category_cnt"),
    )


def pad(rows, device, dtype):
    """Pad to the current batch maximum only, then transfer the batch once."""
    tensors = [torch.as_tensor(row, dtype=dtype) for row in rows]
    return pad_sequence(tensors, batch_first=True).to(device)


def observed_clock(loader, split, lengths):
    """Encode observed local hours only. Padding can differ between the two arrays."""
    if split + "X_local_hours" not in loader or split + "X_local_weekdays" not in loader:
        return None
    hours = loader[split + "X_local_hours"]
    weekdays = loader[split + "X_local_weekdays"]
    if len(hours) != len(lengths) or len(weekdays) != len(lengths):
        raise ValueError(f"Inconsistent number of {split} time sequences")
    result = []
    for i, n in enumerate(lengths):
        h = np.asarray(hours[i][:n], dtype=np.int64)
        w = np.asarray(weekdays[i][:n], dtype=np.int64)
        if h.shape != (n,) or w.shape != (n,):
            raise ValueError(f"Missing observed time in {split} row {i}")
        if h.min() < 0 or h.max() >= 24 or w.min() < 0 or w.max() >= 7:
            raise ValueError(f"Invalid local hour or weekday in {split} row {i}")
        result.append(h + 24 * (w >= 5))
    return result


class SessionDataset(Dataset):
    """Common data for POI, TUL and TP. Location ID zero is a valid check-in."""

    def __init__(self, split, loader, device, user_cnt, venue_cnt):
        self.device = device
        self.user_cnt = int(user_cnt)
        self.venue_cnt = int(venue_cnt)
        self.X_users = np.asarray(loader[split + "X_users"], dtype=np.int64).reshape(-1)
        locations = loader[split + "X_locations"]
        deltas = loader[split + "X_delta_times"]
        targets = loader[split + "Y_locations"]
        times = loader[split + "Y_delta_times"]
        lengths = loader.get(split + "X_lengths")
        counts = loader.get(split + "X_target_lengths")
        if lengths is None:
            lengths = list(map(len, locations))
        if counts is None:
            counts = list(map(len, targets))
        if len(self) == 0:
            raise ValueError(f"Empty {split} split")
        if any(len(x) != len(self) for x in (locations, deltas, targets, times, lengths, counts)):
            raise ValueError(f"Inconsistent number of {split} sequences")
        if self.X_users.min() < 0 or self.X_users.max() >= self.user_cnt:
            raise ValueError(f"User index out of range in {split}")

        # CACSR-style archives included the last target in X_lengths. Its
        # location is absent from X_locations and must remain absent from X.
        self.X_lengths = [
            len(row) if n == len(row) + 1 else int(n) for n, row in zip(lengths, locations)
        ]
        self.target_lengths = list(map(int, counts))
        self.X_locations, self.X_taus = [], []
        self.Y_locations, self.Y_taus = [], []
        for i, (length, count) in enumerate(zip(self.X_lengths, self.target_lengths)):
            if not 0 < count <= length <= len(locations[i]):
                raise ValueError(f"Invalid input/target lengths in {split} row {i}")
            x = np.asarray(locations[i][:length], dtype=np.int64)
            y = np.asarray(targets[i][:count], dtype=np.int64)
            tau = np.asarray(deltas[i][:length], dtype=np.float32)
            truth = np.asarray(times[i][:count], dtype=np.float32)
            if y.size != count or truth.size != count:
                raise ValueError(f"Missing targets in {split} row {i}")
            # Archives may omit the zero interval of the first check-in.
            if tau.size == length - 1:
                tau = np.insert(tau, 0, 0)
            if tau.size != length:
                raise ValueError(f"Input times do not match locations in {split} row {i}")
            if min(x.min(), y.min()) < 0 or max(x.max(), y.max()) >= self.venue_cnt:
                raise ValueError(f"Location index out of range in {split} row {i}")
            if (
                not np.isfinite(tau).all()
                or not np.isfinite(truth).all()
                or min(tau.min(), truth.min()) < 0
            ):
                raise ValueError(f"Invalid time interval in {split} row {i}")
            self.X_locations.append(x)
            self.X_taus.append(tau)
            self.Y_locations.append(y)
            self.Y_taus.append(truth)

    def __len__(self):
        return len(self.X_users)

    @property
    def num_series(self):
        return len(self)

    def real_length(self):
        return sum(self.target_lengths)

    def __repr__(self):
        return f"{type(self).__name__}({len(self)} sequences, {self.real_length()} targets)"

    def get_tau_log_mean_std_Y(self):
        """Compute training statistics before padding, with unit scale for constants."""
        y = torch.from_numpy(np.concatenate(self.Y_taus))
        # Preserve genuine zero targets using the same floor as STCCR_TP.forward.
        logy = y.clamp_min(1e-2).log()
        std = logy.std() if logy.numel() > 1 else logy.new_tensor(1.0)
        return logy.mean(), torch.where(std > 1e-6, std, torch.ones_like(std))

    def get_mean_std_Y_tau(self):
        y = torch.from_numpy(np.concatenate(self.Y_taus))
        return y.mean(), y.std(unbiased=y.numel() > 1)

    def normalize_Y_tau(self, mean, std):
        self.Y_taus = [(row - float(mean)) / float(std) for row in self.Y_taus]
        return self

    def __getitem__(self, i):
        # DataLoader collates within the worker, so no full datasets are transferred.
        return self, i
