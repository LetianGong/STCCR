"""Fixed paired TUL test on all released users with current sessions only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from benchmarks.paper import ARCHIVES, preflight
from benchmarks.spatial_validation import save_csv, trial
from paper_protocol import normalize_history
from preprocess.load_data_for_STCCR import SessionBasedSequenceDataset


SEED = 97


def heldout(root, dataset):
    preflight(root, dataset)
    name, users, venues, _ = ARCHIVES[dataset]
    data = []
    for part in ("train", "test"):
        with np.load(root / f"{part}_{name}.npz", allow_pickle=True) as archive:
            sessions = SessionBasedSequenceDataset(part, archive, "cpu", users, venues)
        sessions.restrict_to_current_session()
        data.append(sessions)
    normalize_history(data)  # Fits only on the first (training) partition.
    train, test = [Subset(split, range(len(split))) for split in data]
    with np.load(root / f"category_{name}.npz", allow_pickle=False) as archive:
        categories = archive["categories"]
    rows = []
    for enabled in (False, True):
        metrics = trial(train, test, categories, SEED, bits=True, pool=enabled)
        row = dict(dataset=dataset, seed=SEED, users=users, train=len(train), test=len(test),
                   bit_geohash=True, session_only=True, tul_pool=enabled, calibration=False, **metrics)
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, default=Path("STCCR_data"))
    parser.add_argument("--dataset", choices=tuple(ARCHIVES), required=True)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = heldout(args.dataroot, args.dataset)
    if args.csv is not None:
        save_csv(args.csv, rows)


if __name__ == "__main__":
    main()
