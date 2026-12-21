"""Small paired TUL ablations on released training and validation sessions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from benchmarks.paper import ARCHIVES, preflight
from model.STCCR import STCCR, STCCR_ModelConfig
from paper_protocol import normalize_history
from preprocess.load_data_for_STCCR import SessionBasedSequenceDataset, collate_session_based
from training import _evaluate, _train_epoch


# Fixed before fitting. WeePlace uses the prefix of the seed-42 user
# permutation closest to 40,000 observed events across training histories.
COHORTS = {"gow_nyc": 256, "gow_tky": 96, "wee": 23}


def datasets(root, dataset="gow_nyc"):
    preflight(root, dataset)
    name, users, venues, _ = ARCHIVES[dataset]
    data = []
    for split in ("train", "val"):
        with np.load(root / f"{split}_{name}.npz", allow_pickle=True) as archive:
            data.append(SessionBasedSequenceDataset(split, archive, "cpu", users, venues))
    normalize_history(data)
    with np.load(root / f"category_{name}.npz") as archive:
        return data, archive["categories"]


def trial(train, val, categories, seed, bits):
    torch.manual_seed(seed)
    model = STCCR(STCCR_ModelConfig(
        paper_mode=True, downstream="TUL", loc_size=train.dataset.venue_cnt,
        uid_size=train.dataset.user_cnt, category_vector=categories,
        loc_emb_size=32, tim_emb_size=32, user_emb_size=32, hidden_size=32,
        geohash_size=16, category_size=16, num_layers=1, k=64, theta=.09,
    ))
    if bits:
        model.enable_bit_geohash()
    batches = DataLoader(train, batch_size=64, shuffle=True, collate_fn=collate_session_based)
    validation = DataLoader(val, batch_size=64, collate_fn=collate_session_based)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    queue = torch.zeros(2, 256, model.hidden_size)
    _train_epoch(model, batches, "TUL", optimizer, (1., 1., 1.), queue, True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    for _ in range(4):
        _train_epoch(model, batches, "TUL", optimizer, (0., 0., 0.), None, False)
    return _evaluate(model, validation, "TUL")


def save_csv(path, rows):
    """Store all paired trials in the same order as JSON output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, default=Path("STCCR_data"))
    parser.add_argument("--dataset", choices=tuple(COHORTS), default="gow_nyc")
    parser.add_argument("--csv", type=Path, help="Also save the six validation rows to a CSV file")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    (train, val), categories = datasets(args.dataroot, args.dataset)
    # Sample users once, keeping all their train/validation sessions. The
    # classifier still scores every identity in the corresponding release.
    users = np.random.default_rng(42).permutation(train.user_cnt)[:COHORTS[args.dataset]]
    splits = [Subset(d, np.flatnonzero(np.isin(d.X_users, users)).tolist()) for d in (train, val)]
    rows = []
    for seed in (11, 23, 47):
        for bits in (False, True):
            scores = trial(*splits, categories, seed, bits)
            row = dict(seed=seed, bit_geohash=bits, train=len(splits[0]),
                       validation=len(splits[1]), **scores)
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    if args.csv is not None:
        save_csv(args.csv, rows)


if __name__ == "__main__":
    main()
