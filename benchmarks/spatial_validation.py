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


def datasets(root, dataset="gow_nyc", session_only=False):
    preflight(root, dataset)
    name, users, venues, _ = ARCHIVES[dataset]
    data = []
    for split in ("train", "val"):
        with np.load(root / f"{split}_{name}.npz", allow_pickle=True) as archive:
            data.append(SessionBasedSequenceDataset(split, archive, "cpu", users, venues))
    if session_only:
        for split in data:
            split.restrict_to_current_session()
    normalize_history(data)
    with np.load(root / f"category_{name}.npz") as archive:
        return data, archive["categories"]


def trial(train, val, categories, seed, bits, pool=False):
    torch.manual_seed(seed)
    model = STCCR(STCCR_ModelConfig(
        paper_mode=True, downstream="TUL", loc_size=train.dataset.venue_cnt,
        uid_size=train.dataset.user_cnt, category_vector=categories,
        loc_emb_size=32, tim_emb_size=32, user_emb_size=32, hidden_size=32,
        geohash_size=16, category_size=16, num_layers=1, k=64, theta=.09,
    ))
    if bits:
        model.enable_bit_geohash()
    if pool:
        model.enable_tul_pool()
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
    parser.add_argument("--compare-pool", action="store_true",
                        help="Compare the binary geohash encoder with and without venue pooling")
    parser.add_argument("--tul-session-only", action="store_true",
                        help="Use only the current session on both training and validation splits")
    parser.add_argument("--all-users", action="store_true",
                        help="Use all released users with the same reduced network and training schedule")
    parser.add_argument("--csv", type=Path, help="Also save the six validation rows to a CSV file")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    (train, val), categories = datasets(args.dataroot, args.dataset, args.tul_session_only)
    # Sample users once, keeping all their train/validation sessions. The
    # classifier still scores every identity in the corresponding release.
    count = train.user_cnt if args.all_users else COHORTS[args.dataset]
    users = np.random.default_rng(42).permutation(train.user_cnt)[:count]
    splits = [Subset(d, np.flatnonzero(np.isin(d.X_users, users)).tolist()) for d in (train, val)]
    rows = []
    for seed in (11, 23, 47):
        for enabled in (False, True):
            bits = args.compare_pool or enabled
            pool = args.compare_pool and enabled
            scores = trial(*splits, categories, seed, bits, pool)
            row = dict(seed=seed, bit_geohash=bits, train=len(splits[0]),
                       validation=len(splits[1]), **scores)
            if args.compare_pool:
                row["tul_pool"] = pool
            if args.tul_session_only:
                row["session_only"] = True
            if args.all_users:
                row["all_users"] = True
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    if args.csv is not None:
        save_csv(args.csv, rows)


if __name__ == "__main__":
    main()
