"""Compare original STCCR, v1 and v2 on raw Foursquare TSMC2014 NYC and TKY.

Use a trusted checkout of 7a200422169d456a2faa8f6a1876e484255319f4 as --baseline.
Supply --previous for v1 (c98c986) or use the repository's local Git history.
By default all three variants run without calibration. Example from the root:

    python -m benchmarks.compare_stccr --data ./dataset_tsmc2014 --baseline ../old --previous ../v1

This small chronological experiment is separate from the paper's datasets.
Please cite Yang et al., "Modeling User Activity Preference by Leveraging
User Spatial Temporal Characteristics in LBSNs", IEEE TSMC Systems (2015).
"""

import argparse
import json
import subprocess
import time
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from model import STCCR, STCCR_TP
from model.calibration import calibrate


V1_COMMIT = "c98c98605fd69a383b35bc6b6ca946019bcf4653"
VARIANTS = ("original", "v1", "v2")


def load_baseline(root, module):
    """Load the task implementation from a trusted checkout or the pinned v1 commit."""
    path = Path("model") / (module + ".py")
    if root is None:
        path = f"{V1_COMMIT}:{path.as_posix()}"
        try:
            source = subprocess.check_output(
                ["git", "show", path], cwd=Path(__file__).resolve().parents[1], text=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError("Pass --previous with a trusted checkout of c98c986") from error
    else:
        path = root / path
        source = path.read_text()
    # The original Sinkhorn code forces CUDA even when all inputs are on CPU.
    source = source.replace(".cuda(non_blocking=True)", "")
    namespace = {}
    exec(compile(source, str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def geohash(lat, lon):
    """Encode geographic coordinates as 12 normalized Base32 digits."""
    value = 0
    lat = int((float(lat) + 90) / 180 * (1 << 30))
    lon = int((float(lon) + 180) / 360 * (1 << 30))
    for bit in reversed(range(30)):
        value = (value << 2) | ((lon >> bit & 1) << 1) | (lat >> bit & 1)
    return [(value >> i & 31) / 31 for i in range(55, -1, -5)]


def read_city(path, users=64, places=1024, length=5):
    # The original files include out-of-order rows. Split by UTC before
    # choosing users, venues or features, keeping simultaneous visits together.
    records = path.read_bytes().splitlines()
    months = b"Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

    def timestamp(line):
        dt = line.rsplit(b"\t", 1)[1]
        return dt[-4:], months.index(dt[4:7]), dt[8:19]

    records.sort(key=timestamp)
    a, b = int(len(records) * 0.7), int(len(records) * 0.85)
    while timestamp(records[a]) == timestamp(records[a - 1]):
        a += 1
    while timestamp(records[b]) == timestamp(records[b - 1]):
        b += 1
    counts = Counter(r.split(b"\t", 1)[0] for r in records[:a])
    cohort = {uid: i for i, (uid, _) in enumerate(counts.most_common(users))}
    splits = [defaultdict(list) for _ in range(3)]
    venues = Counter()
    metadata = {}
    categories = {}
    for row, line in enumerate(records):
        uid, venue, category, _, lat, lon, offset, utc = line.split(b"\t")
        if uid not in cohort:
            continue
        split = int(row >= a) + int(row >= b)
        stamp = datetime.strptime(utc.decode(), "%a %b %d %H:%M:%S +0000 %Y")
        local = stamp + timedelta(minutes=int(offset))
        hour = local.hour + 24 * (local.weekday() >= 5)
        visits = splits[split][cohort[uid]]
        if visits and stamp < visits[-1][0]:
            raise ValueError("Expected TSMC2014 records sorted by time")
        visits.append((stamp, venue, hour))
        if split == 0:
            venues[venue] += 1
            if venue not in metadata:
                metadata[venue] = (categories.setdefault(category, len(categories)), geohash(lat, lon))

    # 0 is unknown, kept out of POI targets. Shared category IDs use one-hot
    # features, not external BERT weights or validation/test metadata.
    vocab = {v: i + 1 for i, (v, _) in enumerate(venues.most_common(places))}
    features = np.zeros((len(vocab) + 1, 768), dtype=np.float32)
    geo = torch.zeros(len(features), 12)
    for venue, idx in vocab.items():
        category, digits = metadata[venue]
        features[idx, category] = 1
        geo[idx] = torch.tensor(digits)

    windows = []
    for split in splits:
        samples = []
        for user, visits in split.items():
            for end in range(length, len(visits), length):
                window = visits[end - length:end + 1]
                ids = [vocab.get(v, 0) for _, v, _ in window]
                gaps = [(right[0] - left[0]).total_seconds() / 60
                        for left, right in zip(window, window[1:])]
                samples.append((user, ids[:-1], [v[2] for v in window[:-1]],
                                [0.] + gaps[:-1], ids[-1], gaps[-1]))
        windows.append(tuple(map(torch.tensor, zip(*samples))))
    return windows, features, geo


def prepare(windows, task):
    data = []
    for users, loc, hour, gaps, target, minutes in windows:
        keep = torch.ones(len(users), dtype=torch.bool)
        if task == "POI":
            keep = target > 0
        elif task == "TP":
            keep = (minutes >= 1) & (minutes <= 1440)
        data.append(tuple(x[keep] for x in (users, loc, hour, gaps.log1p(), target, minutes)))
    return data


def make_batch(data, indices, task, legacy, geo):
    users, loc, hour, gaps, target, minutes = [x[indices] for x in data]
    n, length = loc.shape
    if task == "TP":
        # Original TP internally subtracts one observed position and assumes
        # no leading zero gap. Reserve a nonzero sentinel for its discarded
        # terminal location so even an unknown venue cannot change the length.
        return SimpleNamespace(
            X_location=loc, X_all_tim=hour, X_user=users,
            X_length=torch.full((n,), length + int(legacy)),
            X_tau=gaps[:, 1:] if legacy else gaps, target_lengths=torch.ones(n, dtype=torch.long),
            Y_location=torch.ones(n, 1, dtype=torch.long), Y_tau=minutes[:, None],
        )
    # Legacy code replaces the final input gap with Y_tau. Supply only the last
    # *observed* gap, never the true time to the next visit.
    return SimpleNamespace(
        X_all_loc=loc, X_all_tim=hour, X_all_geohash=geo[loc], X_users=users,
        X_lengths=[length] * n, target_lengths=[1] * n, X_tau=gaps,
        Y_location=target, Y_tau=gaps[:, -1:],
    )


def models(task, old, features, train, previous):
    common = dict(loc_emb_size=16, hidden_size=32, tim_emb_size=8, uid_size=64,
                  user_emb_size=16, num_layers=2, rnn_type="GRU", k=8,
                  epsilon=0.05, theta=0.18, temperature=0.1)
    if task == "TP":
        y = train[-1].log()
        cfg = dict(**common, uid_num=64, uid_emb_size=16, loc_num=len(features),
                   shift_init=y.mean(), scale_init=y.std(), dropout=0.1,
                   time_interval_minutes=10, nmb_crops=[2], world_size=1)
        baseline = old.STCCR_TP(old.STCCR_TP_ModelConfig(**cfg))
        v1 = previous.STCCR_TP(previous.STCCR_TP_ModelConfig(**cfg))
    else:
        cfg = dict(**common, loc_size=len(features), device="cpu", category_size=8,
                   geohash_size=8, category_vector=features, dropout_spatial=0.3,
                   dropout_rate_1=0.5, dropout_rate_2=0.5, downstream=task, tim_size=48)
        baseline = old.STCCR(old.STCCR_ModelConfig(**cfg))
        v1 = previous.STCCR(previous.STCCR_ModelConfig(**cfg))
        baseline.temporal_encoder_momentum.requires_grad_(False)

    # Preserve the exact original/v1 RNG sequence, including the v1 constructor
    # before Xavier initialization, even when training only a single variant.
    for param in baseline.parameters():
        if param.ndim > 1:
            torch.nn.init.xavier_uniform_(param)
    v1.load_state_dict(baseline.state_dict())
    v1.temporal_encoder_momentum.load_state_dict(v1.temporal_encoder.state_dict())

    if task == "TP":
        v2 = STCCR_TP.STCCR_TP(STCCR_TP.STCCR_TP_ModelConfig(**cfg, history_log1p=True))
    else:
        v2 = STCCR.STCCR(STCCR.STCCR_ModelConfig(**cfg))
    # Keep v2's fresh initialization for new layers. Copy all v1 parameters and
    # buffers strictly, including its momentum encoder, before either is trained.
    state = v2.state_dict()
    state.update(v1.state_dict())
    v2.load_state_dict(state)
    return {"original": baseline, "v1": v1, "v2": v2}


@torch.no_grad()
def evaluate(model, data, task, legacy, geo):
    model.eval()
    values = []
    for idx in torch.arange(len(data[0])).split(128):
        batch = make_batch(data, idx, task, legacy, geo)
        options = {} if legacy or task == "TP" else {"return_ranks": True}
        _, pred, *_ = model(batch, mode="test", cont_conf=[0] * 4, downstream=task, **options)
        if task == "TP":
            values.append((pred.flatten() - batch.Y_tau.flatten()).abs())
        elif legacy:
            label = batch.X_users if task == "TUL" else batch.Y_location
            values.append((pred == label[:, None]).nonzero()[:, 1] + 1)
        else:
            values.append(pred)
    v = torch.cat(values).float()
    if task == "TP":
        # Report MAPE as a ratio, with a minimum denominator of one minute.
        return dict(mae=v.mean().item(), rmse=v.square().mean().sqrt().item(),
                    mape=(v / data[-1].clamp_min(1)).mean().item())
    return dict(mrr=v.reciprocal().mean().item(), acc1=(v == 1).float().mean().item(),
                acc20=(v <= 20).float().mean().item())


def run(model, task, variant, data, geo, epochs, seed, calibrated=False):
    if calibrated and variant != "v1":
        raise ValueError("Only the historical v1 calibration experiment is supported")
    legacy = variant == "original"
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-5, amsgrad=True)
    queue = torch.zeros(2, 256, 32)
    best, elapsed = float("-inf"), 0.0
    for epoch in range(epochs):
        model.train()
        start = time.perf_counter()
        for idx in torch.randperm(len(data[0][0]), generator=rng).split(128):
            if len(idx) < 2:
                continue
            batch = make_batch(data[0], idx, task, legacy, geo)
            optimizer.zero_grad()
            options = {} if legacy or task == "TP" else {"skip_ranking": True}
            loss, _, aux, *_ = model(batch, mode="train", downstream=task, cont_conf=[1, 1, 0, 1],
                                     queue=queue, **options)
            objective = 0.85 * loss + 0.05 * sum(aux)
            objective.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            if not legacy:
                model.update_momentum()
            elif task != "TP":
                with torch.no_grad():
                    for key, online in zip(model.temporal_encoder_momentum.parameters(),
                                           model.temporal_encoder.parameters()):
                        key.lerp_(online, 0.05)
        elapsed += time.perf_counter() - start
        validation = evaluate(model, data[1], task, legacy, geo)
        score = -validation["mae"] if task == "TP" else validation["mrr"]
        if score > best:
            best = score
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1
    model.load_state_dict(best_state)
    calibration = {}
    if calibrated:
        def batches(split):
            for idx in torch.arange(len(split[0])).split(128):
                yield make_batch(split, idx, task, False, geo)

        calibration = calibrate(model, batches(data[0]), batches(data[1]))
    return dict(**evaluate(model, data[2], task, legacy, geo), seconds=elapsed,
                epoch=best_epoch, **calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted 7a20042 checkout")
    parser.add_argument("--previous", type=Path, help="Trusted c98c986 checkout (default: local Git)")
    parser.add_argument("--cities", nargs="+", default=["NYC", "TKY"])
    parser.add_argument("--tasks", nargs="+", choices=("POI", "TUL", "TP"),
                        default=["POI", "TUL", "TP"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47])
    parser.add_argument("--epochs", type=int, default=5)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS,
                           help="Uncalibrated variants to train (default: all three)")
    selection.add_argument("--calibrated-only", action="store_true",
                           help="Reproduce only the historical v1 calibration experiment")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    variants = ("v1",) if args.calibrated_only else args.variants
    torch.set_num_threads(1)
    modules = {}
    for module in ("STCCR", "STCCR_TP"):
        modules[module] = (load_baseline(args.baseline, module), load_baseline(args.previous, module))
    for city in args.cities:
        windows, features, geo = read_city(args.data / f"dataset_TSMC2014_{city}.txt")
        for task in args.tasks:
            data = prepare(windows, task)
            old, previous = modules["STCCR_TP" if task == "TP" else "STCCR"]
            for seed in args.seeds:
                torch.manual_seed(seed)
                initialized = models(task, old, features, data[0], previous)
                for variant in variants:
                    result = run(initialized[variant], task, variant, data, geo, args.epochs, seed,
                                 calibrated=args.calibrated_only)
                    print(json.dumps(dict(city=city, task=task, seed=seed, variant=variant,
                                          legacy=variant == "original", calibrated=args.calibrated_only,
                                          sizes=[len(d[0]) for d in data], **result)), flush=True)


if __name__ == "__main__":
    main()
