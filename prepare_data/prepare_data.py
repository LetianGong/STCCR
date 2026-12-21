"""Prepare trusted STCCR archives from the original TSV files or SNAP Gowalla."""

import argparse
from collections import Counter, defaultdict
import configparser
import csv
from datetime import datetime, timedelta, timezone
import gzip
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np

if __package__:
    from .sample_v3 import samples, sessions_for_user
else:
    from sample_v3 import samples, sessions_for_user


class Event(NamedTuple):
    utc: float
    venue: str
    local: datetime


def _utc(value):
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        dt = datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _raw_data(root, data, gowalla):
    low_lat, high_lat, low_lon, high_lon = (data.getfloat(x) for x in ("x1", "x2", "y1", "y2"))
    city = data["dataset_name"]
    venues = {}
    users = defaultdict(list)

    if gowalla is not None:
        # Filter coordinates before timestamp conversion. SNAP has no categories.
        zone = ZoneInfo(data["timezone"])
        opener = gzip.open if gowalla.suffix == ".gz" else open
        with opener(gowalla, "rt", encoding="utf-8") as stream:
            for line in stream:
                user, value, lat, lon, venue = line.rstrip().split("\t")
                lat = float(lat)
                if not low_lat <= lat <= high_lat:
                    continue
                lon = float(lon)
                if not low_lon <= lon <= high_lon:
                    continue
                utc = _utc(value)
                venues.setdefault(venue, (lat, lon, ""))
                users[user].append(Event(utc.timestamp(), venue, utc.astimezone(zone)))
    else:
        folder = root / ("raw_gowalla" if city.startswith("GOW") else "raw_weeplaces")
        with (folder / "raw_POIs.txt").open(encoding="utf-8") as stream:
            for venue, lat, lon, category, country in csv.reader(stream, delimiter="\t"):
                if country != data["country_name"]:
                    continue
                lat, lon = float(lat), float(lon)
                if low_lat <= lat <= high_lat and low_lon <= lon <= high_lon:
                    venues.setdefault(venue, (lat, lon, category))
        with (folder / "raw_Checkins.txt").open(encoding="utf-8") as stream:
            for user, venue, timestamp, offset in csv.reader(stream, delimiter="\t"):
                if venue not in venues:
                    continue
                utc = _utc(timestamp)
                local = utc.astimezone(timezone(timedelta(minutes=float(offset))))
                users[user].append(Event(utc.timestamp(), venue, local))
    return venues, users


def geohash(lat, lon):
    """12 base32 characters mapped to STCCR's alphanumeric feature indices."""
    bounds = [[-180.0, 180.0], [-90.0, 90.0]]
    point = [lon, lat]
    values = []
    code = 0
    for bit in range(60):
        axis = bit % 2
        lo, hi = bounds[axis]
        mid = (lo + hi) / 2
        upper = point[axis] >= mid
        bounds[axis][int(not upper)] = mid
        code = code * 2 + int(upper)
        if bit % 5 == 4:
            char = "0123456789bcdefghjkmnpqrstuvwxyz"[code]
            values.append(int(char, 36))
            code = 0
    return values


def _encode_categories(categories, model_name, batch_size):
    """Encode each distinct nonempty category once using the final [CLS] state."""
    if not categories:
        raise ValueError("--bert-model requires nonempty venue category labels")
    if batch_size <= 0:
        raise ValueError("--bert-batch-size must be positive")
    import torch

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install transformers and safetensors to use --bert-model") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.cls_token_id is None:
        raise ValueError("--bert-model requires a tokenizer with a [CLS] token")
    encoder = AutoModel.from_pretrained(model_name, trust_remote_code=False, use_safetensors=True)
    encoder.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(categories), batch_size):
            tokens = tokenizer(
                categories[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=min(512, encoder.config.max_position_embeddings),
                return_tensors="pt",
            )
            if not torch.all(tokens["input_ids"][:, 0] == tokenizer.cls_token_id):
                raise ValueError("Expected category text to start with [CLS]")
            hidden = encoder(**tokens, return_dict=True).last_hidden_state
            chunks.append(hidden[:, 0, :].float().cpu().numpy().copy())
    return np.concatenate(chunks)


def _friendship_edges(path, user_ids):
    """Filter raw TSV edges before mapping to the same user indices as X_users."""
    edges = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2:
                raise ValueError(f"{path}:{number} expected two tab-separated user IDs")
            source, target = (user_ids.get(key) for key in fields)
            if source is not None and target is not None and source != target:
                edges.add((source, target))
    return np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 2).T.copy()


def _features(venues, ids, data, bert_model=None, bert_batch_size=32):
    lat, lon, labels = zip(*(venues[v] for v in ids))
    lat, lon = np.asarray(lat), np.asarray(lon)
    categories = sorted(set(labels) - {""})
    lookup = {key: i for i, key in enumerate(categories)}
    indices = np.asarray([lookup.get(key, -1) for key in labels])
    # Deterministic one-hot categories for raw TSV. Unknown/SNAP categories
    # have no semantics and receive an explicitly zero-valued feature.
    known = indices >= 0
    if bert_model:
        features = _encode_categories(categories, bert_model, bert_batch_size)
        vectors = np.zeros((len(ids), features.shape[1]), dtype=np.float32)
        vectors[known] = features[indices[known]]
    else:
        vectors = np.zeros((len(ids), max(1, len(categories))), dtype=np.float32)
        vectors[known, indices[known]] = 1

    def grid(values, bins):
        positions = (values - values.min()) / max(np.ptp(values), 1e-8)
        return np.minimum((positions * bins).astype(np.int64), bins - 1)

    lat_n, lon_n = data.getint("latN"), data.getint("lngN")
    meta = dict(
        venue_cnt=len(ids),
        category_cnt=len(categories),
        feature_category=indices,
        latN=lat_n,
        lngN=lon_n,
        feature_lat_ori=lat,
        feature_lng_ori=lon,
        feature_lat=grid(lat, lat_n),
        feature_lng=grid(lon, lon_n),
        feature_geohash=np.asarray([geohash(a, b) for a, b in zip(lat, lon)], dtype=np.uint8),
    )
    return meta, vectors


def _columns(records, split):
    """NumPy 1.24+ requires ragged arrays to be declared explicitly."""
    columns = {}
    for key in records[0]:
        values = [record[key] for record in records]
        if isinstance(values[0], np.ndarray):
            column = np.empty(len(records), dtype=object)
            column[:] = values
        else:
            column = np.asarray(values, dtype=np.int64)
        columns[split + key] = column
    return columns


def prepare(data, root, gowalla=None, *, bert_model=None, bert_batch_size=32, friendships=None):
    venues, users = _raw_data(root, data, gowalla)
    print(f"Found {len(users)} users and {len(venues)} venues in the configured region", flush=True)
    # Match the released preparation script's visit-count threshold.
    counts = Counter(event.venue for events in users.values() for event in set(events))
    threshold = data.getint("least_disuser_count")
    keep = {venue for venue, count in counts.items() if count >= threshold}
    sessions = []
    user_ids = {}
    for user in sorted(users):
        events = [event for event in users[user] if event.venue in keep]
        if len(set(events)) < data.getint("least_checkins_count"):
            continue
        rows = sessions_for_user(
            events,
            data.getint("max_merge_seconds_limit"),
            data.getint("min_session_mins"),
            data.getint("max_delta_mins"),
        )
        if len(rows) >= 3:
            user_ids[user] = len(sessions)
            sessions.append(rows)
    if not sessions:
        raise ValueError(
            "No eligible users with 3 multi-event sessions. Check region and count thresholds."
        )
    used = {event.venue for rows in sessions for session in rows for event in session}
    ids = {name: i for i, name in enumerate(sorted(used))}
    edge_index = _friendship_edges(friendships, user_ids) if friendships is not None else None
    meta, vectors = _features(venues, ids, data, bert_model, bert_batch_size)
    meta["user_cnt"] = len(sessions)
    records = defaultdict(list)
    for user, rows in enumerate(sessions):
        for split, row in samples(rows, user, ids, data.getint("max_his_period_days")):
            records[split].append(row)

    output = root / "new_datasets"
    output.mkdir(parents=True, exist_ok=True)
    name = (
        "www_{dataset_name}_{max_his_period_days}H{max_merge_seconds_limit}M"
        "{max_delta_mins}d{min_session_mins}s{least_disuser_count}P"
        "{least_checkins_count}U.npz"
    ).format_map(data)
    if data.getboolean("split_save"):
        for split, rows in records.items():
            extra = meta if split == "test" else {}
            np.savez_compressed(output / f"{split}_{name}", **_columns(rows, split), **extra)
        np.savez_compressed(output / f"category_{name}", categories=vectors)
    else:
        for split, rows in records.items():
            meta.update(_columns(rows, split))
        np.savez_compressed(output / name, **meta, categories=vectors)
    if edge_index is not None:
        path = output / f"social_edges_{Path(name).stem}.npy"
        np.save(path, edge_index, allow_pickle=False)
        print(f"Saved {edge_index.shape[1]} directed friendship edges. Use --social-edges {path}")
    print(
        f"Saved {len(sessions)} users, {len(ids)} venues, {meta['category_cnt']} categories in {output}"
    )
    for split, rows in records.items():
        count = sum(row["X_target_lengths"] for row in rows)
        print(f"{split} {len(rows)} sessions, {count} targets")
    return output / name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).parent / "prepare_config" / "prepare_gow_nyc.conf"
    parser.add_argument("--config", type=Path, default=default)
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=Path("../data"),
        help="Input directory. Outputs go to its new_datasets subdirectory.",
    )
    parser.add_argument(
        "--gowalla", type=Path, help="SNAP loc-gowalla_totalCheckins.txt[.gz] with no category features"
    )
    parser.add_argument(
        "--bert-model",
        help="Optional local BERT directory or Hugging Face model ID (safetensors). "
        "Use [CLS] vectors for raw_POIs.txt categories. Default is one-hot.",
    )
    parser.add_argument("--bert-batch-size", type=int, default=32, help="Categories per encoder batch")
    parser.add_argument(
        "--friendships",
        type=Path,
        help="Optional TSV or gzip TSV of raw source and destination user IDs. "
        "Write retained edges to a separate social_edges_*.npy file.",
    )
    args = parser.parse_args(argv)
    config = configparser.ConfigParser()
    with args.config.open(encoding="utf-8") as stream:
        config.read_file(stream)
    if args.gowalla and not config["Data"]["dataset_name"].startswith("GOW"):
        parser.error("--gowalla requires a Gowalla configuration")
    if args.gowalla and args.bert_model:
        parser.error("SNAP Gowalla lacks category labels. Use --bert-model with raw_POIs.txt")
    if args.bert_batch_size <= 0:
        parser.error("--bert-batch-size must be positive")
    return prepare(
        config["Data"],
        args.dataroot,
        args.gowalla,
        bert_model=args.bert_model,
        bert_batch_size=args.bert_batch_size,
        friendships=args.friendships,
    )


if __name__ == "__main__":
    main()
