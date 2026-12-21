"""Verify the public release and compare STCCR with Tables 1–3, without calibration."""

import argparse
import configparser
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

import train_STCCR
import train_STCCR_TP
from benchmarks.download import file_digest, release, verify
from paper_protocol import configure


# Each split size is the number of supervised positions, not the session count.
ARCHIVES = {
    "gow_nyc": ("www_GOW_NYC_120H10800M1440d120s50P10U", 2333, 7690, (44717, 14473, 14832)),
    "gow_tky": ("www_GOW_TKY_120H10800M1440d120s10P10U", 3583, 46278, (76262, 25938, 26716)),
    "wee": ("www_WEE_30H3600M1440d120s10P10U", 1028, 9295, (58779, 21121, 24862)),
}
# In the order Hit@5, Hit@20, MRR (all percent), or MAE, RMSE, NLL(e-2).
TARGETS = {
    "gow_nyc": {"POI": (38.38, 54.78, 31.24), "TUL": (66.17, 74.04, 61.79),
                "TP": (24.25, 34.68, 64.86)},
    "gow_tky": {"POI": (23.62, 34.43, 17.93), "TUL": (75.48, 82.08, 70.97),
                "TP": (20.99, 31.87, 59.16)},
    "wee": {"POI": (39.16, 55.36, 30.07), "TUL": (84.58, 90.14, 78.03),
            "TP": (27.28, 35.28, 75.41)},
}
SEEDS = (11, 23, 47, 97, 127)


def preflight(root, dataset):
    """Check digests and numeric metadata before any legacy pickle is read."""
    name, users, venues, counts = ARCHIVES[dataset]
    expected = {row["name"]: row for row in release()}
    splits = {}
    for part in ("train", "val", "test", "category"):
        path = root / f"{part}_{name}.npz"
        verify(path, expected[path.name])
        with np.load(path, allow_pickle=False) as data:
            if part == "category":
                if data["categories"].shape not in ((venues, 1, 768), (venues, 768)):
                    raise ValueError(f"Unexpected category vectors in {path.name}")
                continue
            if part == "test" and (int(data["user_cnt"]), int(data["venue_cnt"])) != (users, venues):
                raise ValueError("Unexpected user or venue counts")
            sizes = data[part + "X_target_lengths"]
            if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or (sizes < 1).any():
                raise ValueError(f"Invalid target lengths in {path.name}")
            splits[part] = {"sessions": len(sizes), "targets": int(sizes.sum())}
    if tuple(s["targets"] for s in splits.values()) != counts:
        raise ValueError("Unexpected per-split target counts")
    return dict(users=users, venues=venues, splits=splits, total=sum(counts))


def compare(dataset, task, trials):
    """Report all runs. Never use the best test seed as the experiment score."""
    if len(trials) != 5 or len({r["seed"] for r in trials}) != 5:
        raise ValueError("Five distinct seeds required")
    classification = task != "TP"
    keys = ("hit_5", "hit_20", "mrr") if classification else ("mae", "rmse", "nll_nats", "mape")
    result = {}
    for key, target in zip(keys, (*TARGETS[dataset][task], None)):
        values = [row[key] * (100 if classification else 1) for row in trials]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Non-finite {key}")
        mean = statistics.mean(values)
        entry = {"mean": mean, "sd": statistics.stdev(values)}
        if key == "nll_nats":
            # §5.3 says MAPE. Table 3 says NLL(e-2) without specifying the
            # log-time transformation or inclusion of its Jacobian.
            entry.update(table_label="NLL(e-2)", table_value=target, meets=None)
        elif target is not None:
            entry.update(target=target, observed_minus_target=mean - target,
                         meets=mean >= target if classification else mean <= target)
        result[key] = entry
    return result


def variant(opts):
    """Omit default flags so unmodified original trial records can still replay."""
    options = {}
    if opts.bit_geohash:
        options["bit_geohash"] = True
    if opts.tul_pool:
        options["tul_pool"] = True
    if opts.prefix_budget:
        options["prefix_budget"] = opts.prefix_budget
    return options


def profile(config, dataset, task, seed, opts):
    settings = configparser.ConfigParser()
    settings.read(config, encoding="utf-8")
    configure(settings, task == "TP")
    training = settings["Training"]
    training["batch_size"] = str(opts.batch_size)
    if opts.smoke:
        training["pretrain_epochs"] = training["max_epochs"] = "1"
    return {
        "dataset": dataset, "task": task, "seed": seed, "smoke": opts.smoke,
        **variant(opts),
        "calibration": False, "social_edges": False,
        "manifest_sha256": file_digest(Path(__file__).with_name("release.json")),
        "settings": {section: dict(settings[section]) for section in settings.sections()},
    }


def check_run(path, protocol):
    """Do not count short, substituted or differently configured checkpoints."""
    saved = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if saved["protocol"] != protocol or file_digest(path) != saved["sha256"]:
        raise ValueError(f"Protocol or checkpoint mismatch for {path.name}")


def run(opts):
    report = dict(torch=str(torch.__version__), numpy=np.__version__, device=opts.device,
                  preflight={}, results={}, mode="preflight")
    for dataset in opts.datasets:
        report["preflight"][dataset] = preflight(opts.dataroot, dataset)
    if not (opts.run or opts.smoke):
        return report
    report["mode"] = "smoke" if opts.smoke else "five_seed"
    report["batch_size"] = opts.batch_size
    report.update(variant(opts))
    report["seeds"] = [42] if opts.smoke else list(SEEDS)
    report["classification_units"] = "percent"
    report["time_units"] = "minutes, NLL in nats, MAPE as a ratio with a 0.01 minute floor"
    report["social_edges"] = False
    report["calibration"] = False
    report["device"] = ("cuda:0" if torch.cuda.is_available() else "cpu") if opts.device == "auto" else opts.device
    report["limitations"] = ["No friendship graph in the release.",
                             "Table 3 NLL convention unresolved. No pass/fail on NLL."]
    for dataset in opts.datasets:
        for task in opts.tasks:
            script = train_STCCR_TP if task == "TP" else train_STCCR
            config = Path(__file__).resolve().parents[1] / "config" / f"STCCR_{dataset}_{task}.conf"
            rows = []
            for seed in report["seeds"]:
                path = opts.output_dir / "checkpoints" / report["mode"] / f"{dataset}-{task}-{seed}.params"
                protocol = profile(config, dataset, task, seed, opts)
                cli = ["--config", str(config), "--paper", "--dataroot", str(opts.dataroot),
                       "--output-dir", str(opts.output_dir), "--device", report["device"],
                       "--checkpoint", str(path),
                       "--seed", str(seed), "--batch-size", str(opts.batch_size)]
                if opts.smoke:
                    cli.append("--smoke")
                if opts.bit_geohash:
                    cli.append("--bit-geohash")
                if opts.tul_pool:
                    cli.append("--tul-pool")
                if opts.prefix_budget:
                    cli.extend(["--prefix-budget", str(opts.prefix_budget)])
                replay = opts.eval_only or (opts.resume and path.with_suffix(".json").is_file())
                if replay:
                    check_run(path, protocol)
                    cli.extend(["--mode", "eval"])
                scores = script.main(cli)["test"]
                if not all(math.isfinite(v) for v in scores.values()):
                    raise FloatingPointError("Non-finite test score")
                if not replay:
                    record = dict(protocol=protocol, sha256=file_digest(path), device=report["device"],
                                  torch=report["torch"], numpy=report["numpy"])
                    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                rows.append({"seed": seed, **scores})
                # Persist every raw result before the next potentially long run.
                dest = opts.output_dir / f"{dataset}-{task}-{report['mode']}.csv"
                with dest.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
            report["results"][f"{dataset}-{task}"] = (
                {"pipeline_only": True} if opts.smoke else compare(dataset, task, rows)
            )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, default=Path("STCCR_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/reproduction"))
    parser.add_argument("--datasets", nargs="+", choices=tuple(ARCHIVES), default=list(ARCHIVES))
    parser.add_argument("--tasks", nargs="+", choices=("POI", "TUL", "TP"), default=["POI", "TUL", "TP"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--bit-geohash", action="store_true",
                        help="Experimental binary geohashes with normalized venue inputs")
    parser.add_argument("--tul-pool", action="store_true",
                        help="Add a pooled venue readout to TUL. Requires --tasks TUL")
    parser.add_argument("--prefix-budget", type=int, default=0,
                        help="Group supervised prefixes by total number of recurrent events")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Train all five seeds on the full splits")
    mode.add_argument("--smoke", action="store_true", help="Pipeline check only, no score comparisons")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--eval-only", action="store_true", help="Reload checkpoints with --run or --smoke")
    reuse.add_argument("--resume", action="store_true",
                       help="Re-evaluate verified completed trials and train missing trials from scratch")
    opts = parser.parse_args(argv)
    if (opts.eval_only or opts.resume) and not (opts.run or opts.smoke):
        parser.error("--eval-only and --resume require --run or --smoke")
    if opts.batch_size is not None and opts.batch_size < 2:
        parser.error("Contrastive training needs a batch size of at least two")
    if opts.batch_size is None:
        opts.batch_size = 8 if opts.smoke else 64
    if opts.prefix_budget < 0:
        parser.error("--prefix-budget must be nonnegative")
    if opts.bit_geohash:
        opts.output_dir /= "bit_geohash"
    if opts.tul_pool:
        if opts.tasks != ["TUL"]:
            parser.error("--tul-pool requires --tasks TUL")
        opts.output_dir /= "tul_pool"
    if opts.prefix_budget:
        opts.output_dir /= f"budget-{opts.prefix_budget}"
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    report = run(opts)
    payload = json.dumps(report, allow_nan=False, indent=2)
    (opts.output_dir / f"paper-{report['mode']}.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
