"""Shared single-device training, validation and checkpoint handling."""

import argparse
import configparser
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import get_s_baselines_total_loss_s_for_STCCR_DOWN, get_t_for_STCCR_TP_adv


def read_options(default_config, argv=None, *, time_prediction=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "config" / default_config)
    parser.add_argument("--dataroot", type=Path, default=Path("./STCCR_data"))
    parser.add_argument("--mode", choices=("train", "eval", "test"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N or mps")
    parser.add_argument("--social-edges", type=Path,
                        help="Optional [2, E] .npy friendships in internal user IDs for POI or TP")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paper", action="store_true",
                        help="Use the publication model, Table 4 settings and two-stage training")
    parser.add_argument("--bit-geohash", action="store_true",
                        help="Experimental paper variant with binary geohashes and normalized venue inputs")
    parser.add_argument("--tul-pool", action="store_true",
                        help="Add a pooled venue readout to the paper TUL classifier")
    parser.add_argument("--prefix-budget", type=int, default=0,
                        help="Bound supervised BiGRU events per group. Zero disables grouping.")
    parser.add_argument("--smoke", action="store_true",
                        help="Paper pipeline check on 64/16/16 sessions and one epoch per stage")
    parser.add_argument("--epochs", type=int, help="Override max_epochs")
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        help="Run contrastive pretraining for N epochs, then supervised fine-tuning",
    )
    parser.add_argument("--batch-size", type=int, help="Override batch size for every split")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit optional post-training calibration. Requires original training and "
        "validation splits on every run, including evaluation.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--checkpoint", type=Path, help="Override where to save/load best weights")
    if time_prediction:
        parser.add_argument("--decoder", choices=("MAE", "LogNormMix"))
    else:
        parser.add_argument("--tul-session-only", action="store_true",
                            help="Remove historical sessions from TUL training and queries")
    args = parser.parse_args(argv)
    if args.prefix_budget < 0 or (not args.paper and (args.prefix_budget or args.bit_geohash)):
        parser.error("--bit-geohash and nonnegative --prefix-budget require --paper")
    if args.paper and args.batch_size is not None and args.batch_size < 2:
        parser.error("Contrastive pretraining needs a batch size of at least two")
    if args.smoke and (not args.paper or args.epochs is not None or args.pretrain_epochs is not None):
        parser.error("--smoke requires --paper and sets both stage lengths")
    if args.smoke:
        args.epochs = args.pretrain_epochs = 1
        args.batch_size = args.batch_size or 8
    config = configparser.ConfigParser()
    with args.config.open(encoding="utf-8") as stream:
        config.read_file(stream)
    if args.tul_pool and (not args.paper or time_prediction or config["Model"]["downstream"] != "TUL"):
        parser.error("--tul-pool requires --paper with a TUL configuration")
    if args.paper:
        from paper_protocol import configure
        if args.calibrate or getattr(args, "decoder", None) == "MAE":
            parser.error("--paper requires uncalibrated predictions and LogNormMix for TP")
        configure(config, time_prediction)
    training = config["Training"]
    nni = None
    if training.getboolean("use_nni", False):
        import nni

        for key, value in nni.get_next_parameter().items():
            if key == "batch_size":
                training[key] = str(value)
            elif key == "user_emb_size" and time_prediction:
                config["Encoder"]["uid_emb_size"] = str(value)
            else:
                for section in config.sections():
                    if key in config[section]:
                        config[section][key] = str(value)
    if args.batch_size is not None:
        training["batch_size"] = str(args.batch_size)
    if args.epochs is not None:
        training["max_epochs"] = str(args.epochs)
    if args.pretrain_epochs is not None:
        training["pretrain_epochs"] = str(args.pretrain_epochs)
    if args.mode:
        training["mode"] = args.mode
    if time_prediction and args.decoder:
        config["DecoderT"]["decoder_name"] = args.decoder
    if training["mode"] not in ("train", "eval", "test"):
        parser.error("Training.mode must be train, eval or test")

    if args.device == "auto":
        ctx = training.get("ctx", "0").split(",")[0].strip()
        if ctx in {"cpu", "-1"} or not torch.cuda.is_available():
            device = torch.device("cpu")
        else:
            index = int(ctx)
            device = torch.device("cuda", index if 0 <= index < torch.cuda.device_count() else 0)
    else:
        device = torch.device(args.device)
        if device.type == "mps":
            if device.index not in (None, 0) or not torch.backends.mps.is_available():
                parser.error("MPS unavailable. Use --device cpu or auto")
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use --device cpu or auto")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = config["Data"]
    name = (
        "{dataset_name}_{max_his_period_days}H{max_merge_seconds_limit}M"
        "{max_delta_mins}d{min_session_mins}s{least_disuser_count}P"
        "{least_checkins_count}U"
    ).format_map(data)
    print(f"Dataset {name}, device {device}, seed {args.seed}", flush=True)
    return args, config, name, device, nni


def _save_checkpoint(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(model.state_dict(), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _evaluate(model, loader, task, save_filename=None, params_path=None):
    if task == "TP":
        mae, mape, rmse, loss, *extra = get_t_for_STCCR_TP_adv(
            loader, model, save_filename, params_path, return_tensor=True,
            return_nll=getattr(model, "paper_mode", False)
        )
        values = dict(loss=loss, mae=mae, rmse=rmse, mape=mape)
        if extra:
            values["nll_nats"] = extra[0]
        return values
    loss, hits, mrr = get_s_baselines_total_loss_s_for_STCCR_DOWN(
        loader, model, task, save_filename, params_path, return_ranks=True
    )
    return dict(loss=loss, **{f"hit_{k}": float(hits[k - 1]) for k in (1, 3, 5, 7, 10, 15, 20)}, mrr=mrr)


def _train_epoch(model, loader, task, optimizer, weights, queue, pretrain):
    model.train()
    spatial, temporal, joint = weights
    flags = [spatial > 0, temporal > 0, False, joint > 0]
    kwargs = {"return_tensor": True} if task == "TP" else {"skip_ranking": True}
    total_loss, count = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        if pretrain:
            contrastive, queue = model(
                batch, mode="pretrain", downstream=task, cont_conf=flags, queue=queue
            )
            loss = 0.0
        else:
            output = model(batch, mode="train", downstream=task, cont_conf=flags, queue=queue, **kwargs)
            loss = (1 - sum(weights)) * output[0]
            if any(flags):
                contrastive, queue = output[2:4]
        if any(flags):
            loss = loss + (spatial * contrastive[0] + temporal * contrastive[1] + joint * contrastive[3])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if temporal:
            model.update_momentum()
        if pretrain and getattr(model, "paper_mode", False):
            size = len(batch.X_tau)
        elif task == "TP":
            size = int(batch.target_lengths.sum())
        else:
            size = (batch.X_users if task == "TUL" else batch.Y_location).numel()
        total_loss = total_loss + loss.detach() * size
        count += size
    if not count:
        raise ValueError("No training targets")
    return total_loss.item() / count, queue


def _train(model, train_loader, val_loader, task, training, options, checkpoint, nni):
    paper = getattr(model, "paper_mode", False)
    epochs = training.getint("max_epochs")
    pretrain_epochs = training.getint("pretrain_epochs", 0)
    patience = training.getint("patience")
    display_step = training.getint("display_step")
    if epochs < 1 or pretrain_epochs < 0 or patience < 0 or display_step < 1:
        raise ValueError(
            "Expected positive max_epochs/display_step and nonnegative pretrain_epochs/patience"
        )

    weights = [options.getfloat("self_weight_" + key) for key in ("s", "t", "st")]
    if not options.getboolean("adv"):
        weights = [0.0] * 3
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) > 1:
        raise ValueError("Contrastive loss weights must be nonnegative and sum to at most one")
    if pretrain_epochs:
        if not sum(weights):
            raise ValueError("Pretraining requires adv=1 and at least one positive contrastive weight")
        weights = [1., 1., 1.] if paper else [w / sum(weights) for w in weights]
    elif paper:
        weights = [0.] * 3

    queue_length = options.getint("queue_length", 0)
    queue = None
    trainable = [p for p in model.parameters() if p.requires_grad]
    best_score, best_epoch = None, -1
    best_pretrain, stale = math.inf, 0
    pretrain_path = checkpoint.with_name(checkpoint.name + ".pretrain.params")
    # Negative indices are pretraining. Start Adam from scratch at fine-tuning.
    for epoch in range(-pretrain_epochs, epochs):
        if epoch < 0 and paper and patience and stale >= patience:
            continue
        if epoch in (-pretrain_epochs, 0):
            optimizer = torch.optim.Adam(
                trainable,
                weight_decay=training.getfloat("regularization"),
                lr=training.getfloat("learning_rate"),
                amsgrad=not paper,
            )
        if epoch == 0 and pretrain_epochs:
            if paper:
                model.load_state_dict(torch.load(pretrain_path, map_location="cpu", weights_only=True))
            queue = None
            weights = [0.0] * 3
        if (
            weights[0]
            and queue_length > 0
            and queue is None
            and epoch + pretrain_epochs >= options.getint("epoch_queue_starts", 0)
        ):
            queue = trainable[0].new_zeros(2, queue_length, model.hidden_size)
        train_loss, queue = _train_epoch(model, train_loader, task, optimizer, weights, queue, epoch < 0)
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        if epoch < 0:
            if paper:
                from model.pretraining import validation_contrast
                score = validation_contrast(model, val_loader, task, queue)
                if not math.isfinite(score):
                    raise FloatingPointError("Non-finite validation contrast")
                print(f"Pretrain validation contrast={score:.6f}", flush=True)
                if score < best_pretrain:
                    _save_checkpoint(model, pretrain_path)
                    best_pretrain, stale = score, 0
                else:
                    stale += 1
            if (epoch + pretrain_epochs) % display_step == 0:
                print(f"Pretrain epoch {epoch + pretrain_epochs}, loss={train_loss:.6f}", flush=True)
            continue

        validation = _evaluate(model, val_loader, task)
        metric = validation["mae" if task == "TP" else "hit_20"]
        if not all(math.isfinite(x) for x in validation.values()):
            raise FloatingPointError(f"Non-finite validation metric at epoch {epoch}")
        # Break ties with MRR when all classes fit within the first 20 results.
        score = (-metric,) if task == "TP" else (metric, validation["mrr"])
        if best_score is None or score > best_score:
            _save_checkpoint(model, checkpoint)
            best_score, best_epoch = score, epoch
        if epoch % display_step == 0:
            print(
                f"Epoch {epoch}, train_loss={train_loss:.6f}, " f"validation={json.dumps(validation)}",
                flush=True,
            )
        if nni is not None:
            nni.report_intermediate_result(metric)
        if patience and epoch - best_epoch >= patience:
            break
    print(f"Best epoch {best_epoch}, checkpoint {checkpoint}", flush=True)


def run(model, task, datasets, collate, args, config, name, device, nni):
    training = config["Training"]
    options = training if task == "TP" else config["Model"]
    directory = args.output_dir / name / ("STCCR_" + task)
    if getattr(args, "paper", False):
        directory = directory / "paper" / f"seed-{args.seed}"
        if getattr(args, "bit_geohash", False):
            model.enable_bit_geohash()
            directory /= "bit_geohash"
        if getattr(args, "tul_pool", False):
            model.enable_tul_pool()
            directory /= "tul_pool"
        model.prefix_budget = getattr(args, "prefix_budget", 0)
        if model.prefix_budget:
            directory /= f"budget-{model.prefix_budget}"
    if getattr(args, "smoke", False):
        from torch.utils.data import Subset
        directory /= "smoke"
        rng = np.random.default_rng(args.seed)
        datasets = [Subset(d, rng.permutation(len(d))[:size].tolist())
                    for d, size in zip(datasets, (64, 16, 16))]
        print("Smoke run only. Do not compare to paper results.", flush=True)
    if getattr(args, "tul_session_only", False):
        directory /= "current_session"
    if nni is not None:
        directory /= f"{nni.get_experiment_id()}.{nni.get_trial_id()}"
    checkpoint = args.checkpoint or directory / "best.params"
    if args.social_edges is not None:
        if task == "TUL":
            raise ValueError("User identities cannot be input to TUL")
        from model.social import SocialAttention
        embedding = model.emb_uid if task == "TP" else model.emb_user
        edges = np.load(args.social_edges, allow_pickle=False)
        model.social = SocialAttention(*embedding.weight.shape, edges)
    model.to(device)
    splits = ("train", "val", "test")

    def loader(split, dataset, shuffle=False):
        batch_size = training.getint("batch_size", fallback=training.getint(split + "_batch"))
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    evaluation = {key: loader(key, data) for key, data in zip(splits, datasets)}
    if training["mode"] == "train":
        staged = task == "TP" and model.decoder_name == "LogNormMix" and not model.paper_mode
        if staged:
            steps = config["DecoderT"].getint("rhythm_steps", 12)
            if steps < 0:
                raise ValueError("rhythm_steps must be nonnegative")
            model.rhythm.requires_grad_(False)
        train_loader = loader("train", datasets[0], shuffle=True)
        _train(model, train_loader, evaluation["val"], task, training, options, checkpoint, nni)
        if staged:
            from model.time_context import fit_mixture_residual

            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            model.rhythm.requires_grad_(True)
            if fit_mixture_residual(model, evaluation["train"], evaluation["val"], steps):
                _save_checkpoint(model, checkpoint)
    elif (args.checkpoint is None and not checkpoint.exists() and task != "TP"
          and not args.tul_session_only and not args.paper):
        legacy = args.output_dir / name / "STCCR" / "best.params"
        if legacy.exists():
            checkpoint = legacy
    print(f"Evaluating {checkpoint}", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    if args.calibrate:
        from model.calibration import calibrate

        calibration = calibrate(model, evaluation["train"], evaluation["val"])
        print(f"Calibration {json.dumps(calibration)}", flush=True)
    results = {}
    for split, batches in evaluation.items():
        save = split if training.getboolean("save_results", False) else None
        results[split] = _evaluate(model, batches, task, save, directory)
        print(f"{split} {json.dumps(results[split])}", flush=True)
    if nni is not None:
        nni.report_final_result(results["val"]["mae" if task == "TP" else "hit_20"])
    return results
