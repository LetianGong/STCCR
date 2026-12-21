"""Evaluation helpers shared by STCCR and its legacy baselines."""

import math
import os
from pathlib import Path

import numpy as np
import torch


class DotDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def _ranks(y, predictions):
    """First match, 1-based. A missing class in a truncated list gets no credit."""
    y = np.asarray(y).reshape(-1)
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.shape[0] != y.size:
        raise ValueError("Expected one ranked list per target")
    if predictions.shape[1] == 0:
        return np.full(y.size, np.inf)
    matches = predictions == y[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, np.inf)


def evaluate_location(y, top_k_pred, K=20):
    """Compute Hit@1..K and MRR over the full set of supplied predictions."""
    ranks = _ranks(y, top_k_pred)
    if not ranks.size or K <= 0:
        raise ValueError("Expected nonempty targets and a positive K")
    return (ranks[:, None] <= np.arange(1, K + 1)).mean(axis=0), (1 / ranks).mean()


def get_total_prob_c(
    loader,
    model,
    gts,
    gss,
    time_info,
    week_info,
    feature_category,
    feature_lat,
    feature_lng,
    feature_lat_ori,
    feature_lng_ori,
    save_filename=None,
    params_path=None,
    distance=None,
):
    """
    calculates the loss, mae and mape for the entire data loader
    :param loader:
    :param save:
    :return:
    """
    all_topic = []
    all_label = []
    for input in loader:
        topic, gamma_c = model.get_gammac(
            input,
            gss,
            feature_category,
            feature_lat,
            feature_lng,
            feature_lat_ori,
            feature_lng_ori,
            gts,
            time_info,
            week_info,
            distance=distance,
        )  # (batch_size,), (batch_size,)
        all_topic.append(topic.detach().cpu().numpy())
        all_label.append(gamma_c.detach().cpu().numpy())
    all_topic = np.concatenate(all_topic)
    all_label = np.concatenate(all_label)
    all_label_index = np.argmax(all_label, axis=1)
    print("all_label:", all_label[:10])
    print("all_label_index:", all_label_index[:10])
    if save_filename is not None:
        filename = os.path.join(params_path, save_filename + "_gammac.npz")
        np.savez(filename, all_topic=all_topic, all_label=all_label, all_label_index=all_label_index)
    return all_topic, all_label, all_label_index


def softmax(x):
    values = np.exp(x - np.max(x, axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def rad(d):
    """
    rad the latitude and longitude
    :param d: latitude or longitude
    :return rad:
    """
    return d * math.pi / 180.0


def getDistance(lat1, lng1, lat2, lng2):
    """
    get the distance between two location using their latitude and longitude
    :param lat1:
    :param lng1:
    :param lat2:
    :param lng2:
    :return s:
    """
    EARTH_REDIUS = 6378.137
    radLat1 = rad(lat1)
    radLat2 = rad(lat2)
    a = radLat1 - radLat2
    b = rad(lng1) - rad(lng2)
    s = 2 * math.asin(
        math.sqrt(
            math.pow(math.sin(a / 2), 2)
            + math.cos(radLat1) * math.cos(radLat2) * math.pow(math.sin(b / 2), 2)
        )
    )
    s = s * EARTH_REDIUS
    return s


def get_semantic_information(cnt2category, data_root):
    import pickle

    with (Path(data_root) / "glove.twitter.27B.50d.pkl").open("rb") as source:
        word_vec = pickle.load(source)
    vectors, indices = [], {}
    for category in cnt2category.values():
        for word in category.lower().split():
            if word in word_vec and word not in indices:
                indices[word] = len(indices)
                vectors.append(word_vec[word])
    return vectors, indices, len(indices)


def _save_results(params_path, name, **arrays):
    directory = Path(params_path or ".")
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / f"{name}_results.npz",
        **{key: np.concatenate(values) for key, values in arrays.items()},
    )


@torch.no_grad()
def _evaluate_classification(
    loader, model, downstream, save_filename, params_path, *, legacy=False, return_ranks=False
):
    if downstream not in {"TUL", "POI"}:
        raise ValueError("downstream must be TUL or POI")
    model.eval()
    count = 0
    loss_sum = hit_sum = rr_sum = 0
    labels, predictions = [], []
    for batch in loader:
        target = batch.Y_location if downstream == "POI" else batch.X_users
        options = {} if legacy else dict(mode="downstream", downstream=downstream)
        if return_ranks and save_filename is None:
            options["return_ranks"] = True
        loss, pred = model(batch, **options)[:2]
        if pred.ndim == 1:
            ranks = pred
        else:
            matches = pred.eq(target[:, None])
            valid, first = matches.max(dim=1)
            ranks = (first + 1).float().masked_fill(~valid, torch.inf)
        if ranks.numel() != target.numel():
            raise ValueError("Expected one rank per target")
        # MPS cannot aggregate in float64. Only move the reduced rankings and
        # scalar loss, keeping the potentially large vocabulary scores on MPS.
        if ranks.device.type == "mps":
            ranks, loss = ranks.cpu(), loss.cpu()
        count += ranks.numel()
        loss_sum = loss_sum + loss.double() * ranks.numel()
        hit_sum = hit_sum + (ranks[:, None] <= torch.arange(1, 21, device=ranks.device)).sum(0)
        rr_sum = rr_sum + ranks.double().reciprocal().sum()
        if save_filename is not None:
            labels.append(target.cpu().numpy())
            predictions.append(pred[:, :20].cpu().numpy().copy())
    if not count:
        raise ValueError("Cannot evaluate an empty data loader")
    if save_filename is not None:
        key = "all_ground_truth_location" if legacy else "all_ground_truth_users"
        _save_results(params_path, save_filename, all_predicted_topK=predictions, **{key: labels})
    return (loss_sum.item() / count, hit_sum.cpu().numpy() / count, rr_sum.item() / count)


def get_s_baselines_total_loss_s_for_STCCR_DOWN(
    loader, model, downstream="POI", save_filename=None, params_path=None, *, return_ranks=False
):
    return _evaluate_classification(
        loader, model, downstream, save_filename, params_path, return_ranks=return_ranks
    )


def get_s_baselines_total_loss_s_for_STCCR_DEMO_DOWN(
    loader, model, downstream="POI", save_filename=None, params_path=None
):
    return _evaluate_classification(loader, model, downstream, save_filename, params_path)


def get_s_baselines_total_loss_s_for_STCCR_RNN(loader, model, save_filename=None, params_path=None):
    return _evaluate_classification(loader, model, "POI", save_filename, params_path, legacy=True)


@torch.no_grad()
def _evaluate_time(loader, model, save_filename, params_path, *, legacy=False, return_tensor=False,
                   return_nll=False):
    """Return minute MAE, per-event relative error, RMSE and mean supervised loss."""
    model.eval()
    targets, predictions = [], []
    count = 0
    totals = 0
    nll_sum = 0
    for batch in loader:
        if legacy:
            loss, mean = model(batch)
            truth = get_final(batch.Y_tau.cpu().numpy())
        else:
            kwargs = {"return_tensor": True} if return_tensor else {}
            if return_nll:
                kwargs["return_nll"] = True
            loss, mean, _, truth, *extra = model(
                batch, cont_conf=[0] * 4, downstream="TP", mode="test", queue=None, **kwargs
            )
            if return_nll:
                nll, = extra
                if nll.numel() != mean.numel():
                    raise ValueError("Expected one log density per interval")
                if nll.device.type == "mps":
                    nll = nll.cpu()
                nll_sum = nll_sum + nll.double().sum()
        if mean.device.type == "mps":
            mean, loss = mean.cpu(), loss.cpu()
        truth = torch.as_tensor(truth, device=mean.device).reshape(-1)
        mean = mean.reshape(-1)
        if truth.shape != mean.shape:
            raise ValueError("Expected one time prediction per target")
        error = (truth.double() - mean.double()).abs()
        count += error.numel()
        totals = totals + torch.stack(
            [
                error.sum(),
                # Official TP splits include positive sub-minute targets.
                # Keep the older one-minute floor for legacy evaluations.
                (error / truth.abs().clamp_min(0.01 if return_nll else 1.)).sum(),
                error.square().sum(),
                loss.double().mean() * error.numel(),
            ]
        )
        if save_filename is not None:
            targets.append(truth.cpu().numpy())
            predictions.append(mean.cpu().numpy())
    if not count:
        raise ValueError("Cannot evaluate an empty data loader")
    if save_filename is not None:
        _save_results(
            params_path, save_filename, ground_truth_Y_tau=targets, predicted_Y_tau=predictions
        )
    mae, mape, mse, loss = (totals / count).tolist()
    result = mae, mape, math.sqrt(mse), loss
    return (*result, (nll_sum / count).item()) if return_nll else result


def get_t_for_STCCR_TP(
    loader, model, save_filename=None, params_path=None, experiment_base_dir=None, use_nni=False
):
    return _evaluate_time(loader, model, None if use_nni else save_filename, params_path, legacy=True)


def get_t_for_STCCR_TP_adv(
    loader,
    model,
    save_filename=None,
    params_path=None,
    experiment_base_dir=None,
    use_nni=False,
    *,
    return_tensor=False,
    return_nll=False,
):
    return _evaluate_time(
        loader, model, None if use_nni else save_filename, params_path,
        return_tensor=return_tensor, return_nll=return_nll
    )


def get_final(a):
    """Strip right padding for legacy time models lacking explicit target lengths."""
    rows = []
    for row in a:
        indices = np.flatnonzero(row)
        if indices.size:
            rows.append(row[: indices[-1] + 1])
    return np.concatenate(rows) if rows else np.empty(0)
