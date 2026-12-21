"""Optional downstream calibration, separate from the STCCR paper objectives.

Run after selecting/loading the model. These statistics are intentionally
non-persistent and are re-fitted from the training and validation splits.
"""

import math
from collections import Counter

import torch
from torch import nn

from model.STCCR import target_ranks


def valid_positions(batch):
    loc = batch.X_all_loc
    lengths = torch.as_tensor(batch.X_lengths, device=loc.device)
    mask = torch.arange(loc.shape[1], device=loc.device)[None, :] < lengths[:, None]
    return mask.nonzero(as_tuple=True)


class HistoryPrior(nn.Module):
    """Sparse counts of observed training locations by user.

    Add-smoothed probabilities are proportional to
    (count[user, venue] + alpha) / (visits[user] + alpha * num_venues).
    Store only nonzero log-count adjustments and one normalizer per user.
    """

    def __init__(self, train_loader, num_users, num_venues, task, alpha=0.25):
        super().__init__()
        self.task = task
        self.columns = num_venues if task == "POI" else num_users
        counts = Counter()
        for batch in train_loader:
            rows, steps = valid_positions(batch)
            user = batch.X_users[rows]
            venue = batch.X_all_loc[rows, steps]
            keys = user * num_venues + venue if task == "POI" else venue * num_users + user
            counts.update(keys.tolist())
        if not counts:
            raise ValueError("Calibration requires observed training check-ins")
        keys = torch.tensor(sorted(counts))
        values = torch.tensor([counts[key] for key in keys.tolist()], dtype=torch.float32)
        self.register_buffer("keys", keys, persistent=False)
        self.register_buffer("adjustments", torch.log1p(values / alpha), persistent=False)
        if task == "TUL":
            totals = torch.zeros(num_users).index_add_(0, keys % num_users, values)
            norm = torch.log1p(totals / (alpha * num_venues))
            self.register_buffer("normalizer", norm, persistent=False)

    def _lookup(self, rows):
        columns = torch.arange(self.columns, device=rows.device)
        queries = rows[:, None] * self.columns + columns
        idx = torch.searchsorted(self.keys, queries).clamp_max_(len(self.keys) - 1)
        return self.adjustments[idx].masked_fill_(self.keys[idx] != queries, 0.)

    def forward(self, batch):
        # Bound temporary lookup matrices independently of the trajectory length.
        chunk = max(1, 1_000_000 // self.columns)
        if self.task == "POI":
            # All candidates share the user's log-normalizer.
            scores = torch.cat([self._lookup(ids) for ids in batch.X_users.split(chunk)])
            repeats = torch.as_tensor(batch.target_lengths, device=scores.device)
            return scores.repeat_interleave(repeats, dim=0)

        # TUL inference uses only the trajectory, never batch.X_users.
        rows, steps = valid_positions(batch)
        locations = batch.X_all_loc[rows, steps]
        lengths = torch.as_tensor(batch.X_lengths, device=rows.device)
        scores = -lengths[:, None] * self.normalizer
        for ids, owner in zip(locations.split(chunk), rows.split(chunk)):
            scores.index_add_(0, owner, self._lookup(ids))
        return scores


@torch.no_grad()
def calibrate(model, train_loader, val_loader):
    """Fit a prediction adjustment using train/validation only. Leave model in eval mode."""
    model.eval()
    if model.downstream == "TP":
        # The weighted median of target / prediction minimizes
        # sum_i |target_i - scale * prediction_i| over a global multiplier.
        model.time_scale = 1.0
        ratios, weights = [], []
        for batch in val_loader:
            _, mean, _, truth = model(batch, mode="test", return_tensor=True)
            pred = mean.flatten().cpu().double().clamp_min(1e-8)
            ratios.append(truth.cpu().double() / pred)
            weights.append(pred)
        if not weights:
            raise ValueError("Calibration requires a nonempty validation split")
        ratio, order = torch.cat(ratios).sort()
        cumulative = torch.cat(weights)[order].cumsum(0)
        i = torch.searchsorted(cumulative, cumulative[-1] / 2)
        scale = ratio[i].item()
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("Invalid validation time scale")
        scale = max(1e-8, scale)
        model.time_scale = scale
        return {"time_scale": scale}

    model.history_prior = None
    model.history_weight = 0.0
    prior = HistoryPrior(train_loader, model.user_size, model.loc_size, model.downstream)
    device = model.emb_loc.weight.device
    prior.to(device)
    candidates = (0., 0.125, 0.25, 0.5, 1., 2.)
    rr = torch.zeros(len(candidates), device=device)
    total = 0
    for batch in val_loader:
        _, logits, _ = model(batch, mode="test", return_logits=True)
        labels = batch.Y_location if model.downstream == "POI" else batch.X_users
        scores = prior(batch)
        for i, strength in enumerate(candidates):
            rr[i] += target_ranks(logits + strength * scores, labels).float().reciprocal().sum()
        total += len(labels)
    if not total:
        raise ValueError("Calibration requires a nonempty validation split")
    model.history_weight = candidates[rr.argmax().item()]
    if model.history_weight:
        model.history_prior = prior.eval()
    return {"history_weight": model.history_weight, "validation_mrr": (rr / total).tolist()}
