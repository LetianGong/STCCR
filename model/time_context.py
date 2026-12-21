"""Causal features for next-interval prediction."""

import math

import torch
from torch import nn


class RhythmResidual(nn.Module):
    """Predict an adjustment in log-time standard deviations from the observed prefix."""

    def __init__(self, config):
        super().__init__()
        self.history_log1p = config.history_log1p
        # With Xavier-initialized embeddings, large venue vocabularies can
        # make the location signal tiny compared with the user embedding.
        self.place_scale = min(4.0, max(1.0, math.sqrt(config.loc_num / config.uid_num)))
        width = config.decoder_input_size + config.loc_emb_size + 5 + 7
        self.context = nn.Sequential(nn.Linear(width, 64), nn.SiLU())
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def inputs(self, features, places, gaps, hours, layout, shift, scale):
        rows, steps = layout.rows, layout.steps
        # The first event has no preceding interval. Prefix reductions
        # exclude this sentinel and include every later gap, including zero.
        log_gaps = gaps if self.history_log1p else gaps.log1p()
        z = ((log_gaps - shift) / scale.clamp_min(0.5)).clamp(-4, 4)
        z[:, 0] = 0
        recent = z[rows, steps]
        count = steps.clamp_min(1)
        avg = z.cumsum(1)[rows, steps] / count
        var = z.square().cumsum(1)[rows, steps] / count - avg.square()
        std = var.clamp_min(1e-8).sqrt()
        pace = torch.stack((recent, avg, std, recent - avg, steps > 0), dim=-1)

        # Use the last observed local hour, with 24 added at weekends.
        if hours is None:
            clock = features.new_zeros((len(rows), 7))
        else:
            hour = hours[rows, steps]
            angle = hour.remainder(24).to(features) * (2 * math.pi / 24)
            phase = torch.stack((angle, 2 * angle, 3 * angle), dim=-1)
            clock = torch.cat((phase.sin(), phase.cos(), (hour >= 24)[:, None]), dim=-1)

        place = self.place_scale * places[rows, steps]
        return torch.cat((features, place, clock, pace), dim=-1)

    def adjustment(self, context):
        # Bound the adjustment before exponentiating on long-tailed data.
        return 2 * torch.tanh(self.output(self.context(context)) / 2)

    def forward(self, features, places, gaps, hours, layout, shift, scale):
        return self.adjustment(self.inputs(features, places, gaps, hours, layout, shift, scale))


@torch.no_grad()
def _examples(model, loader):
    """Cache frozen encodings on the host for the two small decoder fits."""
    parts = []
    for batch in loader:
        values = model(batch, mode="test", return_context=True)
        parts.append(tuple(x.detach().cpu() for x in values))
    return tuple(torch.cat(values) for values in zip(*parts))


def _errors(pred_log, target):
    # Use the same ceiling as the main decoder. Accumulate in double so a
    # very long interval cannot overflow the sum of squared minute errors.
    limit = math.log(torch.finfo(torch.float32).max) - 1
    error = (pred_log.clamp(max=limit).exp() - target).abs()
    return torch.stack((error.mean(), error.norm() / math.sqrt(error.numel()),
                        (error / target.clamp_min(1)).mean(),
                        (pred_log - target.clamp_min(0.01).log()).abs().mean()))


def fit_mixture_residual(model, train_loader, val_loader, steps=12):
    """Fit a rhythm head on frozen mixture features with validation early stopping.

    A mixture's long tail can improve log errors while hurting errors in minutes.
    Compare a log objective and a minute objective from the same initialization.
    Keep the frozen base unless a candidate improves without a validation tradeoff.
    """
    from copy import deepcopy

    if steps < 0:
        raise ValueError("rhythm_steps must be nonnegative")
    if not steps:
        return False
    model.eval()
    train = _examples(model, train_loader)
    val = _examples(model, val_loader)
    device = model.scale_init.device
    metric_device = torch.device("cpu") if device.type == "mps" else device
    head = model.rhythm

    def predict(x, base):
        return base.to(device) + model.scale_init * head.adjustment(x.to(device)).flatten()

    @torch.no_grad()
    def validate():
        values = [predict(x, base).cpu() for x, base in zip(val[0].split(4096), val[1].split(4096))]
        return _errors(torch.cat(values).double(), val[2].double())

    reference = validate()
    initial = deepcopy(head.state_dict())
    best, score, selected = initial, 1., None
    for objective in ("log", "minutes"):
        head.load_state_dict(initial)
        optimizer = torch.optim.Adam(head.parameters(), lr=0.003)
        for step in range(steps):
            for x, base, target in zip(*(a.split(4096) for a in train)):
                pred = predict(x, base).to(metric_device)
                errors = _errors(pred.double(), target.to(metric_device).double())
                if objective == "log":
                    loss = errors[3]
                else:
                    unit = model.shift_init.exp().clamp_min(1.).to(metric_device)
                    loss = (errors[0] + errors[1]) / unit + 0.1 * errors[2]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            metrics = validate()
            ratio = (metrics / reference.clamp_min(1e-12)).mean().item()
            if (metrics <= reference).all() and metrics[0] < reference[0] and ratio < score:
                best, score = deepcopy(head.state_dict()), ratio
                selected = f"{objective} epoch {step + 1}"
    head.load_state_dict(best)
    print(f"Validation selected {selected or 'base mixture'}", flush=True)
    return selected is not None
