"""Held-out contrastive objective for STCCR early stopping."""

import math

import torch


@torch.no_grad()
def validation_contrast(model, val_loader, task, queue):
    """Mean of Eq. 17 over sequences in batches with at least one negative.

    Keep the training queue fixed across validation batches. Only the spatial
    augmentation uses dropout, with the same masks on each validation pass.
    """
    device = next(model.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    # fork_rng below saves the CPU and selected CUDA streams only.
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    modes = [(layer, layer.training) for layer in model.modules()]
    # DataLoader can hold separate generators for shuffling and worker seeds.
    generators = {}
    for source in (val_loader, getattr(val_loader, "sampler", None)):
        generator = getattr(source, "generator", None)
        if isinstance(generator, torch.Generator):
            generators[generator] = generator.get_state()
    total, count = 0., 0
    with torch.random.fork_rng(devices=devices):
        try:
            torch.random.default_generator.manual_seed(0)
            if mps_state is not None:
                torch.mps.manual_seed(0)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(0)
            for generator in generators:
                generator.manual_seed(0)
            model.eval()
            # The contrastive path checks the root training flag. Keep all
            # recurrent layers, momentum encoders and batch norms in eval.
            model.training = True
            model.spatial_dropout.train()
            for batch in val_loader:
                size = len(batch.X_tau)
                if size < 2:
                    continue
                losses, _ = model(batch, mode="pretrain", downstream=task,
                                  cont_conf=[1, 1, 0, 1],
                                  queue=None if queue is None else queue.clone())
                total = total + (losses[0] + losses[1] + losses[3]) * size
                count += size
        finally:
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)
            for layer, training in modes:
                layer.training = training
            for generator, state in generators.items():
                generator.set_state(state)
    if not count:
        raise ValueError("Contrastive validation needs a batch with at least two sequences")
    score = float(total / count)
    if not math.isfinite(score):
        raise FloatingPointError("Non-finite validation contrastive loss")
    return score
