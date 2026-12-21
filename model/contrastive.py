"""Shared STCCR sequence encoders and contrastive objectives (paper §4)."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

from model.geohash import GeohashBits


def make_encoder(kind, input_size, hidden_size, layers, dropout=0.0):
    if kind not in ("GRU", "LSTM", "BiGRU", "BiLSTM"):
        raise ValueError("rnn_type must be GRU, LSTM, BiGRU or BiLSTM")
    cell = nn.GRU if kind.endswith("GRU") else nn.LSTM
    return cell(input_size, hidden_size, num_layers=layers, batch_first=True,
                bidirectional=kind.startswith("Bi"), dropout=dropout if layers > 1 else 0.0)


class TargetLayout:
    """Index valid prediction positions in row-major order, including zero-valued events."""

    def __init__(self, lengths, counts, inputs):
        self.lengths = torch.as_tensor(lengths, device="cpu", dtype=torch.long)
        counts = torch.as_tensor(counts, device="cpu", dtype=torch.long)
        if (self.lengths.shape != (inputs.shape[0],) or counts.shape != self.lengths.shape
                or (counts < 1).any() or (counts > self.lengths).any()
                or (self.lengths > inputs.shape[1]).any()):
            raise ValueError("Expected one 1 <= target length <= history length per sequence")
        rows = torch.arange(len(counts)).repeat_interleave(counts)
        offsets = torch.arange(len(rows)) - (counts.cumsum(0) - counts)[rows]
        self.prefixes = (self.lengths - counts)[rows] + offsets + 1
        self.rows = rows.to(inputs.device)
        self.offsets = offsets.to(inputs.device)
        self.steps = (self.prefixes - 1).to(inputs.device)

    def pack(self, features, encoder):
        if encoder.bidirectional and len(self.rows) != len(self.lengths):
            return self._pack_prefixes(features, self.rows, self.prefixes)
        return pack_padded_sequence(features, self.lengths, batch_first=True, enforce_sorted=False)

    @staticmethod
    def _pack_prefixes(features, rows, prefixes):
        # A reverse RNN over a complete trajectory would see future check-ins.
        # Gather only valid prefix events, never a [targets, max_length, width] copy.
        columns = torch.arange(features.size(1), device=features.device)
        positions = rows[:, None] * features.size(1) + columns
        packed = pack_padded_sequence(positions, prefixes, batch_first=True, enforce_sorted=False)
        observed = features.flatten(0, 1).index_select(0, packed.data)
        return PackedSequence(observed, packed.batch_sizes,
                              packed.sorted_indices, packed.unsorted_indices)

    def groups(self, budget):
        """Consecutive independent prefixes. A single long prefix stays intact."""
        if budget < 1:
            raise ValueError("A positive prefix budget is required")
        first = used = 0
        for i, length in enumerate(self.prefixes.tolist()):
            if used and used + length > budget:
                yield slice(first, i)
                first, used = i, 0
            used += length
        yield slice(first, len(self.prefixes))

    def encode_bounded(self, features, encoder, groups):
        """Recompute GRU activations one group at a time in backward."""
        if not encoder.bidirectional:
            raise ValueError("Budgeted encoding requires a bidirectional encoder")

        def encode_group(x, rows, prefixes):
            return self.encode(encoder, self._pack_prefixes(x, rows, prefixes))

        outputs = []
        for group in groups:
            args = (features, self.rows[group], self.prefixes[group])
            if torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                outputs.append(checkpoint(encode_group, *args, use_reentrant=False))
            else:
                outputs.append(encode_group(*args))
        return torch.cat(outputs, dim=0)

    def encode(self, encoder, packed):
        sequence, state = encoder(packed)
        if encoder.bidirectional:
            hidden = state[0] if isinstance(state, tuple) else state
            return torch.cat((hidden[-2], hidden[-1]), dim=-1)
        padded, _ = pad_packed_sequence(sequence, batch_first=True)
        return padded[self.rows, self.steps]


@torch.no_grad()
def balanced_assignments(logits, epsilon, iterations=3):
    """Single-process Sinkhorn in log space, with one probability row per sample."""
    # Row and column marginals are uniform. Log normalization avoids explicitly
    # exponentiating similarities divided by a potentially very small epsilon.
    log_q = logits.float() / epsilon
    for _ in range(iterations):
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True)
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return log_q.exp()


def reweighted_loss(anchors, augmented, assignments, temperature):
    """Eqs. 5–6. Weight only negatives assigned to a different spatial topic."""
    with torch.no_grad():
        cluster = assignments.argmax(dim=1)
        different = cluster[:, None] != cluster[None, :]
        count = different.sum(dim=1, keepdim=True).clamp_min(1)
        q = F.normalize(assignments, dim=1)
        distances = 1 - q @ q.T
        mean = (distances * different).sum(dim=1, keepdim=True) / count
        squared = (distances - mean).square()
        variance = (squared * different).sum(dim=1, keepdim=True) / count
        weights = torch.exp(-0.5 * squared / variance.clamp_min(1e-12)) * different
        # M_n = 2 |S| / sum(w). Rows without eligible negatives contribute zero.
        weights *= 2 * count / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)

    positives = (anchors * augmented).sum(dim=1, keepdim=True) / temperature
    negatives = (anchors @ anchors.T) / temperature + weights.log()
    logits = torch.cat((positives, negatives), dim=1)
    return (torch.logsumexp(logits, dim=1) - positives[:, 0]).mean()


def angular_loss(online, momentum, temperature, margin):
    """Eq. 11. The online representation is the anchor and keys are stop-gradient."""
    similarities = F.normalize(online.float()) @ F.normalize(momentum.detach().float()).T
    if margin:
        # Only positives receive the angular margin. acos has a singular
        # derivative at ±1, which is common immediately after copying the EMA.
        positive = similarities.diagonal().clone().clamp(-1 + 1e-7, 1 - 1e-7)
        adjusted = (positive.acos() + margin).cos()
        similarities.diagonal().copy_(adjusted)
    labels = torch.arange(len(online), device=online.device)
    return F.cross_entropy(similarities / temperature, labels)


def cross_view_loss(spatial, temporal, log_temperature):
    """Eqs. 14–16. Both directions share one score matrix and a learned temperature."""
    temperature = log_temperature.clamp(min=math.log(0.01), max=math.log(100)).exp()
    logits = (F.normalize(spatial.float()) @ F.normalize(temporal.float()).T) / temperature
    labels = torch.arange(len(spatial), device=spatial.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


class MultiPrototypes(nn.Module):
    def __init__(self, output_dim, nmb_prototypes):
        super().__init__()
        for i, k in enumerate(nmb_prototypes):
            self.add_module("prototypes" + str(i), nn.Linear(output_dim, k, bias=False))

    def forward(self, x):
        return [head(x) for head in self.children()]


class ContrastiveModel(nn.Module):
    """Common contrastive path. Subclasses provide the task-specific projection head."""

    prefix_budget = 0

    def encode_views(self, layout, space, time, spatial_encoder, contrast):
        # Only split the independent supervised prefixes. A contrastive batch
        # must keep its original negatives and update the queue exactly once.
        if self.prefix_budget and not contrast and int(layout.prefixes.sum()) > self.prefix_budget:
            groups = list(layout.groups(self.prefix_budget))
            spatial = layout.encode_bounded(space, spatial_encoder, groups)
            temporal = layout.encode_bounded(time, self.temporal_encoder, groups)
            return spatial, temporal, None
        packed_space = layout.pack(space, spatial_encoder)
        packed_time = layout.pack(time, self.temporal_encoder)
        return (layout.encode(spatial_encoder, packed_space),
                layout.encode(self.temporal_encoder, packed_time), packed_time)

    def user_features(self, embedding, ids):
        if self.social is None:
            return embedding(ids)
        return self.social(embedding.weight, ids)

    def init_venue_features(self, config, count):
        # Fixed BERT features belong to the dataset, not to the checkpoint.
        # Accept either [venue, 768] or the original [venue, 1, 768].
        if config.category_vector is None:
            raise ValueError("category_vector must contain one feature vector per venue")
        categories = torch.as_tensor(config.category_vector, dtype=torch.float32).detach()
        if categories.ndim == 3 and categories.shape[1] == 1:
            categories = categories[:, 0]
        if categories.ndim != 2 or len(categories) < count:
            raise ValueError("category_vector must have shape [venues, features]")
        self.register_buffer("category_vector", categories, persistent=False)
        self.category_dense = nn.Linear(categories.shape[1], config.category_size)
        self.geohash_dense = nn.Linear(12, config.geohash_size)
        return config.loc_emb_size + config.geohash_size + config.category_size

    def enable_bit_geohash(self):
        """Replace the scalar projection before fitting an experimental paper model."""
        if not self.paper_mode:
            raise ValueError("Bit geohashes require the publication model")
        original = self.geohash_dense
        if isinstance(original, GeohashBits):
            return
        # Keep subsequent sampling, dropout and shared weight initialization paired.
        with torch.random.fork_rng(devices=[]):
            self.geohash_dense = GeohashBits(original.out_features).to(original.weight)

    def venue_features(self, loc, embeddings, geohashes):
        category = self.category_dense(F.embedding(loc, self.category_vector))
        geohash = self.geohash_dense(geohashes)
        channels = [embeddings, geohash, category]
        if isinstance(self.geohash_dense, GeohashBits):
            # Match channel RMS for this event alone. Using batch statistics
            # here could leak later visits into preceding prediction positions.
            channels = [F.normalize(x, dim=-1, eps=1e-6) * math.sqrt(x.shape[-1])
                        for x in channels]
        return torch.cat(channels, dim=-1)

    def init_contrastive(self, config, feature_size, user_size, dropout):
        self.social = None
        self.momentum = config.momentum
        self.theta = config.theta
        self.temperature = config.temperature
        self.epsilon = config.epsilon
        self.cluster_weight = config.cluster_weight
        self.k = config.k
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        if not all(math.isfinite(x) and x > 0 for x in (self.temperature, self.epsilon)):
            raise ValueError("temperature and epsilon must be finite and positive")
        if not math.isfinite(self.cluster_weight) or self.cluster_weight < 0:
            raise ValueError("cluster_weight must be finite and nonnegative")
        self.sinkhorn_iterations = 3
        self.spatial_dropout = nn.Dropout(dropout)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(self.temperature)))
        self.s2st_projection = nn.Linear(feature_size, feature_size)
        self.t2st_projection = nn.Linear(feature_size + user_size, feature_size)
        if isinstance(self.k, (tuple, list)):
            self.prototypes = MultiPrototypes(self.hidden_size, self.k)
        elif self.k > 0:
            self.prototypes = nn.Linear(self.hidden_size, self.k, bias=False)
        else:
            self.prototypes = None
        self.apply(self._init_weight)
        self.temporal_encoder_momentum = deepcopy(self.temporal_encoder).requires_grad_(False)
        self.temporal_encoder_momentum.eval()

    @staticmethod
    def _init_weight(module):
        if isinstance(module, nn.Embedding):
            nn.init.xavier_normal_(module.weight)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)

    def train(self, mode=True):
        super().train(mode)
        self.temporal_encoder_momentum.eval()
        return self

    @torch.no_grad()
    def update_momentum(self):
        """Apply Eq. 8 once, after a successful optimizer step."""
        if self.training:
            for key, online in zip(self.temporal_encoder_momentum.parameters(),
                                   self.temporal_encoder.parameters()):
                key.lerp_(online, 1 - self.momentum)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Legacy GRU checkpoints contain unused modules. Drop only those keys,
        # keeping strict validation of the actual encoders and prediction heads.
        key = prefix + "log_temperature"
        if key not in state_dict:
            state_dict[key] = self.log_temperature.detach().clone()
            for name in list(state_dict):
                if name.startswith(prefix) and name[len(prefix):].startswith(self.legacy_unused):
                    del state_dict[name]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def spatial_adv(self, inputs):
        embeddings = F.normalize(self.project_spatial(torch.cat(inputs, dim=0)), dim=1)
        if self.prototypes is None:
            return embeddings
        return embeddings, self.prototypes(embeddings)

    def spatial_loss(self, spatial, queue, use_the_queue):
        if self.prototypes is None:
            raise ValueError("Spatial contrast requires positive k")
        embeddings, scores = self.spatial_adv([spatial, self.spatial_dropout(spatial)])
        anchor, augmented = embeddings.chunk(2)
        heads = (list(self.prototypes.children()) if isinstance(self.prototypes, MultiPrototypes)
                 else [self.prototypes])
        if not isinstance(scores, list):
            scores = [scores]
        if queue is not None and (queue.ndim != 3 or queue.shape[0] != 2
                                  or queue.shape[-1] != self.hidden_size):
            raise ValueError("queue must have shape [2, capacity, hidden_size]")

        losses = []
        for head, logits in zip(heads, scores):
            views = logits.chunk(2)
            assignments = []
            with torch.no_grad():
                for i, view in enumerate(views):
                    if queue is not None and queue.shape[1]:
                        history = queue[i]
                        if not use_the_queue:
                            history = history[history.ne(0).any(dim=1)]
                        view = torch.cat([view, head(history)], dim=0)
                    q = balanced_assignments(view, self.epsilon, self.sinkhorn_iterations)
                    assignments.append(q[:len(spatial)])
            # Swap targets for the two views (Eqs. 3–4).
            consistency = sum(
                -(q * F.log_softmax(other.float() / self.temperature, dim=1)).sum(dim=1).mean()
                for q, other in zip(assignments, reversed(views))
            )
            reweighted = reweighted_loss(anchor, augmented, assignments[0], self.temperature)
            losses.append(self.cluster_weight * consistency + reweighted)

        if queue is not None and queue.shape[1]:
            with torch.no_grad():
                size = min(queue.shape[1], len(spatial))
                queue[:, size:] = queue[:, :-size].clone()
                queue[:, :size] = embeddings.detach().view(2, len(spatial), -1)[:, :size]
        return torch.stack(losses).mean()

    def contrast(self, flags, spatial, temporal, users, packed_time, layout, queue, use_the_queue):
        # Keep index 2 for the legacy user flag. The paper has three losses.
        losses = [0, 0, 0, 0]
        if not self.training:
            return losses
        if flags[0]:
            losses[0] = self.spatial_loss(spatial, queue, use_the_queue)
        if flags[1]:
            with torch.no_grad():
                keys = layout.encode(self.temporal_encoder_momentum, packed_time)
            losses[1] = angular_loss(temporal, keys, self.temperature, self.theta)
        if flags[3]:
            time_view = temporal if users is None else torch.cat([users, temporal], dim=1)
            losses[3] = cross_view_loss(self.s2st_projection(spatial),
                                        self.t2st_projection(time_view), self.log_temperature)
        return losses
