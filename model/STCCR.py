"""STCCR for location prediction and trajectory–user linking."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.contrastive import ContrastiveModel, TargetLayout, make_encoder
from model.ranking import RetrievalHead
from model.utils import DotDict


class STCCR_ModelConfig(DotDict):
    def __init__(self, loc_size=None, tim_size=48, uid_size=None, geohash_size=None,
                 category_size=None, tim_emb_size=None, loc_emb_size=None,
                 hidden_size=None, user_emb_size=None, device=None,
                 loc_noise_mean=None, loc_noise_sigma=None, tim_noise_mean=None, tim_noise_sigma=None,
                 user_noise_mean=None, user_noise_sigma=None, tau=None,
                 pos_eps=None, neg_eps=None, dropout_rate_1=None, dropout_rate_2=None,
                 category_vector=None, rnn_type='GRU', num_layers=3, k=8, momentum=0.95,
                 temperature=0.1, theta=0.18, n_components=4, hypernet_hidden_sizes=None,
                 max_delta_mins=1440, downstream='POI', dropout_spatial=0.3,
                 epsilon=0.05, cluster_weight=1.0, paper_mode=False):
        # Retain the legacy configuration fields for existing training scripts.
        super().__init__({k: v for k, v in locals().items() if k not in ('self', '__class__')})
        self.decoder_input_size = user_emb_size + hidden_size * 2


@torch.no_grad()
def target_ranks(logits, labels):
    """Exact 1-based ranks without sorting the vocabulary. Lower IDs win ties."""
    target = logits.gather(1, labels[:, None])
    ids = torch.arange(logits.shape[1], device=logits.device)
    better = (logits > target) | ((logits == target) & (ids < labels[:, None]))
    return better.sum(dim=1) + 1


class STCCR(ContrastiveModel):
    legacy_unused = ("para0", "para1", "para2", "para3", "projection.")

    def __init__(self, config):
        super().__init__()
        config = DotDict(config)
        self.history_prior = None
        self.history_weight = 0.0
        self.downstream = config.downstream
        if self.downstream not in ("POI", "TUL"):
            raise ValueError("downstream must be POI or TUL")
        self.loc_size = config.loc_size
        self.user_size = config.uid_size
        self.hidden_size = config.hidden_size
        self.paper_mode = config.paper_mode
        self.rnn_type = "BiGRU" if self.paper_mode else config.rnn_type
        self.num_layers = config.num_layers
        self.emb_loc = nn.Embedding(self.loc_size, config.loc_emb_size)
        self.emb_tim = nn.Embedding(48 if self.paper_mode else config.tim_size, config.tim_emb_size)
        self.emb_user = nn.Embedding(self.user_size, config.user_emb_size)

        self.rnn_input_size = self.init_venue_features(config, self.loc_size)
        self.spatial_encoder = make_encoder(self.rnn_type, self.rnn_input_size,
                                            self.hidden_size, self.num_layers)
        self.temporal_encoder = make_encoder(self.rnn_type, config.tim_emb_size + 1,
                                             self.hidden_size, self.num_layers)
        self.bi = 2 if self.spatial_encoder.bidirectional else 1
        size = self.hidden_size * self.bi
        width = 512 if self.paper_mode else 2048
        self.projection_head = nn.Sequential(
            nn.Linear(size, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Linear(width, self.hidden_size),
        )
        user_size = config.user_emb_size if self.downstream == "POI" else 0
        classes = self.loc_size if self.downstream == "POI" else self.user_size
        self.dense = nn.Linear(size * 2 + user_size, classes)
        self.tul_pool = None
        self.init_contrastive(config, size, user_size, config.dropout_spatial)
        if not self.paper_mode:
            self.retrieval = RetrievalHead(self.user_size, self.loc_size, config.loc_emb_size, self.downstream)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # An adjustment chosen on another checkpoint is no longer applicable.
        self.history_prior = None
        self.history_weight = 0.0
        branch = prefix + "retrieval."
        if not self.paper_mode and not any(key.startswith(branch) for key in state_dict):
            # Only migrate a completely absent branch. A partial modern
            # checkpoint must still fail strict loading.
            self.retrieval.reset_parameters()
            self.retrieval.state_dict(destination=state_dict, prefix=branch)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def project_spatial(self, features):
        return self.projection_head(features)

    def enable_tul_pool(self):
        """Add a linear readout of observed venue frequencies to the TUL head."""
        if not self.paper_mode or self.downstream != "TUL":
            raise ValueError("The pooled venue readout requires the publication TUL encoder")
        if self.tul_pool is None:
            # Keep both variants on the same pretraining and shuffle RNG stream.
            with torch.random.fork_rng(devices=[]):
                layer = nn.Linear(self.emb_loc.embedding_dim, self.user_size, bias=False)
                nn.init.xavier_uniform_(layer.weight)
                self.tul_pool = layer.to(self.dense.weight)

    @staticmethod
    def pooled_venues(venues, lengths):
        # Venue 0 is a real place. Only the valid length determines padding.
        step = torch.arange(venues.shape[1], device=venues.device)
        mask = step < lengths.to(venues.device)[:, None]
        pooled = (venues * mask.unsqueeze(-1)).sum(1)
        # Normalizing the sum gives the direction of the visit-weighted mean.
        return F.normalize(pooled, dim=-1, eps=1e-6) * math.sqrt(pooled.shape[-1])

    def forward(self, batch, mode='test', cont_conf=None, downstream=None, queue=None,
                use_the_queue=False, return_ranks=False, skip_ranking=False, return_logits=False):
        if downstream is not None and downstream != self.downstream:
            raise ValueError("downstream must match the configured prediction head")
        loc = batch.X_all_loc
        predict_poi = self.downstream == "POI"
        # Task-free pretraining has one anchor per observed sequence (§3.2).
        per_target = predict_poi and not (self.paper_mode and mode == "pretrain")
        counts = batch.target_lengths if per_target else [1] * len(loc)
        layout = TargetLayout(batch.X_lengths, counts, loc)

        venues = self.emb_loc(loc)
        spatial_features = self.venue_features(loc, venues, batch.X_all_geohash)
        # X_tau contains the observed gap ending at each input check-in.
        # The gap to the next (target) check-in must never enter the encoder.
        times = self.emb_tim(batch.X_all_tim)
        gaps = batch.X_tau[:, :loc.shape[1]].to(times)
        temporal_features = torch.cat((gaps.unsqueeze(-1), times), dim=-1)
        spatial, temporal, packed_time = self.encode_views(
            layout, spatial_features, temporal_features, self.spatial_encoder,
            contrast=mode == "pretrain" or (mode == "train" and cont_conf is not None and any(cont_conf)),
        )

        features = [spatial, temporal]
        users = None
        if predict_poi:
            users = self.user_features(self.emb_user, batch.X_users)[layout.rows]
            features.append(users)
        if mode == 'pretrain':
            flags = [1, 1, 0, 1] if cont_conf is None else cont_conf
            return self.contrast(flags, spatial, temporal, users, packed_time, layout,
                                 queue, use_the_queue), queue
        # TUL never receives the label user ID as input, even for contrast.
        logits = self.dense(torch.cat(features, dim=1))
        if self.tul_pool is not None:
            logits = logits + self.tul_pool(self.pooled_venues(venues, layout.lengths))
        if not self.paper_mode:
            if predict_poi:
                last = venues[layout.rows, layout.steps]
                residual = self.retrieval.predict(loc, batch.X_users, layout, last)
            else:
                residual = self.retrieval.link(loc, layout.lengths.to(loc.device))
            logits = logits + residual
        if not self.paper_mode and not self.training and self.history_prior is not None:
            logits = logits + self.history_weight * self.history_prior(batch)
        labels = batch.Y_location if predict_poi else batch.X_users
        loss = F.cross_entropy(logits, labels)
        if return_logits:
            prediction = logits
        elif skip_ranking:
            prediction = None
        elif return_ranks:
            prediction = target_ranks(logits, labels)
        else:
            prediction = torch.argsort(logits, dim=1, descending=True, stable=True)

        if mode == 'train' and cont_conf is not None and any(cont_conf):
            losses = self.contrast(cont_conf, spatial, temporal, users, packed_time, layout,
                                   queue, use_the_queue)
            return loss, prediction, losses, queue
        return loss, prediction, queue
