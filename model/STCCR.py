"""STCCR for location prediction and trajectory–user linking."""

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
                 epsilon=0.05, cluster_weight=1.0):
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
        self.rnn_type = config.rnn_type
        self.num_layers = config.num_layers
        self.emb_loc = nn.Embedding(self.loc_size, config.loc_emb_size)
        self.emb_tim = nn.Embedding(config.tim_size, config.tim_emb_size)
        self.emb_user = nn.Embedding(self.user_size, config.user_emb_size)

        # Fixed BERT features belong to the dataset, not to the checkpoint.
        # Accept either [venue, 768] or the original [venue, 1, 768].
        if config.category_vector is None:
            raise ValueError("category_vector must contain one feature vector per venue")
        categories = torch.as_tensor(config.category_vector, dtype=torch.float32).detach()
        if categories.ndim == 3 and categories.shape[1] == 1:
            categories = categories[:, 0]
        if categories.ndim != 2 or len(categories) < self.loc_size:
            raise ValueError("category_vector must have shape [venues, features]")
        self.register_buffer("category_vector", categories, persistent=False)
        self.category_dense = nn.Linear(categories.shape[1], config.category_size)
        self.geohash_dense = nn.Linear(12, config.geohash_size)

        self.rnn_input_size = config.loc_emb_size + config.geohash_size + config.category_size
        self.spatial_encoder = make_encoder(self.rnn_type, self.rnn_input_size,
                                            self.hidden_size, self.num_layers)
        self.temporal_encoder = make_encoder(self.rnn_type, config.tim_emb_size + 1,
                                             self.hidden_size, self.num_layers)
        self.bi = 2 if self.spatial_encoder.bidirectional else 1
        size = self.hidden_size * self.bi
        self.projection_head = nn.Sequential(
            nn.Linear(size, 2048), nn.BatchNorm1d(2048), nn.ReLU(inplace=True),
            nn.Linear(2048, self.hidden_size),
        )
        user_size = config.user_emb_size if self.downstream == "POI" else 0
        classes = self.loc_size if self.downstream == "POI" else self.user_size
        self.dense = nn.Linear(size * 2 + user_size, classes)
        self.init_contrastive(config, size, user_size, config.dropout_spatial)
        self.retrieval = RetrievalHead(self.user_size, self.loc_size, config.loc_emb_size, self.downstream)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # An adjustment chosen on another checkpoint is no longer applicable.
        self.history_prior = None
        self.history_weight = 0.0
        branch = prefix + "retrieval."
        if not any(key.startswith(branch) for key in state_dict):
            # Only migrate a completely absent branch. A partial modern
            # checkpoint must still fail strict loading.
            self.retrieval.reset_parameters()
            self.retrieval.state_dict(destination=state_dict, prefix=branch)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def project_spatial(self, features):
        return self.projection_head(features)

    def forward(self, batch, mode='test', cont_conf=None, downstream=None, queue=None,
                use_the_queue=False, return_ranks=False, skip_ranking=False, return_logits=False):
        if downstream is not None and downstream != self.downstream:
            raise ValueError("downstream must match the configured prediction head")
        loc = batch.X_all_loc
        predict_poi = self.downstream == "POI"
        counts = batch.target_lengths if predict_poi else [1] * len(loc)
        layout = TargetLayout(batch.X_lengths, counts, loc)

        category = self.category_dense(F.embedding(loc, self.category_vector))
        geohash = self.geohash_dense(batch.X_all_geohash)
        venues = self.emb_loc(loc)
        spatial_features = torch.cat([venues, geohash, category], dim=-1)
        # X_tau contains the observed gap ending at each input check-in.
        # The gap to the next (target) check-in must never enter the encoder.
        times = self.emb_tim(batch.X_all_tim)
        gaps = batch.X_tau[:, :loc.shape[1]].to(times)
        temporal_features = torch.cat((gaps.unsqueeze(-1), times), dim=-1)
        packed_space = layout.pack(spatial_features, self.spatial_encoder)
        packed_time = layout.pack(temporal_features, self.temporal_encoder)
        spatial = layout.encode(self.spatial_encoder, packed_space)
        temporal = layout.encode(self.temporal_encoder, packed_time)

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
        if predict_poi:
            last = venues[layout.rows, layout.steps]
            residual = self.retrieval.predict(loc, batch.X_users, layout, last)
        else:
            residual = self.retrieval.link(loc, layout.lengths.to(loc.device))
        logits = logits + residual
        if not self.training and self.history_prior is not None:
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
