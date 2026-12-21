"""STCCR time prediction with a causal history and optional log-normal mixture."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.contrastive import ContrastiveModel, TargetLayout, make_encoder
from model.utils import DotDict, Hypernet
from model.time_context import RhythmResidual


class STCCR_TP_ModelConfig(DotDict):
    def __init__(self, loc_num=None, loc_emb_size=None, uid_size=None, user_emb_size=None,
                 time_interval_minutes=10, tim_emb_size=None, uid_num=None,
                 uid_emb_size=None, hidden_size=None, rnn_type='GRU', num_layers=1,
                 dropout=0.0, n_components=4, shift_init=0.0, scale_init=1.0, min_clip=-5.0,
                 max_clip=3.0, hypernet_hidden_sizes=None, category_size=2, geohash_size=2,
                 k=8, crops_for_assign=(0, 1), nmb_crops=2, world_size=1, temperature=0.1,
                 epsilon=0.05, theta=0.18, momentum=0.95, decoder_name="MAE", cluster_weight=1.0,
                 history_log1p=False, overprediction_weight=None):
        super().__init__({k: v for k, v in locals().items() if k not in ('self', '__class__')})
        self.tim_num = 7 * 24 * 60 // time_interval_minutes
        self.uid_num = uid_num if uid_num is not None else uid_size
        self.uid_emb_size = uid_emb_size if uid_emb_size is not None else user_emb_size
        self.decoder_input_size = self.uid_emb_size + hidden_size


class STCCR_TP(ContrastiveModel):
    # Preserve the names of the two encoders that actually produced TP predictions.
    legacy_unused = ("emb_tim.", "spatial_encoder.", "temporal_encoder.", "projection.",
                     "dense_s.", "dense_t.", "dense_st.", "dense.")

    def __init__(self, config):
        super().__init__()
        self.downstream = "TP"
        self.time_scale = 1.0
        self.hidden_size = config.hidden_size
        self.rnn_type = config.rnn_type
        self.num_layers = config.num_layers
        self.decoder_name = config.decoder_name
        self.n_components = config.n_components
        self.overprediction_weight = config.overprediction_weight
        if self.overprediction_weight is None:
            self.overprediction_weight = 0.25 if self.decoder_name == "MAE" else 0.0
        if not math.isfinite(self.overprediction_weight) or self.overprediction_weight < 0:
            raise ValueError("overprediction_weight must be finite and nonnegative")
        self.min_clip = config.min_clip
        self.max_clip = config.max_clip
        shift = torch.as_tensor(config.shift_init, dtype=torch.float32).detach().reshape(())
        scale = torch.as_tensor(config.scale_init, dtype=torch.float32).detach().reshape(())
        if not torch.isfinite(shift) or not torch.isfinite(scale) or scale < 0:
            raise ValueError("Training log-time statistics must be finite, with nonnegative scale")
        self.register_buffer("shift_init", shift, persistent=False)
        self.register_buffer("scale_init", torch.where(scale > 0, scale, torch.ones_like(scale)),
                             persistent=False)

        self.emb_loc = nn.Embedding(config.loc_num, config.loc_emb_size)
        self.emb_uid = nn.Embedding(config.uid_num, config.uid_emb_size)
        self.rnn = make_encoder(config.rnn_type, config.loc_emb_size, self.hidden_size,
                                self.num_layers, config.dropout)
        self.rnn_tau = make_encoder(config.rnn_type, 1, self.hidden_size,
                                    self.num_layers, config.dropout)
        self.bi = 2 if self.rnn.bidirectional else 1
        size = self.hidden_size * self.bi
        self.linear0 = nn.Linear(size * 2, self.hidden_size)
        width = config.decoder_input_size
        if self.decoder_name == "LogNormMix":
            if self.n_components < 1:
                raise ValueError("LogNormMix requires at least one mixture component")
            self.hypernet = Hypernet(config, hidden_sizes=config.hypernet_hidden_sizes,
                                     param_sizes=[self.n_components] * 3)
        elif self.decoder_name == "MAE":
            self.linear1 = nn.Linear(width, max(1, width // 4))
            self.linear2 = nn.Linear(max(1, width // 4), max(1, width // 16))
            self.linear3 = nn.Linear(max(1, width // 16), 1)
        else:
            raise ValueError("decoder_name must be MAE or LogNormMix")

        self.projection_head1 = nn.Linear(size, 2048)
        self.projection_head2 = nn.BatchNorm1d(2048)
        self.projection_head3 = nn.ReLU(inplace=True)
        self.projection_head4 = nn.Linear(2048, self.hidden_size)
        self.init_contrastive(config, size, config.uid_emb_size, config.dropout)
        # Adding the branch must not change the original dropout or shuffle sequence.
        with torch.random.fork_rng(devices=[]):
            self.rhythm = RhythmResidual(config)

    @property
    def temporal_encoder(self):
        return self.rnn_tau

    def project_spatial(self, features):
        features = self.projection_head2(self.projection_head1(features))
        return self.projection_head4(self.projection_head3(features))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self.time_scale = 1.0
        if prefix + "log_temperature" not in state_dict:
            if self.decoder_name != "MAE":
                raise ValueError("Legacy TP checkpoints used the MAE head. Set decoder_name=MAE.")
            # The original hypernet was initialized but never used. Its
            # momentum branch had no EMA update, so restart it from rnn_tau.
            for name in list(state_dict):
                if name.startswith(prefix + "hypernet."):
                    del state_dict[name]
                if name.startswith(prefix + "rnn_tau."):
                    suffix = name[len(prefix + "rnn_tau."):]
                    state_dict[prefix + "temporal_encoder_momentum." + suffix] = state_dict[name]
        # Old checkpoints have no rhythm branch. An all-zero final
        # projection exactly preserves their predictions until fine-tuning.
        # A partially missing branch is still an error under strict loading.
        if not any(name.startswith(prefix + "rhythm.") for name in state_dict):
            for name, value in self.rhythm.state_dict().items():
                if name.startswith("output."):
                    value = torch.zeros_like(value)
                state_dict[prefix + "rhythm." + name] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def predict_log_time(self, features):
        if self.decoder_name == "MAE":
            hidden = self.linear1(features).sigmoid()
            z = self.linear3(self.linear2(hidden).sigmoid())
            return self.scale_init * z + self.shift_init

        # Eqs. 19–20. Take log E[time] analytically to avoid noisy samples
        # and overflow in exp(mu + variance/2) for individual components.
        logits, means, log_scales = self.hypernet(features)
        log_weights = F.log_softmax(logits, dim=1)
        scales = log_scales.clamp(self.min_clip, self.max_clip).exp() * self.scale_init
        log_means = means * self.scale_init + self.shift_init + 0.5 * scales.square()
        return torch.logsumexp(log_weights + log_means, dim=1, keepdim=True)

    def forward(self, input, cont_conf=None, downstream='TP', mode='train', queue=None,
                use_the_queue=False, return_tensor=False, return_context=False):
        if downstream != "TP":
            raise ValueError("STCCR_TP only supports TP")
        loc = input.X_location
        layout = TargetLayout(input.X_length, input.target_lengths, loc)
        places = self.emb_loc(loc)
        packed_space = layout.pack(places, self.rnn)
        gaps = input.X_tau[:, :loc.shape[1]].to(self.emb_loc.weight)
        packed_time = layout.pack(gaps.unsqueeze(-1), self.rnn_tau)
        spatial = layout.encode(self.rnn, packed_space)
        temporal = layout.encode(self.rnn_tau, packed_time)
        users = self.user_features(self.emb_uid, input.X_user)[layout.rows]
        if mode == 'pretrain':
            flags = [1, 1, 0, 1] if cont_conf is None else cont_conf
            return self.contrast(flags, spatial, temporal, users, packed_time, layout,
                                 queue, use_the_queue), queue
        fused = self.linear0(torch.cat((spatial, temporal), dim=-1))
        features = torch.cat((fused, users), dim=-1)
        context = self.rhythm.inputs(features, places, gaps, getattr(input, "X_all_tim", None),
                                     layout, self.shift_init, self.scale_init)
        log_time = self.predict_log_time(features)
        truth = input.Y_tau[layout.rows, layout.offsets]
        if return_context:
            return context, log_time.flatten(), truth
        log_time = log_time + self.scale_init * self.rhythm.adjustment(context)

        if not self.training and self.time_scale != 1.0:
            log_time = log_time + math.log(self.time_scale)
        # MAE in standardized log-time space (§5.3). Keep genuine zero gaps.
        target_log = truth.clamp_min(1e-2).log().unsqueeze(-1)
        loss = F.l1_loss(log_time, target_log) / self.scale_init
        if self.training and mode == "train" and self.overprediction_weight:
            # Large overestimates of short intervals dominate relative error.
            # Penalize the positive log ratio without dividing by a tiny target.
            excess = F.relu(log_time - target_log)
            loss = loss + self.overprediction_weight * excess.square().mean() / self.scale_init
        mean = log_time.clamp(max=math.log(torch.finfo(log_time.dtype).max) - 1).exp()
        truth = truth.detach() if return_tensor else truth.detach().cpu().numpy()
        if mode == 'train' and cont_conf is not None and any(cont_conf):
            losses = self.contrast(cont_conf, spatial, temporal, users, packed_time, layout,
                                   queue, use_the_queue)
            return loss, mean, losses, queue, truth
        return loss, mean, queue, truth
