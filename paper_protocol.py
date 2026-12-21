"""STCCR §§4–5. Keep the publication profile separate from later extensions."""
import numpy as np
import torch

from preprocess.load_data_for_STCCR import collate_session_based


def configure(config, time_prediction):
    """Apply settings before explicit CLI run-length and batch-size overrides."""
    training = config["Training"]
    training.update(dict(learning_rate="0.001", max_epochs="100", pretrain_epochs="100",
                         patience="10", batch_size="64", use_nni="0"))
    contrast = training if time_prediction else config["Model"]
    contrast.update(dict(k="512", queue_length="2048", theta="0.09", epsilon="0.05",
                         temperature="0.1", momentum="0.95", adv="1",
                         self_weight_s="0.05", self_weight_t="0.05", self_weight_st="0.05",
                         epoch_queue_starts="0", cluster_weight="1.0"))
    encoder = config["Encoder"] if time_prediction else config["Model"]
    encoder.update(dict(loc_emb_size="256", hidden_size="256", tim_emb_size="256",
                        rnn_type="BiGRU", category_size="128", geohash_size="128"))
    if time_prediction:
        encoder["uid_emb_size"] = "256"
        config["DecoderT"]["decoder_name"] = "LogNormMix"
    else:
        encoder["user_emb_size"] = "256"


def normalize_history(datasets):
    """Fit log-gap statistics on training histories. Position zero has no previous visit."""
    observed = np.concatenate([row[1:] for row in datasets[0].X_taus])
    if observed.size:
        logs = np.log(np.maximum(observed.astype(np.float64), 0.01))
        mean = logs.mean()
        std = logs.std(ddof=1) if len(logs) > 1 else 0.
        scale = std if std > 1e-6 else 1.
    else:
        mean, scale = 0., 1.
    for dataset in datasets:
        for row in dataset.X_taus:
            row[0] = 0.
            row[1:] = (np.log(np.maximum(row[1:], 0.01)) - mean) / scale
    return float(mean), float(scale)


def collate_time(rows):
    """Use exactly the same observed venue, time, geohash and category inputs for TP."""
    batch = collate_session_based(rows)
    batch.X_user = batch.X_users
    batch.X_location = batch.X_all_loc
    batch.X_length = torch.as_tensor(batch.X_lengths, dtype=torch.long)
    batch.target_lengths = torch.as_tensor(batch.target_lengths, dtype=torch.long)
    return batch
