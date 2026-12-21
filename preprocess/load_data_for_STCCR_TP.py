"""Time prediction data. Distance matrices and graphs are optional legacy outputs."""

from types import SimpleNamespace

import numpy as np
import torch

from preprocess.common import SessionDataset, SPLITS, archives, pad, spatial_features


def _build_graphs(
    loader,
    interval,
    venue_cnt,
    lng,
    lat,
    proximity_T,
    proximity_S,
    semantic_T,
    semantic_S,
    thetaSS,
    thetaTS_T,
    thetaTS_S,
):
    import dgl
    from scipy.sparse import csr_matrix
    from preprocess.utils import (
        construct_spatial_graph_according_to_distance,
        construct_temporal_graph,
        construct_TS_graph,
    )

    gts, gss = [], []
    tt, time_info, week_info, time2tid, _ = construct_temporal_graph(interval)
    if proximity_T:
        gts.append(tt)
    if proximity_S:
        ss, _ = construct_spatial_graph_according_to_distance(thetaSS, venue_cnt, lng, lat)
        gss.append(ss)
    if semantic_T or semantic_S:
        args = (
            venue_cnt,
            len(time_info),
            time2tid,
            loader["trainX_locations"],
            loader["trainX_local_weekdays"],
            loader["trainX_local_hours"],
            [np.asarray(row, dtype=np.int64) // interval for row in loader["trainX_local_mins"]],
        )
        if semantic_T:
            ts = construct_TS_graph(*args, theta=thetaTS_T)
            gts.append(dgl.add_self_loop(dgl.from_scipy(csr_matrix(ts @ ts.T))))
        if semantic_S:
            ts = construct_TS_graph(*args, theta=thetaTS_S)
            gss.append(dgl.add_self_loop(dgl.from_scipy(csr_matrix(ts.T @ ts))))
    return gts, gss, time_info, week_info


class SessionBasedSequenceDataset(SessionDataset):
    """Use observed local hours if present, with a gap-only fallback for old data."""

    def __init__(self, split, loader, device, user_cnt, venue_cnt):
        super().__init__(split, loader, device, user_cnt, venue_cnt)
        self.X_all_tim = None
        if split + "X_local_hours" in loader and split + "X_local_weekdays" in loader:
            hours = loader[split + "X_local_hours"]
            weekdays = loader[split + "X_local_weekdays"]
            if len(hours) != len(self) or len(weekdays) != len(self):
                raise ValueError(f"Inconsistent number of {split} time sequences")
            self.X_all_tim = []
            for i, n in enumerate(self.X_lengths):
                if min(len(hours[i]), len(weekdays[i])) < n:
                    raise ValueError(f"Missing observed time in {split} row {i}")
                self.X_all_tim.append(
                    np.asarray(hours[i][:n], dtype=np.int64) + 24 * (np.asarray(weekdays[i][:n]) >= 5)
                )


def load_data_for_STCCR_TP(
    name,
    data_root,
    save_split,
    time_interval_minutes,
    proximity_T=False,
    proximity_S=False,
    semantic_T=False,
    semantic_S=False,
    thetaSS=1,
    thetaTS_T=1,
    thetaTS_S=100,
    localGPU=False,
    *,
    load_distances=True
):
    if isinstance(localGPU, bool):
        localGPU = "cuda" if localGPU and torch.cuda.is_available() else "cpu"
    with archives(name, data_root, save_split) as (files, _):
        meta = files[-1]
        user_cnt, venue_cnt = int(meta["user_cnt"]), int(meta["venue_cnt"])
        datasets = [
            SessionBasedSequenceDataset(split, file, localGPU, user_cnt, venue_cnt)
            for split, file in zip(SPLITS, files)
        ]
        features = spatial_features(meta)
        lat, lng = (
            torch.as_tensor(meta[key], dtype=torch.float32) if key in meta else None
            for key in ("feature_lat_ori", "feature_lng_ori")
        )
        graphs = ([], [], None, None)
        if proximity_T or proximity_S or semantic_T or semantic_S:
            graphs = _build_graphs(
                files[0],
                time_interval_minutes,
                venue_cnt,
                lng,
                lat,
                proximity_T,
                proximity_S,
                semantic_T,
                semantic_S,
                thetaSS,
                thetaTS_T,
                thetaTS_S,
            )
        distance = meta.get("SS_distance") if load_distances else None
        gaussian = meta.get("SS_guassian_distance") if load_distances else None

    min_length = min(min(data.X_lengths) for data in datasets)
    max_length = max(max(data.X_lengths) for data in datasets)
    return (*datasets, *graphs, *features, lat, lng, distance, gaussian, None, min_length, max_length)


class session_Batch(SimpleNamespace):
    """TP batch. Sequence lengths stay on CPU for pack_padded_sequence."""


def collate_session_based(batch):
    dataset = batch[0][0]
    device = dataset.device
    ids = sorted((i for _, i in batch), key=dataset.X_lengths.__getitem__, reverse=True)
    return session_Batch(
        X_location=pad([dataset.X_locations[i] for i in ids], device, torch.long),
        X_all_tim=(
            pad([dataset.X_all_tim[i] for i in ids], device, torch.long)
            if dataset.X_all_tim is not None else None
        ),
        X_tau=pad([dataset.X_taus[i] for i in ids], device, torch.float32),
        Y_location=pad([dataset.Y_locations[i] for i in ids], device, torch.long),
        Y_tau=pad([dataset.Y_taus[i] for i in ids], device, torch.float32),
        X_user=torch.as_tensor(dataset.X_users[ids], dtype=torch.long, device=device),
        target_lengths=torch.tensor([dataset.target_lengths[i] for i in ids]),
        X_length=torch.tensor([dataset.X_lengths[i] for i in ids]),
    )
