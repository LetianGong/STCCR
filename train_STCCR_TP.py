"""Train or evaluate STCCR for next-time prediction."""

from model.STCCR_TP import STCCR_TP, STCCR_TP_ModelConfig
from preprocess.load_data_for_STCCR_TP import collate_session_based, load_data_for_STCCR_TP
from training import read_options, run


def main(argv=None):
    args, config, name, device, nni = read_options("STCCR_gow_nyc_TP.conf", argv, time_prediction=True)
    training, encoder, decoder = config["Training"], config["Encoder"], config["DecoderT"]
    interval = encoder.getint("time_interval_minutes")
    split = config["Data"].getboolean("split_save")
    collate = collate_session_based
    categories = None
    if args.paper:
        from paper_protocol import collate_time, normalize_history
        from preprocess.load_data_for_STCCR import load_dataset_for_STCCR
        loaded = load_dataset_for_STCCR(name, args.dataroot, split, device)
        datasets, categories, collate = loaded[:3], loaded[-1], collate_time
        normalize_history(datasets)
    else:
        datasets = load_data_for_STCCR_TP(
            name, args.dataroot, split, interval, localGPU=device, load_distances=False
        )[:3]
    train = datasets[0]
    mean, std = train.get_tau_log_mean_std_Y()
    user_size = encoder.getint("uid_emb_size")
    settings = STCCR_TP_ModelConfig(
        paper_mode=args.paper,
        # The released targets are within-session intervals. Longer gaps
        # start a new session and can still occur in the observed history.
        max_delta_mins=config["Data"].getfloat("min_session_mins" if args.paper else "max_delta_mins"),
        category_vector=categories,
        category_size=encoder.getint("category_size", 128),
        geohash_size=encoder.getint("geohash_size", 128),
        loc_num=train.venue_cnt,
        loc_emb_size=encoder.getint("loc_emb_size"),
        uid_size=train.user_cnt,
        user_emb_size=user_size,
        uid_num=train.user_cnt,
        uid_emb_size=user_size,
        time_interval_minutes=interval,
        tim_emb_size=encoder.getint("tim_emb_size"),
        hidden_size=encoder.getint("hidden_size"),
        rnn_type=encoder["rnn_type"],
        num_layers=encoder.getint("num_of_rnn_layers"),
        dropout=encoder.getfloat("dropout"),
        decoder_name=decoder["decoder_name"],
        overprediction_weight=decoder.getfloat("overprediction_weight", None),
        n_components=decoder.getint("n_components"),
        shift_init=mean,
        scale_init=std,
        crops_for_assign=[0, 1],
        nmb_crops=[2],
        world_size=1,
        temperature=training.getfloat("temperature"),
        epsilon=training.getfloat("epsilon"),
        theta=training.getfloat("theta"),
        momentum=training.getfloat("momentum", 0.95),
        k=training.getint("k", 8),
        cluster_weight=training.getfloat("cluster_weight", 1.0),
    )
    return run(
        STCCR_TP(settings), "TP", datasets, collate, args, config, name, device, nni
    )


if __name__ == "__main__":
    main()
