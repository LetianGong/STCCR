"""Train or evaluate STCCR for next-location prediction and trajectory-user linking."""

from model.STCCR import STCCR, STCCR_ModelConfig
from preprocess.load_data_for_STCCR import collate_session_based, load_dataset_for_STCCR
from training import read_options, run


def main(argv=None):
    args, config, name, device, nni = read_options("STCCR_gow_nyc_TUL.conf", argv)
    data, model = config["Data"], config["Model"]
    loaded = load_dataset_for_STCCR(name, args.dataroot, data.getboolean("split_save"), device)
    if args.tul_session_only:
        if model["downstream"] != "TUL":
            raise ValueError("--tul-session-only requires a TUL configuration")
        for dataset in loaded[:3]:
            dataset.restrict_to_current_session()
    train = loaded[0]
    if args.paper:
        from paper_protocol import normalize_history
        normalize_history(loaded[:3])
    ints = (
        "loc_emb_size",
        "geohash_size",
        "category_size",
        "tim_emb_size",
        "user_emb_size",
        "hidden_size",
        "num_layers",
        "k",
    )
    floats = (
        "loc_noise_mean",
        "loc_noise_sigma",
        "tim_noise_mean",
        "tim_noise_sigma",
        "user_noise_mean",
        "user_noise_sigma",
        "tau",
        "pos_eps",
        "neg_eps",
        "dropout_rate_1",
        "dropout_rate_2",
        "momentum",
        "theta",
        "temperature",
        "dropout_spatial",
        "epsilon",
    )
    settings = STCCR_ModelConfig(
        paper_mode=args.paper,
        loc_size=train.venue_cnt,
        uid_size=train.user_cnt,
        tim_size=48,
        device=device,
        category_vector=loaded[-1],
        rnn_type=model["rnn_type"],
        downstream=model["downstream"],
        cluster_weight=model.getfloat("cluster_weight", 1.0),
        max_delta_mins=data.getint("max_delta_mins"),
        **{key: model.getint(key) for key in ints},
        **{key: model.getfloat(key) for key in floats},
    )
    return run(
        STCCR(settings),
        settings.downstream,
        loaded[:3],
        collate_session_based,
        args,
        config,
        name,
        device,
        nni,
    )


if __name__ == "__main__":
    main()
