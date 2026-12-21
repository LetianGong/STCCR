# STCCR

Implementation of [Spatial-Temporal Cross-View Contrastive Pre-training for Check-in Sequence Representation Learning](https://arxiv.org/abs/2407.15899). The three tasks are next-location prediction (POI), trajectory–user linking (TUL) and time prediction (TP).

## Quick start

Use Python 3.10+ in a virtual environment. Install a suitable PyTorch build for the target device. The standard path runs on CPU or CUDA without DGL or NNI.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train_STCCR.py --config config/STCCR_wee_POI.conf --dataroot ./STCCR_data/
python train_STCCR.py --config config/STCCR_wee_TUL.conf --dataroot ./STCCR_data/
python train_STCCR_TP.py --config config/STCCR_wee_TP.conf --dataroot ./STCCR_data/
```

Start with the matching configuration under `config/` for `wee`, `gow_nyc` or `gow_tky`. Use `--device cpu`, `--device cuda:0`, `--seed 42`, `--batch-size 32`, `--epochs 2` or `--output-dir DIR` to override settings. Choose a separate output directory for each experiment.

The default runs joint supervised and contrastive training. To run two stages, add `--pretrain-epochs 20` for contrastive-only pretraining followed by supervised fine-tuning with a fresh optimizer. Best weights are selected by validation Hit@20 with MRR as the tiebreaker for classification and validation MAE for TP. The final evaluation restores those weights. Use `--mode eval` with matching data, config and output directory to repeat it, or supply `--checkpoint FILE` explicitly.

## Data

Original dataset mirrors from the authors are [OneDrive](https://lyrics5816-my.sharepoint.com/:f:/g/personal/9732_officehao_vip/ErMkz7RQpDhArpOsYaAicp0BT0BR-rSPshM91zOITEsclg?e=UXkccW), [Google Drive](https://drive.google.com/drive/folders/1SMmpyCuL3tnmpHfEW-dIKODT_U5uY93g?usp=drive_link) and [Baidu](https://pan.baidu.com/s/1DPsIBfU-J9aPY0VkR-86wg) (code `gce2`). Availability may vary. Point `--dataroot` directly at the NPZ directory. Split archives have `train_`, `val_`, `test_` and `category_` prefixes. Only load trusted archives because ragged arrays use Python pickle. Install pandas for historical archives with pandas timestamps.

### Rebuild from [Stanford SNAP Gowalla](https://snap.stanford.edu/data/loc-Gowalla.html)

```sh
python prepare_data/prepare_data.py --config prepare_data/prepare_config/prepare_gow_nyc.conf \
  --gowalla ./loc-gowalla_totalCheckins.txt.gz --friendships ./loc-gowalla_edges.txt.gz --dataroot ./data
python train_STCCR.py --config config/STCCR_gow_nyc_POI.conf --dataroot ./data/new_datasets \
  --social-edges ./data/new_datasets/social_edges_www_GOW_NYC_120H10800M1440d120s50P10U.npy
python train_STCCR.py --config config/STCCR_gow_nyc_TUL.conf --dataroot ./data/new_datasets \
  --tul-session-only --calibrate
python train_STCCR_TP.py --config config/STCCR_gow_nyc_TP.conf --dataroot ./data/new_datasets
```

Replace `nyc` with `tky` for Tokyo and use the edge filename printed during preparation. Friendships are optional. The raw SNAP records lack category descriptions, so this path gives each venue a zero feature. The city boxes are approximate. [Benchmark results](benchmarks/README.md) report reconstructed sample counts separately from the original paper.

### Rebuild from TSV

Without `--gowalla`, use `raw_gowalla/` or `raw_weeplaces/` under the data root. Supply tab-separated files without headers.

| File | Columns in order |
|---|---|
| raw_POIs.txt | venue ID, latitude, longitude, category text, country |
| raw_Checkins.txt | user ID, venue ID, UTC timestamp, time zone offset in minutes |
| optional --friendships | two raw user IDs |

The default category features are one-hot. To enable the paper's final-layer BERT CLS representation, install `transformers` and `safetensors`, then pass `--bert-model PATH_OR_MODEL_ID`. Use a compatible BERT tokenizer and model with safetensors weights. The loader also accepts precomputed category matrices. Category encodings must match across training and evaluation.

Preprocessing follows the session layout of [CACSR](https://github.com/LetianGong/CACSR/tree/6f1940aae61b4cf684b4e721b92b4e2c12111665/prepare_data). Venue filtering and user eligibility use the whole corpus. Each eligible user is split by complete sessions near 60/20/20 in chronological order. History is limited by the configuration. New archives use actual input lengths. The loader also handles legacy lengths including the held-out event. A session with n events yields n−1 POI or TP targets. The encoder sees observed locations and elapsed intervals only, including valid zeros. TUL predicts one user per trajectory. Its normal history includes earlier sessions, potentially including training visits. Use `--tul-session-only` in both training and evaluation for the stricter current-session task.

## Model and extensions

- Spatial topics use geohashes, category features, balanced prototype assignments, swapped consistency and reweighted negatives. A two-view queue belongs to the current training run.
- Temporal contrast uses a momentum encoder and an angular margin. Cross-view contrast is bidirectional with learned temperature. Momentum updates occur after optimizer steps. Bidirectional RNNs operate on observed prefixes.
- Optional `--social-edges FILE.npy` adds one graph attention layer to user embeddings in POI and TP. Supply the same internal-ID edge array of shape `[2, E]` on reload. Edges are symmetrized and deduplicated with one self-loop per user. TUL rejects this flag to protect the unknown identity.
- TP supports `--decoder LogNormMix` and the legacy `--decoder MAE`. Training uses absolute error in standardized log time. Evaluation reports minutes for MAE/RMSE and a ratio for MAPE with a one-minute denominator floor.
- Optional `--calibrate` fits an extra prediction adjustment after checkpoint selection. It uses observed training locations and validation MRR for ranking, or a validation-only MAE multiplier for TP. Use the same flag and splits when reloading. This extension is outside the paper. Compare both modes because improvements in ranking or MAE may come with higher cross-entropy, RMSE or MAPE.

Legacy GRU weights require matching dimensions and input features. Use the MAE head for old TP weights. Changes to input alignment and contrastive learning affect predictions. The previous implementation remains available at [7a20042](https://github.com/LetianGong/STCCR/tree/7a200422169d456a2faa8f6a1876e484255319f4).
