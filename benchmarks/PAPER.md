# STCCR reproduction protocol

[STCCR, Sections 4–5 and Tables 1–4](https://arxiv.org/pdf/2407.15899#page=10) defines the targets. The runner checks the public files, uses the published splits and reports each trial. A complete comparison requires 45 training runs. The CPU pipeline checks below do not establish published accuracy.

## Verify the input

From the repository root, use a fresh environment with the requirements installed. The CPU checks used Python 3.13.5, PyTorch 2.9.1 and NumPy 2.1.3. The older archives have ragged pickled arrays. Only use a trusted release. The benchmark checks size and SHA-256 against [the manifest](release.json) before opening the training arrays.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m benchmarks.download --dataroot STCCR_data
python -m benchmarks.download --dataroot STCCR_data --verify-only
python -m benchmarks.paper --dataroot STCCR_data
```

The 12 verified files contain the following counts. The last two columns use train / validation / test order. Target counts include every supervised next event, including multiple positions in a session. TUL instead scores one user per sequence.

| Archive | Users | POIs | Sessions | Targets |
|---|---:|---:|---:|---:|
| gow_nyc | 2,333 | 7,690 | 22,197 / 8,142 / 9,626 | 44,717 / 14,473 / 14,832 |
| gow_tky | 3,583 | 46,278 | 35,333 / 12,791 / 15,232 | 76,262 / 25,938 / 26,716 |
| wee | 1,028 | 9,295 | 33,529 / 11,842 / 14,828 | 58,779 / 21,121 / 24,862 |

Totals match Table 1. We preserve the supplied memberships. The archive names encode a threshold of 50 for NYC and 30 days of history for WeePlace, while Section 5.1 describes thresholds of 10 and 120 days. Some histories exceed nominal durations. Rebuilding from raw data can change the population.

## Train and replay

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m benchmarks.paper --smoke --device cpu
python -m benchmarks.paper --smoke --device cpu --eval-only
```

This uses seed 42, 64 / 16 / 16 sessions, batch size 8 and one epoch per stage. All nine CPU pipelines ran on the release and reloaded their checkpoints. The smoke test uses the full training split to fit normalization statistics. No smoke score enters the paper comparison.

```sh
python -m benchmarks.paper --run --device cuda:0 --output-dir experiments/full
python -m benchmarks.paper --run --device cuda:0 --output-dir experiments/full --eval-only
```

After interruption, repeat the training command with `--resume`. Completed trials with matching settings and hashes are evaluated again. Any unfinished seed starts training from scratch. Keep the source revision fixed across attempts.

Use `--datasets gow_nyc --tasks TP` to run a single five-seed group. Use a separate output directory per concurrent job. The default batch size is 64, an implementation choice. Long Tokyo sequences can require substantial device memory. If changing `--batch-size`, record it and use it again on replay. A change affects the contrastive negatives. The runner keeps a separate checkpoint, resolved config, release manifest digest, weight digest and environment information per seed. Replay checks the stored protocol and weights. It does not guarantee identical floating-point results across devices or library versions.

The seeds are 11, 23, 47, 97 and 127. The paper gives the trial count but does not specify those seeds. Each CSV stores unscaled measurements per seed. `paper-five_seed.json` reports means, sample standard deviations and differences from Tables 2–3. The three classification metrics are converted to percentages. A higher Acc@5, Acc@20 or MRR is better. A lower MAE or RMSE in minutes is better. All five trials count, even when they miss the target.

## Model and evaluation choices

- The explicit `--paper` profile disables the retrieval head, rhythm residuals and post-training calibration. Each task trains its own encoders. Spatial inputs concatenate venue embeddings, projected geohash digits and released category features. Temporal inputs include weekday/weekend hours and log gaps standardized from training history. The first gap has no predecessor.
- Two bidirectional GRUs encode only the observed prefix for each POI and TP target. They never see its next event or future gaps. TUL includes the released history and never receives the user label as input, including in contrastive training. Historical visits can also occur in training. The release lacks an aligned friendship graph. The benchmark leaves social attention off. Direct POI and TP scripts accept `--social-edges` for a separately reported experiment with verified internal IDs.
- Section 5 and Table 4 give width 256, 512 prototypes, queue length 2,048, margin 0.09 and projection width 512. The spatial, temporal and cross-view losses sum as in Eq. 17. Validation uses fixed augmentation masks, a frozen queue and unchanged momentum weights. Adam uses 0.001 and patience 10. Pretraining runs up to 100 epochs. Fine-tuning restores the best validation contrastive weights and starts a fresh Adam optimizer for up to 100 epochs.
- The release configs supply three layers for classification and two for TP. Classification uses cross-entropy and selects on validation Hit@20 with MRR as tiebreaker. TP uses a two-component log-normal mixture. Its initial scale is half the training log-time standard deviation with smaller initial output weights to reduce saturation. The analytical mean uses the inverse standardization with training log-time standard deviation as multiplier and mean as shift. Point estimates are bounded by the configured within-session limit of 120 minutes. Selection and training use minute MAE.
- Section 5.3 names MAPE while Table 3 labels a column NLL(e-2). The code reports relative error as a ratio with a 0.01 minute denominator floor and negative log density in nats on the minute scale, including the Jacobian. The likelihood uses the full distribution and a 0.01 minute floor at zero. There is no automatic pass for this ambiguous column. The [published values and comparison code](paper.py) keep the table labels and computed quantities separate.

The [earlier experiments](README.md) use other data or model extensions. Their scores cannot establish a match to Tables 2–3.
