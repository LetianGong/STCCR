# Pooled venue readout for TUL

This optional extension tests whether the linear TUL classifier benefits from a direct summary of repeated visits in addition to the two BiGRU endpoints. The [publication profile](PAPER.md) remains unchanged unless the flag is set. All measurements here are uncalibrated validation results. The small network and short schedule preclude a comparison with Table 2.

## Model

For a trajectory of observed length L, sum its L learned venue vectors. Normalize this vector to length √d, where d is the venue embedding width, with a norm floor of 10⁻⁶. This preserves the direction of the frequency-weighted mean and keeps its scale consistent across different trajectory lengths. The length mask includes venue ID zero and omits padding.

A bias-free linear map from d features to all candidate users contributes to the existing logits. This is equivalent to adding the summary to the input of a single linear classifier. It adds d × user count weights. The cross-entropy loss updates both the new weights and shared venue embeddings. Only the two original spatial and temporal encoders participate in contrastive pretraining. The classifier receives no user label, candidate shortlist, historical lookup table or validation frequencies.

## Reproduction

Run from the repository root with the [verified archives](PAPER.md#verify-the-input). The commands below use the compact CPU protocol from the [spatial ablation](PAPER.md#paired-tul-validation-on-all-three-releases). Each pair shares its seed, initial encoder weights, pretraining, trajectory selection, shuffle order and training schedule. Both models use binary geohashes and event-wise channel normalization. Only the second model adds pooling. Each CSV stores six rows of unscaled validation scores.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for dataset in gow_nyc gow_tky wee; do
  python -m benchmarks.spatial_validation --dataset "$dataset" --compare-pool \
    --csv "experiments/pool/$dataset.csv"
  python -m benchmarks.spatial_validation --dataset "$dataset" --compare-pool \
    --tul-session-only --csv "experiments/pool/$dataset-current.csv"
done
```

The next commands use the full-width encoders, the original histories, and the publication runner. The smoke commands check the pipeline on small splits. Use the same flags for replay. The final command is the separate five-seed training protocol and has not been verified to completion.

```sh
python -m benchmarks.paper --smoke --tasks TUL --bit-geohash --tul-pool --device cpu
python -m benchmarks.paper --smoke --tasks TUL --bit-geohash --tul-pool --device cpu --eval-only
python -m benchmarks.paper --run --tasks TUL --bit-geohash --tul-pool --device cuda:0
```

With CPU smoke runs, the training, validation and test split metrics in all three releases matched after checkpoint reload. These smoke runs use only 64 / 16 / 16 sessions per release. They exercise the training and replay paths separately from the compact ablation. Direct training also accepts `--tul-pool` with `--paper` and a TUL configuration. Repeat the same flags when evaluating. Older classifiers keep their original behavior with pooling off.

## Results

Values are means ± sample standard deviations over seeds 11, 23 and 47. Arrows compare the existing binary geohash model with the same model plus pooling. Each dataset name links to the per-seed records. The first table uses the released histories, which can include earlier training visits. The validation measurement uses the final supervised epoch. All ablations use the same one-layer, width-32 encoders, one pretraining epoch and four supervised epochs.

The controls in the first table come from the previously recorded [binary geohash trials](PAPER.md#paired-tul-validation-on-all-three-releases) under the same protocol. The comparison command runs both variants from scratch. For the stricter current-session experiments both models were trained again.

| Released histories | Acc@5 (%) | Acc@20 (%) | MRR (%) | Cross-entropy |
|---|---:|---:|---:|---:|
| [NYC, 256 users](tul_pool/gow_nyc.csv) | 66.48 ± 0.45 → 94.05 ± 0.92 | 81.36 ± 1.75 → 98.14 ± 0.35 | 59.75 ± 0.86 → 90.16 ± 0.58 | 2.794 ± 0.065 → 1.441 ± 0.059 |
| [Tokyo, 96 users](tul_pool/gow_tky.csv) | 58.93 ± 0.44 → 81.76 ± 0.92 | 74.12 ± 2.90 → 92.45 ± 0.60 | 48.06 ± 1.06 → 78.54 ± 0.81 | 3.098 ± 0.071 → 1.836 ± 0.033 |
| [WeePlace, 23 users](tul_pool/wee.csv) | 85.81 ± 1.16 → 96.45 ± 0.56 | 99.14 ± 0.37 → 99.57 ± 0.37 | 82.54 ± 2.49 → 95.51 ± 0.29 | 1.187 ± 0.045 → 0.442 ± 0.019 |

For a stricter comparison, remove prior sessions from both training and validation before computing gap statistics on the training split. The current-session experiment includes the input check-ins of each session and excludes the held-out last venue. All candidates are scored in both protocols. Only the sampled users occur as labels in these two tables.

| Current sessions | Acc@5 (%) | Acc@20 (%) | MRR (%) | Cross-entropy |
|---|---:|---:|---:|---:|
| [NYC, 256 users](tul_pool/gow_nyc-current.csv) | 40.23 ± 0.63 → 47.42 ± 1.02 | 56.93 ± 0.11 → 59.24 ± 0.67 | 32.34 ± 0.58 → 43.03 ± 0.76 | 4.320 ± 0.019 → 3.739 ± 0.014 |
| [Tokyo, 96 users](tul_pool/gow_tky-current.csv) | 35.63 ± 2.72 → 49.76 ± 1.84 | 59.98 ± 0.83 → 67.43 ± 0.92 | 23.96 ± 3.19 → 44.44 ± 1.08 | 4.182 ± 0.050 → 3.628 ± 0.010 |
| [WeePlace, 23 users](tul_pool/wee-current.csv) | 79.35 ± 1.12 → 88.71 ± 0.85 | 98.17 ± 0.37 → 98.28 ± 0.19 | 73.44 ± 1.16 → 82.12 ± 0.54 | 2.212 ± 0.065 → 1.296 ± 0.021 |

All 18 sampled pairs improved Acc@5, MRR and cross-entropy. Acc@20 improved for 15 pairs and tied for three WeePlace pairs. With only 23 sampled users, WeePlace Acc@20 nearly saturates. Two additional metrics on its current-session cohort fell slightly. Mean Hit@10 went from 91.72% to 91.61% and Hit@15 from 94.41% to 94.19%. The CSVs retain every recorded cutoff.

## Current sessions across all users

Repeat the current-session comparison with `--all-users` to remove the sampled-label restriction. Every validation user also appears in training. These experiments keep the compact widths, short schedule and original session splits. They evaluate identification among known users. Their inputs and training budget differ from the publication protocol.

```sh
for dataset in gow_nyc gow_tky wee; do
  python -m benchmarks.spatial_validation --dataset "$dataset" --compare-pool \
    --tul-session-only --all-users --csv "experiments/pool/$dataset-all-current.csv"
done
```

| Release | Train / validation sessions | Acc@5 (%) | Acc@20 (%) | MRR (%) | Cross-entropy |
|---|---:|---:|---:|---:|---:|
| [NYC, 2,333 users](tul_pool/gow_nyc-all-current.csv) | 22,197 / 8,142 | 39.44 ± 0.36 → 41.46 ± 0.19 | 47.78 ± 0.09 → 49.79 ± 0.10 | 35.32 ± 0.07 → 36.82 ± 0.02 | 4.785 ± 0.006 → 4.662 ± 0.012 |
| [Tokyo, 3,583 users](tul_pool/gow_tky-all-current.csv) | 35,333 / 12,791 | 47.30 ± 0.23 → 50.36 ± 0.04 | 55.51 ± 0.32 → 58.11 ± 0.05 | 42.35 ± 0.14 → 45.00 ± 0.04 | 4.383 ± 0.021 → 4.214 ± 0.010 |
| [WeePlace, 1,028 users](tul_pool/wee-all-current.csv) | 33,529 / 11,842 | 69.17 ± 0.13 → 70.70 ± 0.18 | 77.37 ± 0.19 → 78.52 ± 0.31 | 62.57 ± 0.07 → 63.64 ± 0.16 | 2.523 ± 0.008 → 2.471 ± 0.009 |

In all nine full-user pairs, MRR and every recorded Hit@k increased, and cross-entropy decreased. The Acc@5 gains are smaller than those in the sampled cohorts. In particular, the WeePlace gain fell from 9.35 to 1.53 percentage points when expanding to all users, calculated before rounding. The validation results measure only TUL. They do not establish improvements on location or time prediction.

## Held-out TUL test

We fixed the paired models and the training schedule before this check. Both classifiers use the binary geohash extension. Arrows show the change on adding the pooled venue readout. This experiment uses the released test sessions and seed 97, separate from the validation seeds. Every candidate user is represented in each city's test set. Both variants use only the current session, exclude the last venue, and omit calibration. The time-gap transform uses the training split. Neither variant selects a checkpoint or tunes on the test scores.

Run with the same single-thread CPU environment and pinned data as above. Each command runs two models and exports two rows of fractional scores.

```sh
for dataset in gow_nyc gow_tky wee; do
  python -m benchmarks.tul_heldout --dataset "$dataset" --dataroot STCCR_data \
    --csv "experiments/pool/heldout-$dataset.csv"
done
```

| Release | Test sessions | Acc@5 (%) | Acc@20 (%) | MRR (%) | Cross-entropy |
|---|---:|---:|---:|---:|---:|
| [NYC](tul_pool/heldout-gow_nyc.csv) | 9,626 | 35.37 → 36.86 | 43.39 → 45.30 | 31.40 → 32.51 | 5.088 → 5.036 |
| [Tokyo](tul_pool/heldout-gow_tky.csv) | 15,232 | 43.96 → 46.13 | 52.55 → 54.40 | 39.06 → 40.89 | 4.635 → 4.550 |
| [WeePlace](tul_pool/heldout-wee.csv) | 14,828 | 64.36 → 65.15 | 73.85 → 74.70 | 57.82 → 58.29 | 2.819 → 2.803 |

Every recorded test cutoff improved in these pairs. A single test seed gives no estimate of run-to-run variation. The reduced model, restricted histories and five total epochs differ from the publication protocol. The three displayed ranking scores are below Table 2 on every dataset. No paper-level performance claim follows from the paired improvement.
