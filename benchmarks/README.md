# STCCR on Foursquare TSMC2014

This is an exploratory, paired CPU benchmark on two city subsets. It tests the three STCCR task heads and an optional downstream calibration procedure. The paper uses different datasets and training settings.

## Results

Each entry gives the test mean ± sample standard deviation over seeds 11, 23 and 47. Higher mean reciprocal rank (MRR) and top-k accuracy are better. Lower mean absolute error (MAE) and root mean squared error (RMSE), in minutes, are better.

| City | Task | Metric | Original | Updated | Updated with calibration |
|---|---|---|---:|---:|---:|
| NYC | POI | MRR | 0.27991 ± 0.01331 | 0.27362 ± 0.00250 | 0.30189 ± 0.00560 |
| NYC | TUL | MRR | 0.87494 ± 0.00491 | 0.86212 ± 0.01577 | 0.91479 ± 0.00449 |
| NYC | TP | MAE | 267.62 ± 2.75 | 267.65 ± 2.25 | 257.19 ± 0.82 |
| Tokyo | POI | MRR | 0.33327 ± 0.01192 | 0.32686 ± 0.00557 | 0.34671 ± 0.00608 |
| Tokyo | TUL | MRR | 0.83645 ± 0.00466 | 0.81889 ± 0.01196 | 0.88797 ± 0.00212 |
| Tokyo | TP | MAE | 194.09 ± 0.69 | 194.57 ± 0.33 | 193.53 ± 0.55 |

The uncalibrated update lost MRR in both cities and slightly increased time errors. We explored calibration after seeing this fixed comparison. The calibrated version improved the means of all six primary metrics over the original. The 0.56-minute change in Tokyo MAE is small compared with the variation between runs. An independent evaluation on fresh data is needed to establish generalization. Calibration was tested only on the updated model, so the gains cannot be attributed to the contrastive objectives alone.

| City | Task | Metric | Original | Updated | Updated with calibration |
|---|---|---|---:|---:|---:|
| NYC | POI | Acc@1 / Acc@20 | .13853 / .74892 | .13258 / .74405 | .14827 / .84524 |
| NYC | TUL | Acc@1 / Acc@20 | .83734 / .97342 | .81652 / .96830 | .89145 / .98047 |
| NYC | TP | RMSE | 455.08 | 457.28 | 425.70 |
| Tokyo | POI | Acc@1 / Acc@20 | .18038 / .76708 | .18090 / .74948 | .18841 / .84317 |
| Tokyo | TUL | Acc@1 / Acc@20 | .79185 / .94712 | .76570 / .94862 | .85426 / .96842 |
| Tokyo | TP | RMSE | 382.28 | 383.14 | 379.99 |

The original and updated models took a combined 275.20 and 85.10 seconds respectively for their 18 training runs each on one CPU thread (3.23× speedup, PyTorch 2.9.1). This timing covers batch construction, forward/backward passes, and optimization. It excludes data preparation, validation, calibration and testing. The original sorts the full class vocabulary during training, while the update skips unused ranking work.

## Reproduction

Use a trusted checkout of the original code. The benchmark imports Python source from that directory and removes its forced CUDA transfers in memory. Start in the repository root with the two raw files `dataset_TSMC2014_NYC.txt` and `dataset_TSMC2014_TKY.txt` under `dataset_tsmc2014/`.

```sh
mkdir -p ../stccr-original
git archive 7a200422169d456a2faa8f6a1876e484255319f4 model | tar -x -C ../stccr-original
python -m benchmarks.compare_stccr --data ./dataset_tsmc2014 --baseline ../stccr-original > paired.jsonl
python -m benchmarks.compare_stccr --data ./dataset_tsmc2014 --baseline ../stccr-original --calibrated-only > calibrated.jsonl
```

Each line contains one seed, split sizes, checkpoint epoch, test metrics and training time. Calibrated runs also include the selected adjustment. The benchmark retrains the updated models with the same seeds before calibrating.

### Data and task definitions

1. Sort each city by UTC, split the visits chronologically at 70% and 85%, and keep tied timestamps together. Choose the 64 most active training users and their 1,024 most frequent training venues. Use one additional ID for unknown locations. These restrictions favor active users and known places.
2. Within each split and user, take five observed check-ins and one target with stride five. A target may become the first observation of the next window within the same split. No visit crosses a split boundary. Use weekday/weekend hours, 12 normalized geohash digits, one-hot category IDs padded to 768 dimensions, and log(1 + elapsed minutes) for history gaps. No external language model is required.
3. POI evaluates only known target venues. TUL uses the observed sequence to predict the user. TP evaluates gaps from 1 to 1,440 minutes. The original classifier normally consumes the target interval. We pass the last observed gap in its place to keep the comparison causal. The original TP adapter accounts for its internal length subtraction and missing initial zero gap, and supplies a constant terminal venue sentinel. Both versions receive the same observed events.

| City | Task | Train | Validation | Test |
|---|---|---:|---:|---:|
| NYC | POI | 5,237 | 599 | 616 |
| NYC | TUL | 7,331 | 943 | 1,041 |
| NYC | TP | 5,348 | 676 | 747 |
| Tokyo | POI | 8,365 | 1,307 | 1,288 |
| Tokyo | TUL | 11,005 | 1,811 | 1,784 |
| Tokyo | TP | 8,912 | 1,510 | 1,470 |

### Training and selection

Use two GRU layers of width 32, eight prototypes, queue length 256, batch size 128, Adam with AMSGrad at 0.003 and five joint-training epochs. Apply weights 0.85 to the supervised task and 0.05 to each auxiliary objective. Both versions start with the same shared weights and sample order. The new momentum encoder starts from the active temporal encoder. TP uses the original-compatible MAE head in both versions. Select checkpoints by validation MRR or validation MAE.

The optional `--calibrate` behavior of the training scripts is a separate extension. Its classification prior counts observed training locations by user, with additive smoothing 0.25. POI adds the log conditional venue probability to the classifier scores. TUL sums the observed trajectory's log probabilities under each candidate user without using the true user ID for scoring. Validation MRR selects the multiplier from 0, 0.125, 0.25, 0.5, 1 and 2. For TP the multiplier is the weighted median of validation target/prediction ratios, weighted by predicted minutes, which minimizes absolute error. The test split is excluded from fitting both adjustments.

### Data attribution

Dingqi Yang, Daqing Zhang, Vincent W. Zheng, and Zhiyong Yu. “Modeling User Activity Preference by Leveraging User Spatial Temporal Characteristics in LBSNs.” *IEEE Transactions on Systems, Man, and Cybernetics: Systems*, 45(1), 129–142, 2015.

## Additional check on raw Gowalla

These are separate end-to-end checks using the [SNAP check-ins](https://snap.stanford.edu/data/loc-Gowalla.html). Use the preparation commands in the [README](../README.md) with the two Gowalla preparation configs. For each of the six training configs use `--device cpu --seed 42 --epochs 2 --batch-size 32`, then evaluate that checkpoint again with `--mode eval --calibrate`. No social edges were passed to these six models. TP uses LogNormMix. Each cell gives the updated model before and after calibration. These are single-seed checks without a legacy comparator.

| Region | Users / POIs | Sessions train / val / test | POI MRR | TUL MRR | TP MAE (minutes) |
|---|---:|---:|---:|---:|---:|
| NYC | 397 / 251 | 1469 / 617 / 657 | .19067 → .19295 | .28590 → .66622 | 22.33 → 22.11 |
| Tokyo | 157 / 506 | 1609 / 580 / 607 | .24282 → .29128 | .71390 → .91252 | 14.36 → 14.31 |

The rank adjustment can make predictions overconfident. For example NYC TUL cross-entropy increased from 4.26 to 8.22. NYC TP RMSE increased from 33.50 to 34.25 minutes, while MAPE decreased from 3.52 to 2.84. Tokyo TP RMSE decreased from 25.86 to 25.62 minutes, while MAPE increased from 1.80 to 1.94.

The default queries include historical sessions. To measure how much identification depends on that history, retrain TUL and re-evaluate with `--tul-session-only`. The resulting NYC MRR was .13320 → .18324 and Tokyo MRR was .39939 → .55046. These lower scores better describe identifying a user from a single new session. The user and venue vocabulary is still selected at corpus level. In a separate NYC smoke test, 826 directed friendship edges survived filtering, and POI training and inference completed with a small social-attention model.

All results here are CPU checks. GPU training, the original preprocessed release, external pretrained BERT weights and the optional DGL and NNI paths have not been validated in this comparison.
