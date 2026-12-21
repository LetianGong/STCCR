# STCCR on Foursquare TSMC2014

This is an exploratory, paired CPU benchmark on two city subsets. It tests the three STCCR task heads and an optional downstream calibration procedure. The paper uses different datasets and training settings.

## Uncalibrated model comparison

All results in this section use the model output with calibration disabled. Original refers to [7a20042](https://github.com/LetianGong/STCCR/tree/7a20042), v1 to [c98c986](https://github.com/LetianGong/STCCR/tree/c98c986), and v2 to the new retrieval and rhythm heads. The [per-seed results](foursquare.csv) include all three versions. The two city splits, task definitions and five-epoch protocol are described below.

The following means use seeds 11, 23 and 47. Each classification cell lists MRR, Hit@1 and Hit@20 in that order. Higher is better.

| City | Task | Original | v1 | v2 |
|---|---|---:|---:|---:|
| NYC | POI | .27991 / .13853 / .74892 | .27362 / .13258 / .74405 | .34869 / .19481 / .85444 |
| NYC | TUL | .87494 / .83734 / .97342 | .86212 / .81652 / .96830 | .91567 / .89209 / .98015 |
| Tokyo | POI | .33327 / .18038 / .76708 | .32686 / .18090 / .74948 | .39390 / .25259 / .82039 |
| Tokyo | TUL | .83645 / .79185 / .94712 | .81889 / .76570 / .94862 | .89250 / .85688 / .97459 |

Time prediction uses the MAE decoder. Each cell lists MAE and RMSE in minutes, followed by MAPE as a ratio with a one-minute denominator floor. Lower is better. The additional seeds are 97, 127 and 173.

| City | Seeds | Original | v1 | v2 |
|---|---|---:|---:|---:|
| NYC | First three | 267.62 / 455.08 / 3.9044 | 267.65 / 457.28 / 3.5477 | 262.92 / 452.91 / 2.2413 |
| Tokyo | First three | 194.09 / 382.28 / 1.4571 | 194.57 / 383.14 / 1.5191 | 188.22 / 373.27 / 1.4484 |
| NYC | Additional three | 272.37 / 461.28 / 3.9228 | 268.23 / 455.25 / 4.0772 | 260.63 / 449.37 / 2.3885 |
| Tokyo | Additional three | 194.42 / 382.14 / 1.6341 | 194.94 / 383.46 / 1.6469 | 187.38 / 372.57 / 1.4606 |

Against v1, v2 improved all 54 paired metrics on the first three seeds and all 18 on the additional TP seeds. Against the original, 68 of 72 improved. The exceptions were NYC RMSE on seed 47 and Tokyo MAPE on seeds 11, 47 and 127. These are correlated measurements on the same splits. An earlier TP experiment exposed a Tokyo MAPE regression. We compared training penalties on validation data and used 0.25 for both cities. The test sets had been seen during development, so this is exploratory evidence. The additional seeds measure initialization variability on the same data.

### Reconstructed Gowalla without calibration

The following test scores use the [SNAP preparation steps](../README.md) and training configs for NYC and Tokyo, seed 42, two backbone epochs, batch size 32 and no social edges. All six classification runs improved MRR, every logged Hit@k and cross-entropy. The default TUL query includes historical sessions and may include training visits. The single-session rows remove these inputs at both training and evaluation. Eligibility filtering still uses the whole corpus.

| City | POI MRR v1 → v2 | TUL MRR v1 → v2 | Single-session TUL MRR v1 → v2 |
|---|---:|---:|---:|
| NYC | .19067 → .29115 | .28590 → .32530 | .13320 → .17558 |
| Tokyo | .24282 → .37534 | .71390 → .79497 | .39939 → .50382 |

Gowalla uses LogNormMix. The base checkpoint is selected by validation MAE. Jointly changing the mixture and rhythm head during early experiments hurt some errors. The new script instead fits the rhythm head on frozen training features, with up to 12 additional epochs per objective. All four validation errors must stay at or below the base errors, and MAE must decrease. The selected objectives were minutes in NYC and log time in Tokyo. This extra training and model selection also contribute to the comparison.

| City | MAE v1 → v2 | RMSE v1 → v2 | MAPE v1 → v2 |
|---|---:|---:|---:|
| NYC | 22.3333 → 21.7978 | 33.4980 → 33.3941 | 3.5170 → 3.2258 |
| Tokyo | 14.3579 → 14.1851 | 25.8617 → 25.7714 | 1.7991 → 1.6411 |

Run the following in each checkout with the same prepared files. PyTorch 2.9.1 and NumPy 2.1.3 were used for these CPU checks.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for city in nyc tky; do
  for task in POI TUL TP; do
    script=train_STCCR.py
    if [ "$task" = TP ]; then script=train_STCCR_TP.py; fi
    python "$script" --config "config/STCCR_gow_${city}_${task}.conf" \
      --dataroot ./data/new_datasets --device cpu --seed 42 --epochs 2 --batch-size 32
  done
  python train_STCCR.py --config "config/STCCR_gow_${city}_TUL.conf" --tul-session-only \
    --dataroot ./data/new_datasets --device cpu --seed 42 --epochs 2 --batch-size 32
done
```

## Historical Foursquare results through v1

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

## Reproducing the Foursquare comparisons

Use a trusted checkout of the original code. The benchmark imports Python source from that directory and removes its forced CUDA transfers in memory. Start in the repository root with the two raw files `dataset_TSMC2014_NYC.txt` and `dataset_TSMC2014_TKY.txt` under `dataset_tsmc2014/`. Use a fresh shell for Foursquare. The script sets one PyTorch thread. Explicitly exporting the Gowalla BLAS and OpenMP thread settings changed some classification results slightly on macOS. In that v2 repeat, NYC POI and TUL MRR averaged .34824 and .91784, and Tokyo averaged .39311 and .89275.

```sh
mkdir -p ../stccr-original
git archive 7a200422169d456a2faa8f6a1876e484255319f4 model | tar -x -C ../stccr-original
python -m benchmarks.compare_stccr --data ./dataset_tsmc2014 --baseline ../stccr-original > paired.jsonl
python -m benchmarks.compare_stccr --data ./dataset_tsmc2014 --baseline ../stccr-original \
  --tasks TP --seeds 97 127 173 > extra-time.jsonl
python -m benchmarks.compare_stccr --data ./dataset_tsmc2014 --baseline ../stccr-original --calibrated-only > calibrated.jsonl
```

Each line contains one seed, variant, split sizes, checkpoint epoch, test metrics and training time. The default reads v1 from local Git history. For a shallow clone, pass `--previous` with a trusted checkout of c98c986. Use `--variants original v1` to repeat just the historical raw comparison. The separate calibrated command retrains v1 only.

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

## Historical calibration checks on Gowalla through v1

These are separate end-to-end checks using the [SNAP check-ins](https://snap.stanford.edu/data/loc-Gowalla.html). Use the preparation commands in the [README](../README.md) with the two Gowalla preparation configs. For each of the six training configs use `--device cpu --seed 42 --epochs 2 --batch-size 32`, then evaluate that checkpoint again with `--mode eval --calibrate`. No social edges were passed to these six models. TP uses LogNormMix. Each cell gives the updated model before and after calibration. These are single-seed checks without a legacy comparator.

| Region | Users / POIs | Sessions train / val / test | POI MRR | TUL MRR | TP MAE (minutes) |
|---|---:|---:|---:|---:|---:|
| NYC | 397 / 251 | 1469 / 617 / 657 | .19067 → .19295 | .28590 → .66622 | 22.33 → 22.11 |
| Tokyo | 157 / 506 | 1609 / 580 / 607 | .24282 → .29128 | .71390 → .91252 | 14.36 → 14.31 |

The rank adjustment can make predictions overconfident. For example NYC TUL cross-entropy increased from 4.26 to 8.22. NYC TP RMSE increased from 33.50 to 34.25 minutes, while MAPE decreased from 3.52 to 2.84. Tokyo TP RMSE decreased from 25.86 to 25.62 minutes, while MAPE increased from 1.80 to 1.94.

The default queries include historical sessions. To measure how much identification depends on that history, retrain TUL and re-evaluate with `--tul-session-only`. The resulting NYC MRR was .13320 → .18324 and Tokyo MRR was .39939 → .55046. These lower scores better describe identifying a user from a single new session. The user and venue vocabulary is still selected at corpus level. In a separate NYC smoke test, 826 directed friendship edges survived filtering, and POI training and inference completed with a small social-attention model.

All results here are CPU checks. GPU training, the original preprocessed release, external pretrained BERT weights and the optional DGL and NNI paths have not been validated in this comparison.
