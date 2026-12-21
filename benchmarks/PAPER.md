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

## Spatial encoder experiment and memory controls

The original flags and checkpoints remain valid. Add either of these options to the benchmark or to a direct training script with `--paper`. Repeat the same options to reload. The commands below use separate output subdirectories for the experimental encoder and the prefix budget.

```sh
python -m benchmarks.paper --smoke --datasets gow_nyc --device cpu --bit-geohash --prefix-budget 512
python -m benchmarks.paper --smoke --datasets gow_nyc --device cpu --bit-geohash --prefix-budget 512 --eval-only
python -m benchmarks.paper --run --device cuda:0 --datasets gow_nyc --tasks TUL --bit-geohash
```

On CPU, the same training and replay check also ran with `--datasets gow_tky wee`. All 27 split-level metric records across three archives and three tasks matched after reload. This checks the pipeline with full-width encoders and the short smoke schedule.

### Apple GPU check

```sh
python -m benchmarks.paper --smoke --datasets gow_nyc --tasks TUL --device mps --bit-geohash --output-dir experiments/mps
python -m benchmarks.paper --smoke --datasets gow_nyc --tasks TUL --device mps --bit-geohash --output-dir experiments/mps --eval-only
```

Use `--device mps` explicitly on a Mac with a supported PyTorch build. Automatic placement still selects CUDA or CPU. The three NYC TUL split records and the result CSV matched on the tested Mac with PyTorch 2.9.1. The MPS path aggregates scalar losses, ranks and per-target time metrics on CPU in float64, and saves and restores the Apple GPU random state during contrastive validation. The Apple GPU checks cover the command above and small tensor tests for all three tasks. The optional sparse social graph, full-sized training and cross-device equivalence remain unverified.

### Implementation details

**Spatial inputs.** The release stores 12 geohash symbols as alphanumeric IDs. For example, the character `b` has ID 11 in the archive and value 10 in the geohash alphabet. The default projection takes these IDs as numbers. With `--bit-geohash`, the model decodes the five subdivision decisions for each symbol following the binary representation in Section 4.1.1. It preserves all 60 released bits, maps them to −1 or +1 and learns a position-dependent linear projection. It rescales the venue, spatial and category vectors independently to unit root mean square for each observed visit. This keeps the scale of a small learned venue embedding comparable to the other channels without using statistics from later visits. The extension changes the spatial projection weights and requires retraining. It uses the same linear classifier, time decoder and contrastive losses. It never uses calibration.

**Memory.** A long session with multiple next-event labels produces multiple causal prefixes for the bidirectional GRUs. `--prefix-budget 8192` limits the total number of observed visits in each group of prefixes during supervised training and evaluation. One longer prefix runs on its own without truncation. The encoder recomputes recurrent activations during backward, trading computation for memory. The classifier still uses the whole batch and there is one optimizer step per batch. Contrastive pretraining keeps the original batch, negatives and queue. The budget covers the recurrent groups only. Lowering it does not reduce the output vocabulary or the memory used by the optimizer. Grouping can change floating-point rounding and the order of dropout draws. Zero disables grouping.

For example, in the Tokyo validation split with 64 sessions per batch, the longest POI/TP batch contains 272,553 recurrent events. A session of input length `n` with `k` targets contributes `k * n - k * (k - 1) / 2` events. Each released validation prefix fits within 8,192 events, so this budget bounds every recurrent group in that split. Actual peak device memory also depends on the backend and other tensors.

### Paired TUL validation on all three releases

```sh
python -m benchmarks.spatial_validation --dataroot STCCR_data --csv experiments/nyc_tul_validation.csv
python -m benchmarks.spatial_validation --dataroot STCCR_data --dataset gow_tky --csv experiments/tky_tul_validation.csv
python -m benchmarks.spatial_validation --dataroot STCCR_data --dataset wee --csv experiments/wee_tul_validation.csv
```

These CPU experiments compare the two spatial inputs without calibration or prefix grouping. NYC remains the default. Each command prints one JSON record per trial. The optional `--csv` flag also exports the results. The script verifies the public archives and reads training and validation trajectories only. It computes log-gap statistics over the full release's training histories, as in the paper runner.

Each release uses a fixed user sample chosen before training. NumPy's `default_rng(42)` permutes user IDs, and the script takes the first 256 for NYC and 96 for Tokyo. WeePlace has more sessions per user. We used the prefix closest to 40,000 observed training events across session histories, which gives 23 users. Event counts include repeated observations when histories overlap.

| Release | Sampled users | Output classes | Training sessions | Training events | Validation sessions | Individual trials |
|---|---:|---:|---:|---:|---:|---|
| NYC | 256 | 2,333 | 2,220 | 75,030 | 880 | [CSV](nyc_tul_validation.csv) |
| Tokyo | 96 | 3,583 | 1,010 | 48,023 | 349 | [CSV](tky_tul_validation.csv) |
| WeePlace | 23 | 1,028 | 858 | 41,689 | 310 | [CSV](wee_tul_validation.csv) |

Each cohort includes every training and validation session for the selected users. The classifier scores all identities in each release, but only the sampled identities appear as labels. Released validation histories can include earlier training visits. The two runs per seed share the common initial weights, order of training batches and dropout sequence.

To keep the comparison small, both variants use one bidirectional GRU layer per view, width 32, geohash and category widths of 16 each, 64 prototypes, queue length 256 and batch size 64. They train for one contrastive epoch and four supervised epochs with fresh Adam optimizers at 0.001. The final epoch supplies every measurement. The sample, smaller dimensions and short schedule make this a validation ablation only. The results cannot establish Table 2 performance, improvement in POI or TP, or performance on unseen users. Compare the variants within each release. Cohort sizes and class frequencies differ.

Results are mean ± sample standard deviation over paired seeds 11, 23 and 47. The CSV files record ranking metrics as fractions. All nine paired validation runs improved Acc@5, MRR and cross-entropy. Acc@20 improved in eight pairs and tied on WeePlace seed 11.

| NYC TUL validation | Original spatial inputs | Binary geohash and normalized channels |
|---|---:|---:|
| Acc@5 (%) | 47.61 ± 2.65 | 66.48 ± 0.45 |
| Acc@20 (%) | 67.73 ± 2.27 | 81.36 ± 1.75 |
| MRR (%) | 41.75 ± 2.90 | 59.75 ± 0.86 |
| Cross-entropy | 3.496 ± 0.086 | 2.794 ± 0.065 |

| Tokyo TUL validation | Original spatial inputs | Binary geohash and normalized channels |
|---|---:|---:|
| Acc@5 (%) | 39.06 ± 5.14 | 58.93 ± 0.44 |
| Acc@20 (%) | 62.37 ± 2.30 | 74.12 ± 2.90 |
| MRR (%) | 25.44 ± 2.44 | 48.06 ± 1.06 |
| Cross-entropy | 3.797 ± 0.098 | 3.098 ± 0.071 |

| WeePlace TUL validation | Original spatial inputs | Binary geohash and normalized channels |
|---|---:|---:|
| Acc@5 (%) | 75.16 ± 2.90 | 85.81 ± 1.16 |
| Acc@20 (%) | 98.82 ± 0.19 | 99.14 ± 0.37 |
| MRR (%) | 68.27 ± 2.77 | 82.54 ± 2.49 |
| Cross-entropy | 1.963 ± 0.154 | 1.187 ± 0.045 |

**WeePlace limitation.** Only 23 identities occur in this validation sample. Even ranking users by their training session counts alone, with lower IDs winning ties, reaches 98.06% Acc@20. Acc@5 and MRR distinguish these variants more clearly. The small cohort does not represent the difficulty of identifying users across the full release.

This experiment changes the geohash representation and channel scaling together. It cannot attribute the gain to one change in isolation.

The [TUL pooling experiment](TUL_POOL.md) keeps both of these changes fixed and tests whether a frequency summary improves the supervised readout. It includes a separate comparison with all previous sessions removed.
