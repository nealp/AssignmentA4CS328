# CS328 A4 experiment log

Use this log to record feature and model runs as they happen. The experiment order and planned settings are in the [assignment plan](aditya_plan.md). Run the [notebook](../A4_respiratory_classification.ipynb) from `A4-Respiratory/` so its relative audio paths resolve.

## Dataset and evaluation split

The manifest has 1,566 clips from 174 recordings. Each recording contributes three clips per class. The notebook splits by recording with `random_state=42` for both splits.

| Split | Recordings | Clips | Use |
| --- | ---: | ---: | --- |
| Fit | 90 | 810 | Train candidates during exploration |
| Validation | 31 | 279 | Compare features and select hyperparameters |
| Full training | 121 | 1,089 | Refit with fit and validation combined |
| Test | 53 | 477 | Evaluate after feature and model choices are locked |

## Feature experiments

Use the fixed Random Forest with `n_estimators=100` and `random_state=42` for every row. Calculate the change in validation accuracy in percentage points relative to `F01`. For recall columns in both tables, record percentages in the order **cough / speech / throat clear**. `Pending` means the run has yet to be recorded.

| Run ID | Features | Columns | Validation accuracy | Change vs. F01 (pp) | Validation recall by class | Decision or takeaway |
| --- | --- | ---: | ---: | ---: | --- | --- |
| F01 | Baseline, first three MFCC means | 3 | 64.87% | 0.00 | 60.22% / 79.57% / 54.84% | 181 of 279 clips correct. Speech had the highest recall. |
| F02 | Baseline + additional MFCC means | 13 | 81.36% | +16.49 | 89.25% / 95.70% / 59.14% | Tied F10 for the highest cough recall. |
| F03 | Baseline + MFCC standard deviations | 16 | 88.53% | +23.66 | 86.02% / 98.92% / 80.65% | Highest observed accuracy and throat-clear recall. |
| F04 | Baseline + spectral centroid | 4 | 70.61% | +5.73 | 73.12% / 83.87% / 54.84% | Most of the gain came from coughs. |
| F05 | Baseline + spectral rolloff | 4 | 69.53% | +4.66 | 68.82% / 82.80% / 56.99% | Modest recall gains across all classes. |
| F06 | Baseline + spectral flatness | 4 | 67.74% | +2.87 | 73.12% / 80.65% / 49.46% | Cough recall improved and throat-clear recall fell. |
| F07 | Baseline + frequency-band energy ratios | 7 | 78.49% | +13.62 | 78.49% / 87.10% / 69.89% | The largest gains were for cough and throat clear. |
| F08 | Baseline + zero-crossing rate | 4 | 70.97% | +6.09 | 70.97% / 83.87% / 58.06% | Most of the gain came from coughs. |
| F09 | Baseline + fraction of high-energy frames | 4 | 83.87% | +19.00 | 75.27% / 96.77% / 79.57% | Highest accuracy among the four-column sets. |
| F10 | Baseline + all eight groups | 35 | 87.46% | +22.58 | 89.25% / 98.92% / 74.19% | Three fewer correct clips than F03, with higher cough recall. |

**Locked feature set** — F03 for both classical models. Use `mfcc0_mean`, `mfcc1_mean`, `mfcc2_mean`, and `mfcc0_std` through `mfcc12_std`, for 16 columns total.

## Model experiments

Use the locked feature columns for the Decision Tree and Random Forest. Add a row for any tuning candidate worth retaining and use the summary rows below for the configurations reported in the notebook. Enter test metrics after the feature set and model settings are locked.

| Run ID | Model | Feature set | Hyperparameters or decision rule | Validation accuracy | Final test accuracy | Test recall by class | Notes |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| M01 | Decision Tree, default | F03 | `max_depth=5`, `criterion='entropy'`, `random_state=42` | 76.70% | 77.78% | 64.15% / 98.74% / 70.44% | 371 of 477 test clips correct. |
| M02 | Decision Tree, tuned | F03 | `max_depth=5`, `criterion='gini'`, `random_state=42` | 78.85% | 81.34% | 75.47% / 99.37% / 69.18% | 388 of 477 test clips correct. Depths 5, 8, and 12 tied on validation with `gini`. |
| M03 | Random Forest, tuned | F03 | `n_estimators=100`, `min_samples_leaf=4`, `max_features='sqrt'`, `random_state=42` | 89.25% | 88.89% | 86.79% / 99.37% / 80.50% | 424 of 477 test clips correct. With the same settings, 100 and 300 trees tied on validation. |

**Final assignment pipeline** — The group selected M03, the tuned Random Forest with F03, before held-out evaluation. It scored 89.25% on validation and 88.89% on test. On test, it correctly classified 18 more coughs and 18 more throat clears than the tuned tree, and both models correctly classified 158 speech clips.

## Optional expanded validation grids

The follow-up reused the 16 locked MFCC features and the original fit and validation recordings. The tree grid tried 16 depth and minimum leaf-size combinations with Gini. The forest grid tried 48 depth, minimum leaf-size, and feature-sampling combinations with 100 trees. The grid winner for each model was chosen by validation accuracy.

| Model | Settings | Validation accuracy | Cough recall | Throat-clear recall |
| --- | --- | ---: | ---: | ---: |
| Decision Tree, original | Depth 5, minimum leaf 1, Gini | 78.85% | 72.04% | 69.89% |
| Decision Tree, expanded winner | Depth 5, minimum leaf 12, Gini | 79.57% | 67.74% | 76.34% |
| Random Forest, original | 100 trees, unlimited depth, minimum leaf 4, `sqrt` features | 89.25% | 90.32% | 78.49% |
| Random Forest, expanded winner | 100 trees, depth 12, minimum leaf 4, `sqrt` features | 90.32% | 91.40% | 80.65% |

The expanded tree got two more validation clips right, trading lower cough recall for higher throat-clear recall. The expanded forest got three more clips right. These small differences on 31 validation recordings guided the paired experiment. M03 remains the original assignment result.

## Optional held-out comparison with YAMNet

We ran [Google’s frozen YAMNet v1](https://www.kaggle.com/models/google/yamnet/tensorFlow2/yamnet/1) locally once per clip. We averaged its 1,024 embedding values across the frames and matched each vector to its 16 MFCC features by clip path. The result had 1,040 features per clip. For each classifier, we used the settings from the expanded grid in both the MFCC-only and combined runs. We trained both versions on the same 121 recordings and evaluated all five runs on the same 477 test clips. The direct baseline picked the highest of YAMNet’s averaged Cough, Speech, and Throat clearing scores.

| Pipeline | Accuracy | Macro precision | Macro recall | Macro F1 | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree · MFCC | 76.94% | 76.69% | 76.94% | 76.73% | 367 |
| Decision Tree · MFCC + YAMNet | 80.08% | 79.70% | 80.08% | 79.81% | 382 |
| Random Forest · MFCC | 89.31% | 89.30% | 89.31% | 89.20% | 426 |
| Random Forest · MFCC + YAMNet | 90.15% | 90.14% | 90.15% | 90.10% | 430 |
| YAMNet direct | 56.18% | 41.68% | 56.18% | 45.67% | 268 |

- **Decision Tree.** Adding embeddings improved accuracy by 3.14 percentage points, or 15 clips. Coughs classified correctly increased from 102 to 118. Correct throat clears increased from 110 to 111, and correct speech fell from 155 to 153.
- **Random Forest.** Adding embeddings improved accuracy by 0.84 points, or four clips. Correct coughs increased from 140 to 142, correct throat clears from 128 to 132, and correct speech fell from 158 to 156. Both runs used `max_features='sqrt'`, which samples four candidates from the 16-column input and 32 from the 1,040-column input at each split.
- **YAMNet direct.** The baseline got all 159 speech clips and 109 coughs right. It never selected throat clearing as the highest of the three scores, so throat-clear recall was 0%.

These are exploratory results on the existing assignment holdout. The forest’s four-clip gain is small. Use M03 and its error analysis for the main report, and describe the paired experiment as optional. Each test class has 159 clips, so macro recall equals accuracy here.

**Figures and tables** — [Side-by-side metrics](optional_results/metric_comparison.png), [confusion matrices](optional_results/confusion_comparison.png), [all 64 grid settings](optional_results/expanded_grid.csv), [validation comparison](optional_results/validation_comparison.csv), [overall metrics](optional_results/metrics.csv), [per-class metrics](optional_results/per_class.csv), and [per-recording metrics](optional_results/per_recording.csv).

**Reproduce** — From `A4-Respiratory/`, with the existing notebook dependencies and TensorFlow installed, launch `A4_RUN_OPTIONAL=1 jupyter notebook A4_respiratory_classification.ipynb` and run all cells. The optional run was verified with TensorFlow 2.18.1 and scikit-learn 1.5.1. Set `A4_YAMNET_MODEL_DIR` to a local SavedModel directory to reuse a downloaded checkpoint. The optional cells export the tables and figures to `docs/optional_results/`.

## Development notes

| Date | Run or notebook section | How to reproduce | Decision, result, or open issue |
| --- | --- | --- | --- |
| 2026-11-28 | Dataset and split | Run `Train / validation / test split` in the starter notebook and check manifest paths against the WAV files. | Verified 1,566 WAV files and the 90 fit, 31 validation, and 53 test recordings. |
| 2026-11-28 | F01 and candidate extraction | Run the split, `add_my_features`, helper, and baseline cells. | Verified that the split recording IDs are disjoint and all 1,089 training clips produce 35 finite features. The first three columns match the baseline. The high-energy frame threshold is 1% of the strongest frame's power within the clip. |
| 2026-11-28 | F02–F10 | Run `Assignment-Feature Exploration` after executing the split, feature extraction, and helper cells. | Completed all ten validation comparisons with the same fixed forest. The group selected F03 for both classical models. |
| 2026-11-28 | M01–M03 validation | Run `Assignment-Classification1` and `Assignment-Classification2` after feature exploration. | Verified 10 tree and 12 forest settings on the original fit and validation recordings. Exact ties retained the first setting in grid order. |
| 2026-11-28 | M01–M03 test | Run `Held-out evaluation of the classical models` after both tuning cells. | Refit each configuration on 1,089 training clips. Verified 477 unique test predictions per model and used the shared prediction table for all metrics and confusion matrices. |
| 2026-11-28 | Classical failure analysis | Run `Assignment-Failure Analysis` after held-out evaluation. | Throat clear → cough (27) and cough → throat clear (18) account for 45 of 53 forest errors. The notebook computes symptom-group rates and shows two candidate clips with audio, spectrograms, and feature comparisons for label review. |
| 2026-11-28 | Listening review | Play recording 149, throat-clear clip 3, and recording 105, cough clip 2, in `Assignment-Failure Analysis`. | Listening supported both original labels. Recording 149 had a higher-pitched throat scratch, and recording 105 had a lower, brief burst with a sharp exhale. The notebook records plausible feature-side explanations and a candidate improvement for each. |
