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

**Locked feature set** — Pending the group's choice. Record the chosen run ID and exact column names here before model tuning.

## Model experiments

Use the locked feature columns for the Decision Tree and Random Forest. Add a row for any tuning candidate worth retaining and use the summary rows below for the configurations reported in the notebook. Enter test metrics after the feature set and model settings are locked.

| Run ID | Model | Feature set | Hyperparameters or decision rule | Validation accuracy | Final test accuracy | Test recall by class | Notes |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| M01 | Decision Tree, default | Locked classical features | `max_depth=5`, `criterion='entropy'`, `random_state=42` | — | — | — | Pending |
| M02 | Decision Tree, tuned | Locked classical features | Pending validation search | — | — | — | Pending |
| M03 | Random Forest, tuned | Locked classical features | Pending validation search | — | — | — | Pending |
| M04 | YAMNet, direct scores | Three built-in class scores | Mean across frames, then highest of the three | — | — | — | Pending |
| M05 | YAMNet + logistic regression | Mean-pooled YAMNet embeddings | Standard scaling and validation-selected `C` | — | — | — | Pending |

**Final assignment pipeline** — Pending. Record the selected classical model, feature run ID, exact settings, and the validation evidence for the choice.

## Development notes

| Date | Run or notebook section | How to reproduce | Decision, result, or open issue |
| --- | --- | --- | --- |
| 2026-11-28 | Dataset and split | Run `Train / validation / test split` in the starter notebook and check manifest paths against the WAV files. | Verified 1,566 WAV files and the 90 fit, 31 validation, and 53 test recordings. |
| 2026-11-28 | F01 and candidate extraction | Run the split, `add_my_features`, helper, and baseline cells. | Verified that the split recording IDs are disjoint and all 1,089 training clips produce 35 finite features. The first three columns match the baseline. The high-energy frame threshold is 1% of the strongest frame's power within the clip. |
| 2026-11-28 | F02–F10 | Run `Assignment-Feature Exploration` after executing the split, feature extraction, and helper cells. | Completed all ten validation comparisons with the same fixed forest. The selected columns are pending. |
