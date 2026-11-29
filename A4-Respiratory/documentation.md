# CS328 A4 experiment log

Use this log to record feature and model runs as they happen. The experiment order and planned settings are in the [assignment plan](aditya_plan.md). Run the [notebook](A4_respiratory_classification.ipynb) from `A4-Respiratory/` so its relative audio paths resolve.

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
| F01 | Baseline, first three MFCC means | 3 | — | — | — | Pending |
| F02 | Baseline + additional MFCC means | — | — | — | — | Pending |
| F03 | Baseline + MFCC standard deviations | — | — | — | — | Pending |
| F04 | Baseline + spectral centroid | — | — | — | — | Pending |
| F05 | Baseline + spectral rolloff | — | — | — | — | Pending |
| F06 | Baseline + spectral flatness | — | — | — | — | Pending |
| F07 | Baseline + frequency-band energy ratios | — | — | — | — | Pending |
| F08 | Baseline + zero-crossing rate | — | — | — | — | Pending |
| F09 | Baseline + fraction of high-energy frames | — | — | — | — | Pending |
| F10 | Baseline + all eight groups | — | — | — | — | Pending |

**Locked feature set** — Pending. Record the winning run ID and exact column names when selected.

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
| 2026-11-28 | Dataset and split | Run `Train / validation / test split` in the starter notebook and check manifest paths against the WAV files. | Verified 1,566 WAV files and the 90 fit, 31 validation, and 53 test recordings. Experiment results are pending. |
