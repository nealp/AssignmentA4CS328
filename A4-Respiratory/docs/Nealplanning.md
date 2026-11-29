# CS328 A4 group implementation plan

**Goal** — Classify a one-second clip as `cough`, `throat_clear`, or `speech`. Compare a Decision Tree and a Random Forest on the same audio features, then try a pretrained audio model if time allows.

**Deadline** — The rubric lists November 30 at 11:59 p.m. on Canvas, with one ZIP per group of three. [Rubric](A4-Respiratory/RUBRIC.md)

## Where the data came from

Students in the CS328 Respiratory Event Study used the **Sensor Logger app** to record sound with a **phone microphone**. Each recording followed a script: a sustained “ahhh,” the Rainbow Passage, three coughs, and three throat clears. The course automatically cut and labeled nine one-second clips per recording using that order. The dataset has 174 recordings and 1,566 clips, with 522 clips per class. Each WAV has one audio channel and 16,000 measurements per second. The manifest lists the clip path, class label, source recording, and self-reported symptoms. Automatic cuts can produce mislabeled clips or silence. [Starter notebook](A4-Respiratory/A4_respiratory_classification.ipynb)

## Model choices

- **Decision Tree** — Fit one tree and compare the notebook defaults with tuned settings.
- **Random Forest** — Use a fixed forest to compare feature sets. Later, tune a forest on the same locked feature columns as the Decision Tree.
- **Pretrained audio experiment** — YAMNet accepts the same 16 kHz mono audio as our clips and already has Speech, Cough, and Throat clearing outputs. Evaluate its built-in scores as a direct baseline, and use its embeddings to train a small classifier for our three labels. [YAMNet class map](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet_class_map.csv) · [YAMNet transfer learning guide](https://www.tensorflow.org/tutorials/audio/transfer_learning_audio)
- **SensorFM fit** — Google’s SensorFM takes minute-level summaries from wearable sensors such as motion and optical pulse sensors. Our input is a one-second microphone waveform, so the pretrained experiment will use an audio model. [Google Research on SensorFM](https://research.google/blog/sensorfm-towards-a-general-intelligence-and-interface-for-wearable-health-data/)

## Shared training and evaluation

- **Features** — Try the candidate groups on validation, then choose a subset. Give the Decision Tree and Random Forest exactly the same selected columns for the required comparison. The pretrained pipeline can use its own audio embeddings. Exclude the file path, class label, recording ID, and symptoms from the model inputs.
- **Grid search** — Use scikit-learn’s `GridSearchCV` with a `PredefinedSplit` representing the notebook’s 90 fit and 31 validation recordings. Search each model’s settings separately. Rank settings by validation accuracy, then refit on all 121 training recordings and evaluate on the same 53 test recordings. This runs a grid search over the course’s single validation split.
- **Subject leakage** — The manifest has recording IDs, and the rubric says students made multiple recordings. The required split keeps clips from a recording together, and the same student may appear on both sides. If course staff can provide an anonymous recording-to-student mapping, verify it covers every recording and use the student ID as the group in a supplemental `GroupKFold` search for both classical models. Use only the 121 training recordings for that search, and verify each fold has disjoint student IDs across fit and validation. Keep the course split for the required results, and use the mapping to check and report student overlap on that split. Without the mapping, report that subject overlap is unknown and limit the claim to performance on held-out recordings.
- **Pretrained pipelines** — Keep YAMNet frozen and collect both outputs in one pass per clip. For direct classification, average each of the three matching class scores across frames and predict the highest of those three. For embedding classification, average the frame embeddings and fit a three-class logistic regression head with fixed settings using the training recordings. Record the head’s settings alongside the tree and forest settings.
- **One notebook run** — Build the selected-feature table once for both classical models and compute the pretrained embeddings once if that experiment is enabled. Collect a test prediction table with one row per model and clip, including clip path, recording ID, symptoms, actual class, and predicted class. Derive the comparison table, confusion matrices, symptom breakdown, and error examples from this table in the same run.
- **Metrics** — Report clip-level accuracy, macro-averaged precision, recall and F1, plus per-class precision, recall, F1 and clip counts. Also summarize the fraction of clips classified correctly for each recording. Each recording contains all three event types, so a single class label per recording would discard the clip labels. Keep fit, validation, and test recordings separate when training and choosing settings.

## Stages and deliverables

Run the notebook from `A4-Respiratory/` so its relative audio paths resolve. Keep the imports in the notebook’s imports block and use the existing helpers in `util.py` as provided.

### 1. Setup and data checks

- [ ] **Run** — From the repo root, use `cd A4-Respiratory`, then `jupyter notebook A4_respiratory_classification.ipynb` from a Python environment with Jupyter, NumPy, pandas, SciPy, Matplotlib, and scikit-learn. Run the imports, data split, and example audio cells. Listen to one clip of each class.
- **Deliverable** — Notebook output showing clip counts by class, 90 fit recordings, 31 validation recordings, and 53 test recordings. Confirm recording IDs are disjoint across splits. Keep this split for all models, including the pretrained experiment.

### 2. Feature exploration

- [ ] **Run** — Complete `add_my_features` and the feature exploration cells. Start with the three mean MFCC features, which summarize the shape of the sound’s frequency spectrum. Try roughly 5–10 new feature groups, such as extra MFCC means, MFCC variation, spectral centroid, rolloff, flatness, band energy ratios, zero-crossing rate, and the share of the clip that is loud. Use the same fixed Random Forest to score the baseline, baseline plus each group, and combined features on validation. Check for missing or infinite values.
- **Deliverable** — A completed notebook feature table and report §1 with validation percentage-point changes, which classes each group helped, and the final list of features. Treat small differences cautiously given the 31 validation recordings.

### 3. Decision Tree and Random Forest

- [ ] **Run** — Complete both classification sections using the locked feature set. Use the fixed-split grid search for Decision Tree `max_depth` and `criterion`, and Random Forest settings such as `n_estimators` and `min_samples_leaf`. Retrain the default and tuned tree and the selected forest on all 121 training recordings. Score them on the 53 held-out recordings after settings are fixed. Draw the tree with `viz_tree`.
- **Deliverable** — A tuning table, final test accuracy and per-class scores, confusion matrices, and the tree visualization. Draft report §§2–3 with the exact settings and the reasons for the final choice. Choose the final pipeline using validation evidence before seeing its test scores.

### 4. Pretrained audio experiment

- [ ] **Run** — In a dedicated notebook section, first try YAMNet on one local WAV. If it runs, keep its weights fixed, average its frame embeddings into one vector per clip, and fit a logistic regression classifier with settings chosen in advance. Use the same recording split and test metrics as above. If the model setup takes too long, finish the two required model runs and the report first.
- **Deliverable** — A runnable notebook section and two additional results rows, one for the built-in scores and one for embeddings plus logistic regression. Report pooling, classifier settings where applicable, and per-class results. Identify the feature change when comparing either pipeline with the tree and forest.

### 5. Error analysis

- [ ] **Run** — Use the final pipeline’s test predictions to find the biggest mistakes. For the top two error types, listen to one clip each, save its spectrogram using `plot_clip`, and compare its feature values with training medians for the actual and predicted classes. For cough clips, calculate errors and totals by `symptoms` category.
- **Deliverable** — Report §§4–5 with a labeled confusion matrix, a likely feature/model/label explanation for each meaningful error type, two spectrograms with specific proposed fixes, and symptom-group error rates with counts. Keep the provided test clips in the evaluation and explain likely labeling errors in the report.

### 6. Report and submission

- [ ] **Run** — Restart the notebook kernel and run all required cells in order. Compare the resulting tables and figures with `exploration_report.pdf`. Add the contribution statement in §6, open the PDF to check figures and tables, and inspect the ZIP before submitting.
- **Deliverable** — One Canvas ZIP containing `A4_respiratory_classification.ipynb`, any Python files the group wrote, and `exploration_report.pdf`. Each teammate should be ready to explain the experiments for the individual closed-resource quiz.

## Working log

| Stage | Suggested owner | Status |
| --- | --- | --- |
| Setup and features | Teammate 1 | Planned |
| Tree, forest, and pretrained experiment | Teammate 2 | Planned |
| Error analysis and report assembly | Teammate 3 | Planned |
| Report review and quiz prep | Everyone | Planned |

As we implement each stage, record the notebook cells changed, the command or cells run, the result, and any open issue here. Start with Stage 1 so the group can reproduce the baseline from the same data and split.
