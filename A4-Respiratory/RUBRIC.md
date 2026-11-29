## Assignment 4: Respiratory Event Classification

### Overview

You will build a classifier that recognizes **coughs, throat clears, and speech** in short audio clips. Each clip is 1 second, cut from the recordings the class made in the Respiratory Event Study. This is your introduction to the audio modality: different features and different physics, but the same two design axes (features + model) you used in A2 and A3.

Done in **groups of three**, using the class corpus from the Respiratory Event Study.

Use of AI coding assistants (Claude Code, Cursor, Copilot, ChatGPT) is **permitted** on the code and the exploration report. The assignment quiz is closed-resource and graded on whether *you* understood what you were doing.

---

### What's in this repo

<sub>

~~~~text
├── RUBRIC.md                              # assignment instructions and grading
├── A4_respiratory_classification.ipynb    # student notebook with TODOs: features, models, failures
├── util.py                                # helpers: loading, MFCC, features, plots (do not modify)
└── data/                                  # class corpus as of Nov 15; 1,566 clips from 174 recordings
    ├── manifest.csv                       # one row per clip: path, label, recording, symptoms
    ├── cough/                             # 522 clips
    ├── speech/                            # 522 clips
    └── throat_clear/                      # 522 clips
                                           # filenames: <recording>_<date and time>_<clip>.wav
~~~~

</sub>

---

## Data

A4 uses recordings from the **CS328 Respiratory Event Study** you joined in A0. Every recording is the **standard script**: a sustained "ahhh", the Rainbow Passage, three coughs, and three throat clears, always in that order. Because the order is fixed, we cut each recording into labeled 1-second clips automatically. No one labeled these by hand, so expect a few wrong clips and treat them as part of the assignment.

Classes:

- **cough** → the three coughs of each recording
- **throat_clear** → the three throat clears of each recording
- **speech** → one clip from the "ahhh" and two from the Rainbow Passage

`data/manifest.csv` has one row per clip with its label, the recording it comes from, and the answer to "Cold or allergy symptoms?" for that recording (`symptoms`). We removed recordings with an incomplete questionnaire, a very small file (under 100 kB), or no audio, and recordings that did not match the script (e.g., missing coughs or extra sounds between the events).

Things to know before you start (more in the notebook):

- **Clips are 1 second of 16 kHz mono audio**, so 16,000 samples.
- **Most coughs are voluntary**, recorded by healthy students on cue. Coughs from real colds sound different (wetter, less controlled). Only 10 recordings were made with "Noticeable cold or cough" (30 cough clips). Public cough datasets (Coswara, COUGHVID) have the same limitation.
- **Background noise**: some clips have other voices, music, or a fan in the background.
- **The same voice appears many times**: each student recorded the script several times.

---

## Analysis

Your job is to build a **classification pipeline** that takes a 1-second clip, computes features, and assigns one of three labels.

#### Why audio is different

1. **Sampling rate**: audio is 16 kHz, not 100 Hz. One second has 16,000 samples, so features are computed on short frames (25 ms) and then summarized over the clip.
2. **Features are spectral**: time-domain statistics like the mean and std are weak for audio. MFCCs, spectral centroid, spectral rolloff, zero-crossing rate, and band energy ratios are the standard toolkit.
3. **Events are short**: a cough lasts ~0.3-0.5 s and a throat clear ~0.3-0.8 s, so most of a cough clip is the sound fading out.

#### Two design axes

A4 has **two independent design choices**. Treat them separately in the report.

| Axis | What you choose | Example knobs |
|---|---|---|
| **Audio features** | Which features per clip | MFCC statistics (mean, std), number of MFCCs, spectral centroid, rolloff, flatness, zero-crossing rate, band energy ratios, loudness over time |
| **Model choice** | Which classifier + hyperparameters | Decision Tree, Random Forest, kNN, Logistic Regression, SVM, Gradient Boosting. A small CNN on spectrograms is optional (see the FAQ). |

Better features can let a simpler model win; a more powerful model can compensate for thin features. The report will ask you to think about both.

#### Required: compare at least 2 models

You must explore **at least two different classifier types** (e.g., Decision Tree vs Random Forest) and compare them on the same feature set.

#### Train / test split

All groups use the same split: `split_recordings` in util.py puts 70% of the recordings in train (121) and 30% in test (53). The split is by **recording**: the 9 clips of one recording are always on the same side, because clips from the same recording sound very similar. Other recordings of the same student can still be on the other side, so the test accuracy is a bit optimistic for a person the model has never heard. Tune everything (features, hyperparameters) on the training recordings, and use the test recordings only for the final numbers. The validation set inside the training recordings is small (31 recordings), so its accuracy can change by several points depending on which recordings end up in it. Do not treat a difference of a few points as a real finding.

---

## Deliverables

Submit a zip file on Canvas by **November 30, 11:59 PM**, one submission per group:

#### 1. completed `A4_respiratory_classification.ipynb` notebook and any potential .py files generated by you.

#### 2. `exploration_report.pdf` — your systematic exploration (the depth artifact)

Use the templates below.

**§1: Feature exploration**

Which features did you try (feature exploration in the notebook)? Which classes did they separate? Measure the effect of a feature (or group of features) by adding it to the 3 baseline features, as in the notebook. Aim for ~5-10 new features (or groups of features) on top of the 3 baseline features; the table can show more that you tried and dropped.

| Feature | Classes it helps separate | Effect on accuracy (validation, in points) | Rationale |
|---|---|---|---|
| (e.g., std of the MFCCs) | speech vs throat clear | +20% | Speech changes over time; a throat clear is one rough sound |
| (e.g., zero-crossing rate) | cough vs throat clear | +10% | A cough burst is noise-like, so the signal crosses zero often |
| ... | ... | ... | ... |

**§2: Model exploration**

For each model you tried, on the same features:

| Model | Key hyperparameter(s) | Accuracy (test) | Notes |
|---|---|---|---|
| (e.g., Decision Tree) | max_depth=5, entropy | 80% | Baseline, interpretable; throat clears confused with coughs |
| (e.g., Random Forest) | n_estimators=300 | 88% | Gains came mostly from throat clears |
| ... | ... | ... | ... |

One paragraph: which won and why? Did the better model help all classes equally, or did the gain concentrate on one class?

**§3: Your final pipeline**

- The exact feature set + classifier + hyperparameters.
- One paragraph: how you decided what to lock in.

**§4: Confusion matrix + error attribution**

| Actual ↓ / Predicted → | cough | speech | throat_clear |
|---|---|---|---|
| cough | _ | _ | _ |
| speech | _ | _ | _ |
| throat_clear | _ | _ | _ |

For each off-diagonal cell that is meaningfully nonzero:

- One sentence: what caused this confusion?
- Attribute it to one of the three: **feature side** (the features do not separate these classes), **model side** (the features separate them, but the model fails to use them), or **label** (the clip does not contain the event its label says).

**§5: Top failure modes**

For each of your **top 2 failure modes**:

- The class pair (e.g., throat clears predicted as coughs).
- A specific clip where the failure is clear. Embed a figure of its spectrogram (`plot_clip` with `save_path`).
- 1-2 sentences: the acoustic mechanism causing the failure.
- 1 sentence: is this primarily a **feature**, **model**, or **label** problem?
- 1 sentence: one specific change that would help.

Plus one paragraph: are coughs from sick-day recordings (`symptoms`) misclassified more often than the others? There are only a few sick-day coughs, so say how sure you are.

**§6: Contribution statement**

- One line: who did what.

---

## Assessment

Total: 48 points. Mix of group-level (artifact) and individual (assignment quiz and data collection). The general concept quiz on audio features and respiratory event classification is graded separately as part of the class quiz series.

#### Individual-level (24 pts)

- **Assignment Quiz (12 pts)**
- **Data Collection (12 pts)**

#### Group-level (24 pts)

- **Code grading (12 pts)**
- **Exploration report + contribution statement (12 pts)**


---

## On using AI

You may use AI coding assistants on the notebook and the exploration report. The assignment quiz tests whether you, specifically, engaged with the work. Questions on the quiz directly reference specific sections of your group's submitted exploration report — vague answers that don't match the report will be flagged.

---

## Late Policy

- Each group has **5 late days**, usable across all assignments for *final code* submissions.
- Late submission penalty: −10% per day after the 5 free late days.
- **Assignment quiz is individual; no late days apply** except for documented emergencies.
- Significant contribution imbalance (as reported) → individual grading may be triggered.

---

## FAQ

**Q: Can I use ChatGPT/Claude to write the notebook and the exploration report?**
Yes. You're being assessed on understanding, not typing. The quiz catches faking.

**Q: Can I use deep learning (CNN, LSTM, etc.)?**
Yes, if you want (for example, a small CNN on spectrograms). Classical models on good features are the expected path and work well here. With 1,566 clips, a neural network can easily overfit. If you try one, compare it with your best classical model in §2.

**Q: Can I use librosa?**
Yes, but you do not need it. util.py already has `mfcc` and `power_spectrum`, written with numpy. If you use librosa, add it to the imports block. Its MFCCs are scaled a little differently, so they will not match ours exactly.

**Q: Why do we split by recording and not by clip?**
The clips of one recording come from the same person, phone, and room, so they sound almost the same. If some of them are in train and some in test, the model is tested on data it has basically already heard, and the accuracy is too optimistic. `split_recordings` keeps every recording entirely in train or entirely in test.

**Q: Some clips sound wrong (mostly silence, or the wrong event). Is my code broken?**
No. The clips were cut automatically from the order of the script, and some students paused or coughed at a different moment. Listen to the clip with `display(Audio(path))`. If the label is wrong, that is a **label** problem in §4 and §5. Do not remove these clips from the test set.

**Q: Why are throat clears the hardest class?**
A throat clear and a cough are both short, noisy bursts, and a soft cough can sound like a throat clear. Expect most of your errors between these two classes. Features that describe how the sound changes over the clip and how its energy is spread over frequencies help most.

**Q: How should I handle background noise?**
Some recordings have other voices, music, or a fan in the background. Real mobile health data has this. Do not over-clean it. If noise causes errors, discuss it in §5.
