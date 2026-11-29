# CS328 A4 completion plan

Use the **Decision Tree and Random Forest on the exact same audio features** for the required comparison. Add **Google’s YAMNet** as a bonus experiment on the same held-out recordings. All 1,566 WAV files are present, and the notebook’s split gives **810 fit clips, 279 validation clips, and 477 test clips**. This plan builds on [Neal’s implementation plan](../Nealplanning.md).

## 1. Find out which audio features help

- Run the [starter notebook](A4_respiratory_classification.ipynb) from `A4-Respiratory/` using Python 3.11 and the supplied recording split. Keep `util.py` as provided. Use clip paths, recording IDs, and symptoms for analysis only.
- Start with the three MFCC means. Try eight groups in `add_my_features` — additional MFCC means, MFCC standard deviations, spectral centroid, spectral rolloff, spectral flatness, frequency-band energy ratios, zero-crossing rate, and the fraction of frames with substantial energy. Make sure silent clips produce finite values.
- Use the notebook’s fixed Random Forest to score the baseline, the baseline plus each group individually, and all groups together. Record validation accuracy, percentage-point change, and per-class recall. Use the highest-scoring set for both classical models, breaking ties in favor of fewer columns. Fill in the notebook’s feature table and report §1 from those results.

## 2. Train the three models

| Model | What to run |
| --- | --- |
| **Decision Tree** | Try depths `3, 5, 8, 12, None` with `gini` and `entropy`. Keep depth `5` with `entropy` as the notebook default comparison and draw the tuned tree with `viz_tree`. |
| **Random Forest** | Try `100` and `300` trees, minimum leaf sizes `1, 2, 4`, and `max_features` of `sqrt` and `0.5`. Use the same selected columns as the tree. |
| **YAMNet** | Run Google’s frozen model locally once per clip. First, average its built-in **Cough**, **Speech**, and **Throat clearing** scores across frames and predict the highest of the three. Then average its 1,024-value embeddings across frames and train a standardized logistic regression classifier. Try `C = 0.01, 0.1, 1, 10` on validation. [Google’s transfer learning guide](https://www.tensorflow.org/tutorials/audio/transfer_learning_audio) · [YAMNet class map](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet_class_map.csv) |

Train each candidate on **fit** and rank it by **validation accuracy**, using the first candidate in grid order for exact ties. Name the stronger classical model as the final assignment pipeline before viewing test scores, favoring the tree on an exact tie. Refit the selected settings on all **1,089 training clips** and score each pipeline on the same **477 test clips**. Report accuracy and per-class recall so you can see where gains came from. Give YAMNet its own rows because it uses a different representation of the audio.

## 3. Explain the errors and write the report

- Use the final classical model’s test confusion matrix to rank the errors. Explain each meaningful confusion as a likely **feature, model, or label** problem. For the top two, listen to a representative clip, save its spectrogram with `plot_clip`, compare its features to training medians for both classes, and propose one specific fix. Keep every clip in the test results.
- For test coughs, report errors and totals for **no symptoms (102 clips), mild symptoms (42), noticeable symptoms (12), and prefer not to say (3)**. Treat the comparison as descriptive because some groups contain very few recordings and clips from the same recording are related.
- Fill all six report sections and the notebook’s tables and interpretations. State the exact final features and model settings, and explain that the split measures performance on held-out recordings. The manifest has no student IDs for checking whether the same student appears across splits. [Assignment rubric](RUBRIC.md)

## 4. Divide the work and verify the submission

- **Teammate 1** owns features and validation tables. **Teammate 2** owns the model comparisons and can test YAMNet on one WAV while feature work is underway. **Teammate 3** owns the failure analysis and report assembly. Everyone reviews the results and writes the contribution statement together.
- Restart the notebook and run it from top to bottom. Verify the splits share no recordings, the features are finite, each reported pipeline predicts all 477 test clips, and the report matches the notebook. Run the required notebook sections independently of the bonus setup. TensorFlow and TensorFlow Hub still need to be installed for the local YAMNet run. [TensorFlow installation guide](https://www.tensorflow.org/install/pip)
- Open the finished PDF to check the tables and spectrograms. Submit **one ZIP on Canvas by November 30 at 11:59 p.m.** with the completed notebook, any group-written Python files, and `exploration_report.pdf`.

Record runs, measured results, and decisions in the [experiment log](documentation.md).
