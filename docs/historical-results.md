# Historical results (original notebook, October 2023)

Source: stored outputs and prose of [`Confusion Matrix.ipynb`](../Confusion%20Matrix.ipynb), kept unchanged.
The notebook follows the structure and much of the wording of Josh Starmer's StatQuest tutorial
"Classification Trees in Python, From Start to Finish". The tree image [`tree.png`](../tree.png) is embedded
at the top of that notebook.

| Model (notebook cell) | Test rows | No heart disease classified correctly | Heart disease classified correctly |
|---|---|---|---|
| Unpruned tree (cells 55-56) | 75 | 25 of 42 (59%) | 24 of 33 (73%) |
| Pruned tree, `ccp_alpha` = 0.0142 (cells 77-78) | 75 | 34 of 42 (81%) | 28 of 33 (85%) |

Status in December 2026: both confusion matrices **replay exactly** with `python evaluate.py`
(`historical_replay` in `results/metrics.json`, checked by `tests/test_evaluate.py`).

Notes from the review:

- The notebook builds a one-hot encoded table (`X_encoded`) but trains on the unencoded `X`, so chest-pain type, ECG result, slope and thal are treated as ordered numbers. `evaluate.py` encodes them inside the pipeline.
- `plot_confusion_matrix` was removed in scikit-learn 1.2, so the first code cell fails on current versions. The notebook is left as it was; `evaluate.py` does not need that function.
- The candidate alpha values came from the training rows and the final alpha from 5-fold CV on the training rows, which is sound. The earlier train/test accuracy plot (cell 61) looks at the test rows, so treat it as illustration rather than selection.
- 82.7% accuracy (62 of 75) is one split. Repeated nested CV puts a pruned tree at about 77% on average, with fold results from about 67% to 84%.
