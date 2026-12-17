# Decision Tree Pruning on the Cleveland Dataset

Does cost-complexity pruning make a decision tree generalise better, and by how much once the pruning strength is chosen without looking at the test rows? This is a worked classification-tree exercise on the Cleveland heart-disease records from the UCI repository. It was first built in October 2023 by following Josh Starmer's StatQuest tutorial "Classification Trees in Python, From Start to Finish". In December 2026 it was re-evaluated with a scripted pipeline.

**Historical educational benchmark.** It makes no medical recommendation and is not a screening tool. The repository name predates this review; the study does not support a claim of high precision.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pruning-accuracy-dark.svg">
  <img alt="Dot plot of accuracy on 25 held-out folds. Always predicting no disease averages 54%, an unpruned tree 73%, a pruned tree 77%. The notebook's single-split result for the pruned tree, 82.7%, sits at the upper end of the pruned tree's folds." src="assets/pruning-accuracy-light.svg" width="720">
</picture>

| Model | Mean accuracy, 25 held-out folds | 5th to 95th percentile |
|---|---|---|
| Always predict "no disease" | 53.9% | 53.3% to 54.2% |
| Unpruned tree | 72.6% | 65.6% to 79.3% |
| Pruned tree, alpha chosen inside each training fold | 76.9% | 67.2% to 84.4% |

Pruning adds about four points on average and cuts the tree from dozens of leaves to a handful. The notebook's 82.7% came from one favourable split.

## Before and after pruning on one hold-out set

[`evaluate.py`](evaluate.py) holds out a stratified 25% (75 patients) before fitting. One-hot encoding happens inside the pipeline. `ccp_alpha` is picked from 0 to 0.04 by 5-fold CV on the 222 training rows; it chose 0.02.

| Model | Depth | Leaves | No disease, correct | Disease, correct | Accuracy |
|---|---|---|---|---|---|
| Always "no disease" | – | – | 40 of 40 | 0 of 35 | 53.3% |
| Unpruned tree | 8 | 34 | 32 of 40 | 23 of 35 | 73.3% |
| Pruned tree | 3 | 6 | 34 of 40 | 23 of 35 | 76.0% |

With 75 test patients, one patient moves accuracy by 1.3 points. Read the per-class counts, not just the percentage. Here pruning removed false alarms but did not catch more disease cases.

## Historical results (October 2023)

The original notebook reported, on 75 test rows:

- unpruned tree: 25 of 42 without disease and 24 of 33 with disease classified correctly;
- pruned tree (alpha 0.0142): 34 of 42 and 28 of 33.

Both confusion matrices **replay exactly** today: the unpruned tree has depth 12 and 48 leaves, the pruned one depth 3 and 7 leaves. Two caveats apply. The notebook trained on the unencoded columns, not the one-hot table it built. Its `plot_confusion_matrix` import fails on scikit-learn 1.2 and later. Details: [docs/historical-results.md](docs/historical-results.md). The original [`Confusion Matrix.ipynb`](Confusion%20Matrix.ipynb) and [`tree.png`](tree.png) are unchanged.

## Data

[`processed.cleveland.data`](processed.cleveland.data): 303 rows, 13 attributes and the `hd` label, from the Cleveland Clinic Foundation part of the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Janosi, Steinbrunn, Pfisterer and Detrano). Six rows have `?` in `ca` or `thal` and are dropped, which leaves 297. UCI documents `hd` = 0 as absence and 1 to 4 as presence of disease; this study groups 1 to 4 as "disease" (137 patients) against 0 (160 patients).

Limitations: a small sample collected decades ago at one clinic; complete-case analysis; accuracy as the headline metric; no external validation. The data cannot tell you anything about an individual patient.

## Reproduce

```bash
python -m pip install -r requirements.txt
python evaluate.py              # writes results/metrics.json (about 25 s)
python -m pytest -q             # 5 checks, including the historical confusion matrices
python scripts/make_chart.py    # redraws assets/
```

Tested with Python 3.14.6, scikit-learn 1.9.0 and pandas 3.0.3.

Related study: [linear and logistic baselines for a binary heart-disease outcome](https://github.com/HafizZain502/Heart-Disease-Prediction-Using-Linear-Regression-and-Cross-Validation). It uses a different, 918-row dataset and asks a different question: what goes wrong when linear regression is used for a yes/no label.

## Credits

Tutorial structure and much of the notebook text: Josh Starmer, StatQuest. Data: UCI Machine Learning Repository. Notebook run and 2026 re-evaluation: Hafiz Zain Waheed ([zainwaheed.com](https://zainwaheed.com/)).
