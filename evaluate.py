"""Re-evaluation of the cost-complexity pruning study on the Cleveland heart data.

Historical educational benchmark. It makes no medical recommendation and is not
a screening or diagnostic tool.

1. Loads processed.cleveland.data with the 14 documented column names, treats
   "?" as missing and drops the 6 incomplete rows (297 remain).
2. Target: hd > 0 (any angiographic disease grade 1-4) versus hd == 0.
3. Replays the original notebook (unencoded features, 75/25 split, seed 42).
4. Leakage-free version: one-hot encoding inside the pipeline, ccp_alpha chosen by
   cross-validation on the training rows only, evaluated once on a stratified
   25% hold-out, plus repeated nested CV for uncertainty.

Run:  python evaluate.py   (writes results/metrics.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "processed.cleveland.data"
COLUMNS = ["age", "sex", "cp", "restbp", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "hd"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
SEED = 42
ALPHAS = [round(a, 4) for a in np.linspace(0.0, 0.04, 21)]
HISTORICAL_ALPHA = 0.014224751066856332  # notebook cell 72


def load(path: Path = DATA) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    if df.shape != (303, 14):
        raise ValueError(f"Unexpected shape {df.shape}")
    df = df.dropna()
    X = df.drop(columns="hd")
    y = (df["hd"] > 0).astype(int)
    return X, y


def pipeline(alpha: float = 0.0) -> Pipeline:
    enc = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    return Pipeline([("encode", enc),
                     ("tree", DecisionTreeClassifier(random_state=SEED, ccp_alpha=alpha))])


def pruned_search() -> GridSearchCV:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipeline(), {"tree__ccp_alpha": ALPHAS}, cv=cv, scoring="accuracy")


def tree_shape(model) -> dict:
    tree = model.named_steps["tree"] if hasattr(model, "named_steps") else model
    return {"depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves())}


def summarise(name, y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {"model": name, "n_test": int(cm.sum()), "accuracy": float(np.trace(cm) / cm.sum()),
            # rows = true [no disease, disease], cols = predicted
            "confusion_matrix": cm.tolist(),
            "no_disease_correct": f"{cm[0, 0]} of {cm[0].sum()}",
            "disease_correct": f"{cm[1, 1]} of {cm[1].sum()}"}


def historical_replay(X, y) -> dict:
    """Notebook cells 53-77: note that it trained on X, not the one-hot X_encoded."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=SEED)
    full = DecisionTreeClassifier(random_state=SEED).fit(X_tr, y_tr)
    pruned = DecisionTreeClassifier(random_state=SEED, ccp_alpha=HISTORICAL_ALPHA).fit(X_tr, y_tr)
    return {
        "unpruned": {**summarise("Historical replay: unpruned", y_te, full.predict(X_te)), **tree_shape(full)},
        "pruned": {**summarise("Historical replay: pruned, alpha 0.0142", y_te, pruned.predict(X_te)),
                   **tree_shape(pruned)},
        "notebook_reported": {"unpruned": "25 of 42 and 24 of 33", "pruned": "34 of 42 and 28 of 33"},
    }


def held_out(X, y) -> dict:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    full = pipeline().fit(X_tr, y_tr)
    search = pruned_search().fit(X_tr, y_tr)
    best = search.best_estimator_
    return {
        "split": "75/25 stratified, random_state=42",
        "n_train": int(len(y_tr)),
        "chosen_alpha": float(search.best_params_["tree__ccp_alpha"]),
        "results": [
            summarise("Majority class", y_te, dummy.predict(X_te)),
            {**summarise("Unpruned tree", y_te, full.predict(X_te)), **tree_shape(full)},
            {**summarise("Pruned tree (alpha by CV on training rows)", y_te, best.predict(X_te)),
             **tree_shape(best)},
        ],
    }


def repeated_nested_cv(X, y, repeats: int = 5) -> dict:
    scores = {"Majority class": [], "Unpruned tree": [], "Pruned tree": []}
    for r in range(repeats):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + r)
        for tr, te in outer.split(X, y):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
            for name, model in (("Majority class", DummyClassifier(strategy="most_frequent")),
                                ("Unpruned tree", pipeline()),
                                ("Pruned tree", pruned_search())):
                scores[name].append(accuracy_score(yte, model.fit(Xtr, ytr).predict(Xte)))
    out = {}
    for name, s in scores.items():
        a = np.array(s)
        out[name] = {"mean": float(a.mean()), "p05": float(np.percentile(a, 5)),
                     "p95": float(np.percentile(a, 95)), "folds": [float(v) for v in a]}
    return out


def main() -> dict:
    X, y = load()
    out = {
        "dataset": {"rows_after_dropping_missing": int(len(y)), "disease": int(y.sum()),
                    "no_disease": int((y == 0).sum())},
        "historical_replay": historical_replay(X, y),
        "held_out": held_out(X, y),
        "repeated_nested_cv": repeated_nested_cv(X, y),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    h = out["historical_replay"]
    for k in ("unpruned", "pruned"):
        r = h[k]
        print(f"{r['model']:<45} acc={r['accuracy']:.3f} no-HD {r['no_disease_correct']}, "
              f"HD {r['disease_correct']}, depth {r['depth']}, leaves {r['leaves']}")
    print("Held-out alpha:", out["held_out"]["chosen_alpha"])
    for r in out["held_out"]["results"]:
        print(f"{r['model']:<45} acc={r['accuracy']:.3f} no-HD {r['no_disease_correct']}, "
              f"HD {r['disease_correct']}, depth {r.get('depth')}, leaves {r.get('leaves')}")
    for k, v in out["repeated_nested_cv"].items():
        print(f"nested CV {k:<15} mean {v['mean']:.3f}  5-95% {v['p05']:.3f}-{v['p95']:.3f}")
    return out


if __name__ == "__main__":
    main()
