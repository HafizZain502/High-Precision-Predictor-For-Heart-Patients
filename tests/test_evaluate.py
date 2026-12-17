"""Known-answer checks for evaluate.py (historical educational benchmark)."""
import pytest

import evaluate as ev


@pytest.fixture(scope="module")
def data():
    return ev.load()


def test_rows_and_classes(data):
    X, y = data
    assert len(X) == 297  # 303 rows minus 6 with "?" in ca or thal
    assert int(y.sum()) == 137 and int((y == 0).sum()) == 160
    assert X.isna().sum().sum() == 0


def test_historical_confusion_matrices_replay(data):
    h = ev.historical_replay(*data)
    # Notebook cells 56 and 78
    assert h["unpruned"]["confusion_matrix"] == [[25, 17], [9, 24]]
    assert h["pruned"]["confusion_matrix"] == [[34, 8], [5, 28]]


def test_encoding_happens_inside_the_pipeline():
    p = ev.pipeline()
    assert p.steps[0][0] == "encode" and p.steps[-1][0] == "tree"


def test_alpha_grid_includes_no_pruning():
    assert ev.ALPHAS[0] == 0.0 and max(ev.ALPHAS) == pytest.approx(0.04)


def test_original_plotting_import_is_gone_in_current_sklearn():
    # The notebook imports plot_confusion_matrix, removed in scikit-learn 1.2.
    with pytest.raises(ImportError):
        from sklearn.metrics import plot_confusion_matrix  # noqa: F401
