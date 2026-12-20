import numpy as np
import pytest

from lattice.evaluate.uncertainty_report import uncertainty_report


def test_set_coverage():
    out = uncertainty_report(["a", "b", "b"], [[0, 1], [1, 0], [1, 0]],
                             classes=["b", "a"], prediction_sets=[[], ["a"], ["a", "b"]])
    assert out.metrics["accuracy"] == 1
    assert out.reliability.brier_score == 0
    assert out.metrics["coverage"] == pytest.approx(1 / 3)
    assert [g.coverage for g in out.coverage] == [0, 0, 1]


def test_interval_groups_include_boundaries_and_keep_ties():
    out = uncertainty_report([0, 1, 2], [0, 1, 5], intervals=[[0, 0], [0, 1], [3, 4]])
    assert out.metrics["rmse"] == pytest.approx(np.sqrt(3))
    assert out.metrics["mae"] == 1
    assert [(g.count, g.coverage) for g in out.coverage] == [(1, 1), (2, .5)]
    assert not uncertainty_report([3], [3]).coverage


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[2]], [[True, False]], ["1"]])
def test_invalid_sets(bad):
    with pytest.raises(ValueError):
        uncertainty_report([0], [[1, 0]], classes=[0, 1], prediction_sets=bad)


@pytest.mark.parametrize("kwargs", [dict(intervals=[[2, 1]]), dict(n_bins=True),
                                     dict(intervals=[[0, np.inf]]), dict(prediction_sets=[[0]])])
def test_invalid_regression(kwargs):
    with pytest.raises(ValueError):
        uncertainty_report([0], [1], **kwargs)


def test_named_probability_columns_and_membership_mask():
    import pandas as pd

    p = pd.DataFrame({"a": [.4], "b": [.6]})
    with pytest.raises(ValueError, match="columns"):
        uncertainty_report(["a"], p, classes=["b", "a"])
    with pytest.raises(ValueError, match="matrix"):
        uncertainty_report([True], [[.5, .5]], classes=[True, False], prediction_sets=np.array([[True, False]]))


def test_boolean_labels_and_explicit_membership():
    args = ([False, True], [[.1, .9], [.9, .1]])
    mask = [[False, True], [True, False]]
    classes = [False, True]
    with pytest.raises(ValueError, match="Ambiguous"):
        uncertainty_report(*args, classes=classes, prediction_sets=mask)
    out = uncertainty_report(*args, classes=classes, prediction_mask=mask)
    assert out.metrics["coverage"] == 0
    assert out.metrics["mean_size"] == 1
    full = uncertainty_report(*args, classes=classes, prediction_sets=[set(classes), set(classes)])
    assert full.metrics["coverage"] == 1
    assert full.metrics["mean_size"] == 2


@pytest.mark.parametrize("bad", [[[0, 1]], [[True]], [[False, False], [True, True]]])
def test_invalid_mask_shape_or_type(bad):
    with pytest.raises(ValueError):
        uncertainty_report([0], [[.5, .5]], classes=[0, 1], prediction_mask=bad)


def test_mask_requires_aligned_rows_and_columns():
    import pandas as pd

    mask = pd.DataFrame({"a": [True, False], "b": [False, True]})
    args = (pd.Series(["a", "b"]), np.eye(2))
    for bad in (mask.iloc[::-1], mask.iloc[:, ::-1]):
        with pytest.raises(ValueError):
            uncertainty_report(*args, classes=["a", "b"], prediction_mask=bad)
    with pytest.raises(ValueError):
        uncertainty_report(*args, classes=["a", "b"], prediction_mask=mask, prediction_sets=[{"a"}, {"b"}])
