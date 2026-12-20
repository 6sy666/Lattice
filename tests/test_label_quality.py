import numpy as np
import pandas as pd
import pytest

from lattice.evaluate.label_quality import label_quality


def test_margins_and_input_immutability():
    p = np.array([[.1, .8, .1], [1, 0, 0], [.1, .8, .1]])
    saved = p.copy()
    out = label_quality(["b", "c", "b"], p, classes=["c", "a", "b"])
    np.testing.assert_allclose(out.quality, [.15, 1, .15])
    np.testing.assert_array_equal(out.review_order, [0, 2, 1])
    np.testing.assert_array_equal(out.prediction, ["a", "c", "a"])
    np.testing.assert_array_equal(p, saved)
    result = label_quality([3], p[:1], classes=[1, 3, 5], method="self_confidence")
    assert result.quality[0] == .8


def test_residual_scaling():
    out = label_quality([1, 2, 3], [1, 3, 6])
    np.testing.assert_allclose(out.quality, [1, 2 / 3, .4])
    assert label_quality([1], [1]).quality[0] == 1
    assert label_quality([0], [1e308]).quality[0] == .5


@pytest.mark.parametrize("values, classes", [
    ([[.2, .9]], [0, 1]), ([[0, 1]], [0, 0]), ([[1, 0]], [1, 2]),
    ([[1, 0]], None), ([np.inf], None), ([], None), ([[np.nan, 0]], [0, 1]),
])
def test_invalid(values, classes):
    with pytest.raises(ValueError):
        label_quality([0], values, classes=classes)


def test_index_order():
    with pytest.raises(ValueError, match="indices"):
        label_quality(pd.Series([0, 1]), pd.Series([1, 2])[::-1])


def test_misordered_probability_frame():
    p = pd.DataFrame({"b": [.8], "a": [.2]})
    with pytest.raises(ValueError, match="columns"):
        label_quality(["a"], p, classes=["a", "b"])
