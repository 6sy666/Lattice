import numpy as np
import pandas as pd
import pytest

from lattice.context.kmeans_context import select_kmeans_context


def test_mixed_table_quotas_and_no_mutation():
    X = pd.DataFrame({"x": [1, 2, np.nan, 2] * 3, "y": list("aaabbbcccddd"), "z": np.nan})
    snapshot = X.copy()
    labels = pd.Series([0] * 11 + [1])
    rows = select_kmeans_context(X, max_rows=5, labels=labels)
    assert len(rows) == 5 and rows[-1] == 11 and np.all(np.diff(rows) > 0)
    np.testing.assert_array_equal(rows, select_kmeans_context(X, max_rows=5, labels=labels))
    pd.testing.assert_frame_equal(X, snapshot)
    with pytest.raises(ValueError):
        select_kmeans_context(X, max_rows=1, labels=labels)
    with pytest.raises(ValueError):
        select_kmeans_context(X, max_rows=5, labels=labels[::-1])


@pytest.mark.parametrize("X", [np.ones((7, 2)), pd.DataFrame({"a": ["x"] * 7})])
@pytest.mark.parametrize("size", [1, 3, 9])
def test_duplicate_rows(X, size):
    rows = select_kmeans_context(X, max_rows=size)
    assert len(np.unique(rows)) == len(rows) == min(size, 7)


def test_extremes_and_invalid_inputs():
    assert len(select_kmeans_context([[1e308], [-1e308], [np.nan]], max_rows=2)) == 2
    with pytest.raises(ValueError):
        select_kmeans_context([[np.inf]], max_rows=1)
