import numpy as np
import pytest

from lattice.context.quantile_context import select_quantile_context


def test_exact_bins_and_reproducibility():
    y = np.arange(100)[::-1]
    rows = select_quantile_context(y, max_rows=5, n_bins=10)
    np.testing.assert_array_equal(y[rows] // 20, [4, 3, 2, 1, 0])
    np.testing.assert_array_equal(rows, select_quantile_context(y, max_rows=5, n_bins=10))


@pytest.mark.parametrize("targets", [[1] * 8, [0] * 7 + [1], [-1e308, 1e308] * 4])
@pytest.mark.parametrize("budget", [1, 3, 8, 20])
def test_ties_and_budget(targets, budget):
    rows = select_quantile_context(targets, max_rows=budget)
    assert len(rows) == min(budget, len(targets))
    assert np.all(np.diff(rows) > 0)


@pytest.mark.parametrize("targets, size", [([], 1), ([0, np.inf], 1), ([[1]], 1), ([1], True), ([1], 0)])
def test_invalid(targets, size):
    with pytest.raises(ValueError):
        select_quantile_context(targets, max_rows=size)


@pytest.mark.parametrize("offset", [2**60, 2**63, -(2**60)])
def test_adjacent_large_integer_bins(offset):
    y = np.array([offset] * 50 + [offset + 1] * 50)
    rows = select_quantile_context(y, max_rows=2, n_bins=2, random_state=1)
    assert set(y[rows]) == {offset, offset + 1}
