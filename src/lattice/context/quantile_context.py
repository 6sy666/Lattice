"""Training-only support selection for regression."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/selection.py

from numbers import Integral, Real

import numpy as np

from .context import select_context_indices


def select_quantile_context(y, *, max_rows: int, n_bins: int = 10, random_state=42) -> np.ndarray:
    """Select sorted positions without replacement from training targets.

    Compute cut points separately inside each training fold. Tied values
    stay together. Reserve one row per occupied bin, then use Lattice's
    proportional allocation over remaining capacity. Constant targets
    reduce to a uniform sample.
    """
    for value in (max_rows, n_bins):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError("max_rows and n_bins must be positive integers.")
    # Order statistics need comparisons only. A float cast can merge adjacent integers.
    values = np.asarray(y)
    if values.dtype.kind not in "iuf" or (values.dtype.kind == "f" and not isinstance(y, np.ndarray)):
        values = np.asarray(y, dtype=object)
    if values.ndim != 1 or not values.size:
        raise ValueError("Supply a nonempty vector of finite training targets.")
    if values.dtype.kind == "O":
        valid = all(isinstance(v, Integral) or (isinstance(v, Real) and np.isfinite(v)) for v in values)
    else:
        valid = np.isfinite(values).all()
    if not valid:
        raise ValueError("Supply a nonempty vector of finite training targets.")
    if len(values) <= max_rows:
        return np.arange(len(values))
    count = int(min(n_bins, max_rows))
    ranks = (np.arange(1, count) * len(values) - 1) // count
    cuts = np.sort(values)[ranks]
    groups = np.searchsorted(cuts, values)
    return select_context_indices(groups, max_rows=max_rows, stratify=True, random_state=random_state)
