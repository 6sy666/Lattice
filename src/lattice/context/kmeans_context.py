"""Diverse training contexts selected from occupied clusters."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/selection.py

import numpy as np
from scipy.sparse import hstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length

from .context import select_context_indices


def _features(X):
    if hasattr(X, "select_dtypes"):
        import pandas as pd

        if not X.columns.is_unique:
            raise ValueError("Training columns must be unique.")
        numeric = X.select_dtypes(include=np.number)
        categorical = X.drop(columns=numeric.columns)
        values = numeric.to_numpy(dtype=float, na_value=np.nan, copy=True)
        if categorical.shape[1]:
            codes = np.column_stack([pd.factorize(categorical[key])[0] for key in categorical])
            encoded = OneHotEncoder(max_categories=64).fit_transform(codes)
            if not values.shape[1]:
                return encoded
    else:
        categorical = None
        values = np.array(X, dtype=float, copy=True)
    if values.ndim != 2 or not values.shape[1] or np.isinf(values).any():
        raise ValueError("Provide a numeric matrix or mixed DataFrame without infinities.")
    scale = np.fmax.reduce(np.abs(values), axis=0, initial=0)
    values /= np.where(scale > 0, scale, 1)
    values[:, np.isnan(values).all(axis=0)] = 0
    rows, cols = np.where(np.isnan(values))
    values[rows, cols] = np.nanmedian(values, axis=0)[cols]
    scaled = StandardScaler().fit_transform(values)
    if categorical is not None and categorical.shape[1]:
        return hstack([scaled, encoded], format="csr")
    return scaled


def select_kmeans_context(X, *, max_rows: int, labels=None, random_state=42) -> np.ndarray:
    """Select sorted training positions without replacement.

    Pass only training features. Supply class labels to guarantee at least
    one row per class. Standardization, median filling and one-hot encoding
    of nonnumeric DataFrame columns are used only for clustering. Sample
    one row per occupied cluster and fill unused slots without replacement.
    """
    rng = check_random_state(random_state)
    if labels is not None:
        check_consistent_length(X, labels)
        if hasattr(X, "iloc") and hasattr(labels, "iloc") and not X.index.equals(labels.index):
            raise ValueError("Training indices must match.")
        unique_labels(labels)
    groups = np.zeros(len(X), dtype=int) if labels is None else np.asarray(labels)
    sample = select_context_indices(groups, max_rows=max_rows, stratify=True, random_state=rng)
    features = _features(X)
    selected = []
    for label in np.unique(groups):
        rows = np.flatnonzero(groups == label)
        count = np.count_nonzero(groups[sample] == label)
        if count == len(rows):
            selected.extend(rows)
            continue
        rows = rng.permutation(rows)
        if count == 1:
            selected.append(rows[0])
            continue
        km = MiniBatchKMeans(n_clusters=min(512, count), random_state=rng, n_init=1)
        assignments = km.fit_predict(features[rows])
        _, first = np.unique(assignments, return_index=True)
        keep = np.zeros(len(rows), dtype=bool)
        keep[first] = True
        keep[np.flatnonzero(~keep)[:count - len(first)]] = True
        selected.extend(rows[keep])
    return np.sort(selected)
