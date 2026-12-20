"""Stochastic completions from a fitted LatticeImputer."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/unsupervised/model.py

# Algorithm provenance: Prior Labs GmbH, copyright 2025, Apache-2.0.
# https://github.com/PriorLabs/tabpfn-extensions/tree/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions/unsupervised
# Reuses trained LatticeImputer models without refitting on query rows.

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from ..prediction.distributions import predict_distribution
from .impute import LatticeImputer


def sample_imputation(imputer: LatticeImputer, X, *, random_state=None):
    """Draw missing cells in fitted column order, conditioning on earlier draws.

    Fit the imputer only on training data. Select columns explicitly at
    fit time if they are complete in training but missing in queries.
    Each call returns a fresh table. Change the seed for a different draw.
    This ordered pass does not guarantee a joint posterior sample. Columns
    fitted as constants use the same fallback as deterministic transform.
    """
    check_is_fitted(imputer, "columns_")
    frame = imputer._frame(X)
    if not frame.columns.equals(imputer.input_columns_):
        raise ValueError("Columns must match training order.")
    result = frame.copy()
    rng = np.random.default_rng(random_state)
    for key in imputer.columns_:
        missing = frame[key].isna().to_numpy()
        count = int(missing.sum())
        if not count:
            continue
        categorical = key in imputer.categorical_features_
        if key in imputer.constants_:
            draws = np.repeat(imputer.constants_[key], count)
        else:
            model = imputer.models_[key]
            features = imputer._typed(result.loc[missing].drop(columns=key), imputer.categorical_features_)
            if categorical:
                p = np.asarray(model.predict_proba(features), dtype=float)
                classes = np.asarray(model.classes_)
                if (p.shape != (count, len(classes)) or not np.isfinite(p).all()
                        or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
                    raise ValueError("Expected one probability vector per missing cell.")
                cumulative = p.cumsum(axis=1)
                cumulative /= cumulative[:, -1:]
                draws = classes[(rng.random((count, 1)) >= cumulative).sum(axis=1)]
            else:
                distribution = predict_distribution(model, features)
                draws = distribution.sample(1, random_state=rng)[:, 0]
        if np.shape(draws) != (count,) or pd.isna(draws).any():
            raise ValueError("Expected an observed draw per missing cell.")
        column = result[key].copy()
        if not categorical:
            if not np.isfinite(draws).all():
                raise ValueError("Numeric draws must be finite.")
            column = pd.to_numeric(column).astype(float)
        elif isinstance(column.dtype, pd.CategoricalDtype):
            new = pd.Index(draws).difference(column.cat.categories)
            column = column.cat.add_categories(new)
        elif pd.api.types.is_object_dtype(column.dtype) or pd.api.types.is_numeric_dtype(column.dtype):
            column = column.astype(object)
        column.iloc[np.flatnonzero(missing)] = draws
        result[key] = column
    return result if isinstance(X, pd.DataFrame) else result.to_numpy()
