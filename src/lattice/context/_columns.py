"""Shared table conversion and isolated fitting for conditional models."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from .._sklearn import LatticeClassifier, LatticeRegressor
from .._sklearn._clone import fresh_estimator
from ..data._labels import label_vector
from .impute import LatticeImputer

# Keep arrays, DataFrames and categorical encodings consistent with imputation.
as_frame = LatticeImputer._frame
typed_frame = LatticeImputer._typed


def categorical_columns(frame: pd.DataFrame, requested) -> tuple:
    if requested is None:
        return tuple(
            name for name, dtype in frame.dtypes.items()
            if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
        )
    columns = pd.Index(requested)
    if not columns.is_unique or not columns.isin(frame.columns).all():
        raise ValueError("Supply unique categorical columns present in the reference table.")
    return tuple(columns)


def fit_column(features, target, classifier, regressor, *, classification: bool) -> BaseEstimator:
    """Fit an independent conditional and verify the fitted class vocabulary."""
    template = classifier if classification else regressor
    if template is None:
        model = LatticeClassifier() if classification else LatticeRegressor()
    else:
        model = fresh_estimator(template)
    values = label_vector(target) if classification else np.asarray(target, dtype=float)
    model.fit(features, values)
    if classification:
        classes = np.asarray(getattr(model, "classes_", None))
        if (classes.ndim != 1 or len(set(classes)) != len(classes) or set(classes) != set(values)
                or not callable(getattr(model, "predict_proba", None))):
            raise ValueError("The classifier must preserve the observed classes and provide probabilities.")
    return model
