"""Classify multiple categorical targets on a shared feature table."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/multioutput.py

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from .._sklearn import LatticeClassifier
from .._sklearn._clone import fresh_estimator
from .._sklearn.sklearn_utils import _get_feature_names, _num_features, validate_data
from ..data._labels import label_vector
from ..data._supervised import check_rows, check_target_overlap

__all__ = ["MultiTargetClassifier"]


def _targets(X: Any, y: Any, sample_weight: Any) -> tuple[list[np.ndarray], tuple[Any, ...] | None]:
    check_rows(X, y, sample_weight)
    check_target_overlap(X, y)
    names = getattr(y, "columns", None)
    if names is not None and (not names.is_unique or names.isna().any()):
        raise ValueError("Target names must be unique and non-missing.")
    values = np.asarray(y, dtype=object)
    if values.ndim != 2 or not all(values.shape):
        raise ValueError("Expected a nonempty two-dimensional target table.")
    columns = [label_vector(column) for column in values.T]
    for column in columns:
        unique_labels(column)
    return columns, None if names is None else tuple(names)


def _weights(sample_weight: Any, n_rows: int) -> np.ndarray | None:
    if sample_weight is None:
        return None
    if np.iscomplexobj(sample_weight):
        raise ValueError("Sample weights must be real-valued.")
    weights = np.asarray(sample_weight, dtype=float)
    if (weights.shape != (n_rows,) or not np.isfinite(weights).all()
            or (weights < 0).any() or not (weights > 0).any()):
        raise ValueError("Expected finite nonnegative weights with positive total.")
    return weights


class MultiTargetClassifier(ClassifierMixin, BaseEstimator):
    """Fit a fresh classifier per target, including non-binary columns.

    Supply a cloneable probability classifier or leave estimator unset for
    LatticeClassifier. Keep every target out of X. All columns must be
    observed. Constant columns use a one-class predictor. A supplied
    classifier must support sample_weight when weights are passed to fit.
    Named target columns can be reordered when scoring.
    """

    def __init__(self, estimator: Any = None):
        self.estimator = estimator

    def fit(self, X: Any, y: Any, *, sample_weight: Any = None, **fit_params: Any) -> MultiTargetClassifier:
        """Fit each target with the same row weights and nonconstant model parameters."""
        columns, names = _targets(X, y, sample_weight)
        weights = _weights(sample_weight, len(columns[0]))
        if getattr(X, "ndim", 2) != 2 or (n_features := _num_features(X)) == 0:
            raise ValueError("Expected a nonempty feature matrix.")
        feature_names = _get_feature_names(X)
        base = LatticeClassifier() if self.estimator is None else self.estimator
        models = []
        for column in columns:
            labels = unique_labels(column)
            constant = len(labels) == 1
            model = DummyClassifier() if constant else fresh_estimator(base)
            if model is base or any(model is old for old in models):
                raise ValueError("Each target requires a fresh classifier.")
            kwargs = {} if constant else dict(fit_params)
            if weights is not None:
                kwargs["sample_weight"] = weights
            model.fit(X, column, **kwargs)
            if (not callable(getattr(model, "predict_proba", None)) or len(model.classes_) != len(labels)
                    or set(model.classes_) != set(labels)):
                raise ValueError("Expected a probability classifier for every target.")
            models.append(model)
        self.n_features_in_ = n_features
        if feature_names is None:
            self.__dict__.pop("feature_names_in_", None)
        else:
            self.feature_names_in_ = feature_names
        self.classes_ = [np.array(m.classes_, copy=True) for m in models]
        self._named_targets_ = names is not None
        self.target_names_ = names if names is not None else tuple(range(len(columns)))
        self.n_observed_ = np.full(len(columns), len(columns[0]), dtype=int)
        self.estimators_ = tuple(models)
        return self

    def predict_proba(self, X: Any) -> list[np.ndarray]:
        """Return one probability matrix per target in classes_ order."""
        check_is_fitted(self, "estimators_")
        validate_data(self, X, reset=False, skip_check_array=True)
        outputs = []
        for model, classes in zip(self.estimators_, self.classes_):
            p = np.asarray(model.predict_proba(X), dtype=float)
            check_consistent_length(p, X)
            if (not np.array_equal(model.classes_, classes) or p.ndim != 2 or p.shape[1] != len(classes)
                    or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
                raise ValueError("Invalid probabilities or changed class order.")
            outputs.append(p)
        return outputs

    def predict(self, X: Any) -> np.ndarray:
        """Preserve each fitted classifier's decision rule and label type."""
        check_is_fitted(self, "estimators_")
        validate_data(self, X, reset=False, skip_check_array=True)
        labels = []
        for model, classes in zip(self.estimators_, self.classes_):
            if not np.array_equal(model.classes_, classes):
                raise ValueError("The fitted class order changed.")
            column = np.asarray(model.predict(X))
            check_consistent_length(X, column)
            if column.ndim != 1 or not np.isin(column, classes).all():
                raise ValueError("Expected one known class per prediction.")
            labels.append(column)
        if len({v.dtype.kind for v in labels}) > 1:
            labels = [v.astype(object) for v in labels]
        return np.column_stack(labels)

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Return exact row accuracy, aligning named targets to training order."""
        check_is_fitted(self, "estimators_")
        columns, names = _targets(X, y, sample_weight)
        if len(columns) != len(self.classes_):
            raise ValueError("Expected the same number of targets as during fit.")
        if names is not None and self._named_targets_:
            by_name = dict(zip(names, columns))
            if set(by_name) != set(self.target_names_):
                raise ValueError("Target names must match training columns.")
            columns = [by_name[name] for name in self.target_names_]
        weights = _weights(sample_weight, len(columns[0]))
        if weights is not None:
            weights = weights / weights.max()
        truth = np.column_stack([c.astype(object) for c in columns])
        matches = (self.predict(X).astype(object) == truth).all(axis=1)
        return float(np.average(matches, weights=weights))

    def _more_tags(self):
        return {"multioutput_only": True, "multioutput": True}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags
