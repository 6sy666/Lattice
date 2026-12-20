"""Distillation from saved teacher outputs."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/distillation.py

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, is_classifier, is_regressor
from sklearn.utils import _safe_indexing
from sklearn.utils.validation import has_fit_parameter

from .._sklearn._clone import fresh_estimator
from ..data._labels import label_vector
from ..data._supervised import check_rows, check_target_overlap
from ..decisions.reliability import classification_calibration


def distill_predictions(
    student, X, y, predictions, *, classes=None, alpha=0.5, max_expanded_rows=1_000_000,
) -> BaseEstimator:
    """Train a fresh student using a fraction alpha of teacher supervision.

    Supply independent or out-of-fold teacher predictions in row order.
    The origin of cached arrays cannot be verified. Hold back test rows
    from both teacher and student. Regression interpolates point targets.
    Classification needs sample_weight support and explicit probability
    columns. A positive class mass becomes one weighted training row.
    Preprocess features before expansion and keep duplicate rows together
    if doing any additional cross-validation.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a fraction in [0, 1].")
    if isinstance(max_expanded_rows, bool) or not isinstance(max_expanded_rows, Integral) or max_expanded_rows < 1:
        raise ValueError("max_expanded_rows must be a positive integer.")
    check_rows(X, y, predictions)
    check_target_overlap(X, y)
    model = fresh_estimator(student)
    values = np.asarray(predictions, dtype=float)
    target = label_vector(y) if classes is not None else np.asarray(y)
    if target.ndim != 1 or not target.size:
        raise ValueError("Supply one observed target per row.")
    if classes is None:
        if not is_regressor(model) or values.shape != target.shape:
            raise ValueError("Supply a regressor and point predictions or specify classes.")
        target = target.astype(float)
        if not np.isfinite(target).all() or not np.isfinite(values).all():
            raise ValueError("Regression targets and predictions must be finite.")
        return model.fit(X, (1 - alpha) * target + alpha * values)

    if not is_classifier(model) or not has_fit_parameter(model, "sample_weight"):
        raise ValueError("Classification requires a classifier accepting sample_weight.")
    labels = label_vector(classes, name="classes")
    if hasattr(predictions, "columns") and not np.array_equal(predictions.columns, labels):
        raise ValueError("Teacher columns must match classes in order.")
    classification_calibration(target, values, classes=labels, n_bins=1)
    if set(target) != set(labels):
        raise ValueError("Training labels must cover the teacher classes.")
    lookup = {label: j for j, label in enumerate(labels)}
    mass = alpha * (values / values.sum(axis=1, keepdims=True))
    mass[np.arange(len(target)), [lookup[v] for v in target]] += 1 - alpha
    if np.count_nonzero(mass) > max_expanded_rows:
        raise ValueError("Teacher expansion exceeds max_expanded_rows.")
    if not mass.any(axis=0).all():
        raise ValueError("A class has zero training mass.")
    rows, columns = np.nonzero(mass)
    return model.fit(_safe_indexing(X, rows), labels[columns], sample_weight=mass[rows, columns])
