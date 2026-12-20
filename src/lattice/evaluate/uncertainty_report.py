"""Reliability and empirical coverage on independent evaluation data."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/uncertainty/report.py

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..decisions.reliability import CalibrationReport, classification_calibration


@dataclass(frozen=True)
class CoverageGroup:
    """Observed size or width range, row count and empirical coverage."""

    minimum: float
    maximum: float
    count: int
    coverage: float


@dataclass(frozen=True)
class UncertaintyReport:
    """Overall metrics, optional reliability bins and nonempty coverage groups."""

    metrics: dict[str, float]
    reliability: CalibrationReport | None
    coverage: tuple[CoverageGroup, ...]


def uncertainty_report(y, predictions, *, classes=None, prediction_sets=None,
                       prediction_mask=None, intervals=None, n_bins=10) -> UncertaintyReport:
    """Summarize held-out predictions on rows excluded from fitting and calibration.

    Pass probabilities with classes in column order and optional label sets
    from predict_sets. For Boolean classes use explicit sets of labels or
    pass a Boolean membership matrix as prediction_mask. For regression
    pass point predictions and optional (n_rows, 2) bounds. Equal widths
    stay together. Group coverage is descriptive and does not imply
    a conditional coverage guarantee.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    indices = [v.index for v in (y, predictions, intervals, prediction_sets, prediction_mask)
               if hasattr(getattr(v, "index", None), "equals")]
    if any(not idx.equals(indices[0]) for idx in indices):
        raise ValueError("Indices must match in order.")
    values = np.asarray(predictions, dtype=float)
    if classes is not None:
        if intervals is not None:
            raise ValueError("Intervals require regression predictions.")
        labels = np.asarray(classes, dtype=object)
        if hasattr(predictions, "columns") and not np.array_equal(predictions.columns, labels):
            raise ValueError("Probability columns must match classes in order.")
        if labels.ndim != 1 or any(not np.isscalar(label) or label != label for label in labels):
            raise ValueError("Provide observed class labels.")
        report = classification_calibration(y, values, classes=labels, n_bins=n_bins)
        actual = np.asarray(y, dtype=object)
        metrics = dict(accuracy=float(np.mean(labels[values.argmax(axis=1)] == actual)),
                       log_loss=report.log_loss, brier=report.brier_score,
                       ece=report.expected_calibration_error, mce=report.maximum_calibration_error)
        if prediction_mask is not None:
            if prediction_sets is not None:
                raise ValueError("Choose either label sets or a membership mask.")
            if hasattr(prediction_mask, "columns") and not np.array_equal(prediction_mask.columns, labels):
                raise ValueError("Membership columns must match classes in order.")
            mask = np.asarray(prediction_mask)
            if mask.dtype.kind != "b" or mask.shape != values.shape:
                raise ValueError("Supply a Boolean mask with the same shape as the probabilities.")
            prediction_sets = [set(labels[row]) for row in mask]
        if prediction_sets is None:
            return UncertaintyReport(metrics, report, ())
        if hasattr(prediction_sets, "ndim") and prediction_sets.ndim == 2:
            raise ValueError("Use predict_sets label collections instead of a membership matrix.")
        known = set(labels)
        sets = []
        boolean_labels = all(isinstance(label, (bool, np.bool_)) for label in labels)
        possible_mask = boolean_labels
        for row in prediction_sets:
            if isinstance(row, (str, bytes)) or np.isscalar(row):
                raise ValueError("Supply collections of labels, one per row.")
            items = list(row)
            if any(isinstance(item, (bool, np.bool_)) != boolean_labels for item in items):
                raise ValueError("Use labels of the fitted type or supply prediction_mask.")
            if isinstance(row, (set, frozenset)) or len(items) != len(labels):
                possible_mask = False
            if len(set(items)) != len(items) or not known.issuperset(items):
                raise ValueError("Each set must contain distinct known labels.")
            sets.append(set(items))
        if len(sets) != len(actual):
            raise ValueError("Expected one set per row.")
        if possible_mask:
            raise ValueError("Ambiguous Boolean rows. Use sets of labels or supply prediction_mask.")
        hit = np.array([v in items for v, items in zip(actual, sets)])
        size = groups = np.array([len(items) for items in sets])
        metrics.update(mean_size=float(size.mean()), empty_rate=float((size == 0).mean()),
                       singleton_rate=float((size == 1).mean()))
    else:
        if prediction_sets is not None or prediction_mask is not None:
            raise ValueError("Prediction sets require classification probabilities.")
        report = None
        actual = np.asarray(y, dtype=float)
        if actual.ndim != 1 or not actual.size or actual.shape != values.shape:
            raise ValueError("Supply matching nonempty vectors.")
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.abs(values - actual)
        if not np.isfinite(error).all():
            raise ValueError("Expected finite errors.")
        scale = float(error.max()) or 1.0
        metrics = dict(mae=float((error / scale).mean() * scale),
                       rmse=float(np.sqrt(np.mean((error / scale) ** 2)) * scale))
        if intervals is None:
            return UncertaintyReport(metrics, report, ())
        bounds = np.asarray(intervals, dtype=float)
        if bounds.shape != (len(actual), 2):
            raise ValueError("Supply lower and upper bounds per row.")
        lower, upper = bounds.T
        with np.errstate(over="ignore", invalid="ignore"):
            size = upper - lower
        if not np.isfinite(size).all() or (size < 0).any():
            raise ValueError("Interval widths must be finite and nonnegative.")
        hit = (lower <= actual) & (actual <= upper)
        max_width = float(size.max()) or 1.0
        metrics["mean_width"] = float((size / max_width).mean() * max_width)
        tolerance = 4 * np.finfo(float).eps * np.abs(bounds).max(axis=1)
        groups = np.zeros(len(size), dtype=int)
        if (size - tolerance).max() > (size + tolerance).min():
            order = np.searchsorted(np.sort(size), size)
            groups = order * min(n_bins, len(size)) // len(size)
    metrics["coverage"] = float(hit.mean())
    rows = []
    for key in np.unique(groups):
        mask = groups == key
        rows.append(CoverageGroup(float(size[mask].min()), float(size[mask].max()),
                                  int(mask.sum()), float(hit[mask].mean())))
    return UncertaintyReport(metrics, report, tuple(rows))
