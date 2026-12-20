"""Label review scores from held-out predictions."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/uncertainty/quality.py

from dataclasses import dataclass

import numpy as np

from ..decisions.reliability import classification_calibration


@dataclass(frozen=True)
class LabelQuality:
    """Scores in input order and stable row positions for review, lowest first."""

    quality: np.ndarray
    prediction: np.ndarray
    review_order: np.ndarray
    absolute_error: np.ndarray | None = None
    self_confidence: np.ndarray | None = None
    margin: np.ndarray | None = None


def label_quality(y, predictions, *, classes=None, method=None) -> LabelQuality:
    """Rank observations for manual review without changing any labels.

    Use independent or out-of-fold predictions. In-sample scores can hide
    memorized mistakes. Scores are relative diagnostics, not probabilities of
    correct labeling. Supply classes in probability-column order for
    classification (normalized margin or self_confidence). Regression uses
    the median positive absolute residual as its reference error.
    """
    if (hasattr(getattr(y, "index", None), "equals") and hasattr(predictions, "iloc")
            and not y.index.equals(predictions.index)):
        raise ValueError("Target and prediction indices must match.")
    values = np.asarray(predictions, dtype=float)
    if classes is None:
        target = np.asarray(y, dtype=float)
        if method not in (None, "residual") or values.shape != target.shape or values.ndim != 1 or not len(values):
            raise ValueError("Regression needs matching vectors and the residual method.")
        with np.errstate(over="ignore", invalid="ignore"):
            errors = np.abs(values - target)
        if not np.isfinite(errors).all():
            raise ValueError("Residuals must be finite.")
        positive = errors[errors > 0]
        quality = np.ones_like(errors)
        if positive.size:
            scale = np.quantile(positive, 0.5)
            with np.errstate(over="ignore"):
                quality = 1 / (1 + errors / scale)
        return LabelQuality(quality, values.copy(), np.argsort(quality, kind="stable"), absolute_error=errors)

    if method not in (None, "margin", "self_confidence"):
        raise ValueError("Choose margin or self_confidence.")
    labels = np.asarray(classes, dtype=object)
    if hasattr(predictions, "columns") and not np.array_equal(predictions.columns, labels):
        raise ValueError("Probability columns must match classes in order.")
    classification_calibration(y, values, classes=labels, n_bins=1)
    if any(v is None or not np.isscalar(v) or v != v for v in labels):
        raise ValueError("Class labels must be observed.")
    columns = {label: i for i, label in enumerate(labels)}
    index = np.arange(len(values)), [columns[v] for v in y]
    confidence = values[index]
    others = values.copy()
    others[index] = -np.inf
    margin = confidence - others.max(axis=1)
    quality = confidence if method == "self_confidence" else (1 + margin) / 2
    return LabelQuality(quality, labels[values.argmax(axis=1)], np.argsort(quality, kind="stable"),
                        self_confidence=confidence, margin=margin)
