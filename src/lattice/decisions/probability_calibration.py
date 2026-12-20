"""Post-hoc calibration of saved probability matrices."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/ensemble/calibration.py

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .reliability import classification_calibration


def _logs(probabilities, classes):
    if hasattr(probabilities, "columns"):
        if not probabilities.columns.is_unique or set(probabilities.columns) != set(classes):
            raise ValueError("Probability columns must match the class labels.")
        # Boolean labels passed to .loc would be interpreted as a row of mask values.
        positions = probabilities.columns.get_indexer(classes)
        if (positions < 0).any():
            raise ValueError("Probability columns must match the class labels.")
        probabilities = probabilities.iloc[:, positions]
    p = np.asarray(probabilities, dtype=float)
    if (p.ndim != 2 or p.shape[1] != len(classes) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError("Supply finite, normalized probabilities in class order.")
    return np.log(np.maximum(p, np.finfo(float).eps))


class ProbabilityCalibrator(TransformerMixin, BaseEstimator):
    """Calibrate cached probabilities without retaining a classifier.

    Fit on held-out or out-of-fold probabilities. Evaluate on separate
    rows. For binary Platt scaling the second class gets a fitted intercept
    in addition to a positive slope on log odds. Temperature scaling fits
    a common positive slope for any number of classes.
    """

    def __init__(self, method="temperature"):
        self.method = method

    def fit(self, probabilities, y, *, classes=None) -> "ProbabilityCalibrator":
        """Learn bounded parameters using explicit classes or DataFrame columns."""
        if hasattr(probabilities, "iloc") and hasattr(y, "iloc") and not probabilities.index.equals(y.index):
            raise ValueError("Probability and label indices must match.")
        if classes is None:
            classes = getattr(probabilities, "columns", None)
        labels = np.asarray(classes, dtype=object)
        if (labels.ndim != 1 or len(labels) < 2 or len(set(labels)) != len(labels)
                or any(not np.isscalar(v) or v != v for v in labels)):
            raise ValueError("Specify distinct classes in probability order.")
        if self.method not in ("temperature", "platt") or (self.method == "platt" and len(labels) != 2):
            raise ValueError("Choose temperature or binary platt scaling.")
        logs = _logs(probabilities, labels)
        classification_calibration(y, np.exp(logs), classes=labels, n_bins=1)
        if set(y) != set(labels):
            raise ValueError("Calibration labels must cover all classes.")
        ids = {label: j for j, label in enumerate(labels)}
        truth = np.array([ids[v] for v in y])

        def loss(params):
            scores = logs * params[0]
            scores[:, 1] += params[1]
            return -log_softmax(scores, axis=1)[np.arange(len(truth)), truth].mean()

        intercept = (-30, 30) if self.method == "platt" else (0, 0)
        fit = minimize(loss, [1., 0.], method="L-BFGS-B", bounds=[(.05, 20.), intercept])
        if not fit.success or not np.isfinite(fit.fun) or fit.fun > loss([1., 0.]) + 1e-10:
            raise RuntimeError("Calibration optimization failed.")
        self.temperature_ = float(1 / fit.x[0])
        self.intercept_ = float(fit.x[1])
        self.classes_ = labels.copy()
        return self

    def transform(self, probabilities) -> np.ndarray:
        """Return calibrated probabilities in fitted class order."""
        check_is_fitted(self, "classes_")
        scores = _logs(probabilities, self.classes_) / self.temperature_
        scores[:, 1] += self.intercept_
        return softmax(scores, axis=1)
