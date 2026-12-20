"""Two-stage inference for a sequence of fitted models."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/ensemble/adaptive.py

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from sklearn.utils import _safe_indexing

from ._spread import member_prediction, summarize_members
from .ensembles import FittedClassifierEnsemble, _weighted_estimators


@dataclass(frozen=True)
class AdaptivePrediction:
    """Final predictions and first-stage routing decisions in original order."""

    predictions: np.ndarray
    routed: np.ndarray
    disagreement: np.ndarray
    probabilities: np.ndarray | None
    classes: np.ndarray | None


def predict_adaptive(estimators, X, *, first_stage, weights=None, fraction=None,
                     threshold=None, random_state=0) -> AdaptivePrediction:
    """Run trailing models on selected rows only, reusing leading predictions.

    Count zero weights when specifying the split. Fitted classifiers expose
    classes_ and use Jensen-Shannon divergence in nats. Regressors use
    population standard deviation. A single active leader has zero spread.
    With no active trailing member, no rows are routed.
    Use either a strict threshold tuned on separate validation data or a
    batch fraction rounded to the nearest even integer at ties. Fractional
    routing depends on the query batch and uses random_state to break ties.
    """
    models = tuple(estimators)
    if (isinstance(first_stage, bool) or not isinstance(first_stage, Integral)
            or not 0 < first_stage < len(models)):
        raise ValueError("first_stage must split the models into two nonempty stages.")
    if (fraction is None) == (threshold is None):
        raise ValueError("Choose exactly one routing policy.")
    cutoff = threshold if fraction is None else fraction
    if (isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not np.isfinite(cutoff)
            or cutoff < 0 or (fraction is not None and fraction > 1)):
        raise ValueError("Expected a finite nonnegative cutoff or fraction in [0, 1].")
    indexed = _weighted_estimators(enumerate(models), weights)
    active = [(model, weight) for (_, model), weight in indexed]
    split = sum(index < first_stage for (index, _), _ in indexed)
    if not split:
        raise ValueError("At least one leading weight must be positive.")
    classification = hasattr(active[0][0], "classes_")
    if any(hasattr(model, "classes_") != classification for model, _ in active):
        raise ValueError("All active members must have the same task.")
    classes = FittedClassifierEnsemble(models, weights=weights).classes_ if classification else None
    leading = active[:split]
    result = summarize_members(leading, X, classes)
    pooled, score = result.predictions, result.disagreement
    if split == len(active):
        routed = np.zeros(len(score), dtype=bool)
    elif fraction is None:
        routed = score > threshold
    else:
        routed = np.zeros(len(pooled), dtype=bool)
        order = np.lexsort((np.random.default_rng(random_state).random(len(score)), -score))
        routed[order[:round(len(score) * fraction)]] = True
    if routed.any():
        subset = _safe_indexing(X, np.flatnonzero(routed))
        pooled[routed] *= sum(weight for _, weight in active[:split])
        for model, weight in active[split:]:
            pooled[routed] += weight * member_prediction(model, subset, classes)
    if classification:
        return AdaptivePrediction(classes[pooled.argmax(axis=1)], routed, score, pooled, classes)
    return AdaptivePrediction(pooled, routed, score, None, None)
