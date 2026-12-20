"""Shared member alignment and streaming disagreement for fitted ensembles."""

from typing import NamedTuple

import numpy as np
from scipy.special import entr

from .ensembles import FittedClassifierEnsemble, FittedRegressorEnsemble


class MemberSummary(NamedTuple):
    predictions: np.ndarray
    disagreement: np.ndarray
    weights: np.ndarray
    members: np.ndarray | None
    entropy: np.ndarray | None
    variance: np.ndarray | None


def ensemble_members(ensemble):
    """Read the active members and verify their original class order."""
    if isinstance(ensemble, FittedRegressorEnsemble):
        return ensemble._models, None
    if not isinstance(ensemble, FittedClassifierEnsemble):
        raise TypeError("Supply a fitted classifier or regressor ensemble.")
    members = []
    for model, weight, labels, _ in ensemble._models:
        if not np.array_equal(labels, model.classes_):
            raise ValueError("Member classes changed. Rebuild the ensemble.")
        members.append((model, weight))
    return members, ensemble.classes_.copy()


def member_prediction(model, X, classes) -> np.ndarray:
    """Validate a single member and align its columns to the full class order."""
    if classes is None:
        return FittedRegressorEnsemble([model]).predict(X)
    member = FittedClassifierEnsemble([model])
    probabilities = member.predict_proba(X)
    aligned = np.zeros((len(probabilities), len(classes)))
    aligned[:, np.searchsorted(classes, member.classes_)] = probabilities
    return aligned


def summarize_members(members, X, classes, *, return_members=False) -> MemberSummary:
    """Compute spread on a full ensemble or a subset of active members."""
    weights = np.asarray([weight for _, weight in members], dtype=float)
    weights /= weights.sum()
    outputs = []
    reference = None
    mean = moment = mass = 0.0
    for (model, _), weight in zip(members, weights):
        values = member_prediction(model, X, classes)
        if return_members:
            outputs.append(values)
        if reference is None:
            reference = values
            identical = np.ones(len(values), dtype=bool)
        if classes is not None:
            identical &= (values == reference).all(axis=1)
            mean = mean + weight * values
            moment = moment + weight * entr(values).sum(axis=1)
        else:
            # Center before updating the weighted variance. The raw mean may
            # be unrepresentable even when the deviations are small and exact.
            delta = (values - reference) - mean
            total = mass + weight
            moment = moment + (delta * np.sqrt(weight * (mass / total))) ** 2
            mean = mean + delta * (weight / total)
            mass = total
    stacked = np.stack(outputs, axis=1) if return_members else None
    if not np.isfinite(mean).all() or not np.isfinite(moment).all():
        raise ValueError("Member spread exceeds floating-point range.")
    if classes is not None:
        mean[identical] = reference[identical]
        entropy = entr(mean).sum(axis=1)
        score = np.maximum(entropy - moment, 0)
        # Entropy subtraction can leave a positive rounding error at zero.
        score[identical] = 0
        return MemberSummary(mean, score, weights, stacked, entropy, None)
    variance = moment / mass
    return MemberSummary(reference + mean, np.sqrt(variance), weights, stacked, None, variance)
