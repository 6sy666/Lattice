"""Disagreement between independently fitted predictors."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/ensemble/disagreement.py

from dataclasses import dataclass

import numpy as np

from ._spread import ensemble_members, summarize_members


@dataclass(frozen=True)
class EnsembleDisagreement:
    """Pooled probabilities or means and one disagreement score per row."""

    predictions: np.ndarray
    disagreement: np.ndarray
    weights: np.ndarray
    classes: np.ndarray | None
    members: np.ndarray | None
    ensemble_entropy: np.ndarray | None
    variance: np.ndarray | None


def predict_disagreement(ensemble, X, *, return_members=False) -> EnsembleDisagreement:
    """Measure spread across positive-weight models, calling each once.

    For classification the score is the weighted Jensen-Shannon divergence
    in nats. For regression it is the population standard deviation of
    point estimates, excluding within-model noise. Optional member outputs
    use axis 1 for models and the pooled class order for probabilities.
    """
    members, classes = ensemble_members(ensemble)
    result = summarize_members(members, X, classes, return_members=return_members)
    return EnsembleDisagreement(
        result.predictions, result.disagreement, result.weights, classes,
        result.members, result.entropy, result.variance,
    )
