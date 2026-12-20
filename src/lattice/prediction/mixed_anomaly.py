"""Conditional density scores for complete mixed tables."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/unsupervised/model.py

# Algorithm provenance: Prior Labs GmbH, copyright 2025, Apache-2.0.
# https://github.com/PriorLabs/tabpfn-extensions/tree/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions/unsupervised
# Uses Lattice quantile densities and a fitted mixture of chain orders.

from numbers import Integral

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ..context._columns import as_frame, categorical_columns, fit_column, typed_frame
from ..data._labels import label_vector


class MixedAnomalyDetector(BaseEstimator):
    """Rank complete rows by log mean density over random column orders.

    Fit only on typical training rows. Each order requires up to one model
    per column. Numeric roots use Gaussian marginals and numeric conditionals
    require a Lattice regressor. Categorical roots use empirical frequencies.
    Pass categorical_features to include integer codes. Scores depend on
    feature units and are comparable only within a fitted detector. Unseen
    categories and violations of constant fields have score minus infinity.
    """

    def __init__(self, *, classifier=None, regressor=None, categorical_features=None,
                 n_orders=1, random_state=42):
        self.classifier = classifier
        self.regressor = regressor
        self.categorical_features = categorical_features
        self.n_orders = n_orders
        self.random_state = random_state

    @staticmethod
    def _typed(frame, categorical):
        table = typed_frame(frame, categorical)
        numeric = table.drop(columns=list(categorical))
        if table.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("Expected complete rows with finite numeric columns.")
        return table

    def fit(self, X, y=None) -> "MixedAnomalyDetector":
        """Fit conditional chains on a complete reference table using pandas."""
        if isinstance(self.n_orders, bool) or not isinstance(self.n_orders, Integral) or self.n_orders < 1:
            raise ValueError("n_orders must be a positive integer.")
        frame = as_frame(X)
        categorical = categorical_columns(frame, self.categorical_features)
        table = self._typed(frame, categorical)
        rng = np.random.default_rng(self.random_state)
        chains = []
        constants = {c: table[c].iloc[0] for c in table if table[c].nunique() == 1}
        levels = {c: np.unique(label_vector(table[c])) for c in categorical}
        for _ in range(self.n_orders):
            order = [c for c in table.columns[rng.permutation(table.shape[1])] if c not in constants]
            chain = []
            for j, column in enumerate(order):
                target = table[column]
                parents = order[:j]
                if not parents:
                    if column in categorical:
                        model = target.value_counts(normalize=True).to_dict()
                    else:
                        model = (target.mean(), target.std(ddof=0))
                        if not np.isfinite(model).all() or model[1] <= 0:
                            raise ValueError("Invalid marginal scale.")
                else:
                    model = fit_column(
                        table[parents], target, self.classifier, self.regressor,
                        classification=column in categorical,
                    )
                chain.append((column, parents, model))
            chains.append(chain)
        self.columns_ = frame.columns.copy()
        self.constants_ = constants
        self.levels_ = levels
        self.chains_ = chains
        return self

    @torch.inference_mode()
    def score_samples(self, X) -> np.ndarray:
        """Return one log density per row. Lower scores indicate unusual rows."""
        check_is_fitted(self, "chains_")
        frame = as_frame(X)
        if not frame.columns.equals(self.columns_):
            raise ValueError("Query columns must match training order.")
        table = self._typed(frame, self.levels_)
        valid = np.ones(len(table), dtype=bool)
        for col, value in self.constants_.items():
            valid &= table[col].to_numpy() == value
        for col, levels in self.levels_.items():
            valid &= table[col].isin(levels).to_numpy()
        result = np.full(len(table), -np.inf)
        if not valid.any():
            return result
        table = table.loc[valid]
        scores = np.zeros((len(self.chains_), len(table)))
        for chain, score in zip(self.chains_, scores):
            for column, parents, model in chain:
                values = table[column].to_numpy()
                if column in self.levels_:
                    if parents:
                        p = np.asarray(model.predict_proba(table[parents]), dtype=float)
                        if (p.shape != (len(table), len(model.classes_)) or (p < 0).any()
                                or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1)):
                            raise ValueError("Invalid conditional probabilities.")
                        lookup = {label: j for j, label in enumerate(model.classes_)}
                        if set(lookup) != set(self.levels_[column]):
                            raise ValueError("Conditional classes changed. Refit the detector.")
                        mass = p[np.arange(len(table)), [lookup[v] for v in values]]
                    else:
                        mass = [model[v] for v in values]
                    with np.errstate(divide="ignore"):
                        score += np.log(mass)
                elif not parents:
                    score += norm.logpdf(values, *model)
                else:
                    raw = model.predict(table[parents], output_type="raw_quantiles")
                    distribution = model.model_.quantile_dist(torch.as_tensor(raw, dtype=torch.float32))
                    density = distribution.log_prob(torch.tensor(values, dtype=torch.float32))
                    if density.shape != (len(table),) or torch.isnan(density).any() or torch.isposinf(density).any():
                        raise ValueError("Invalid conditional density.")
                    score += density.numpy()
        result[valid] = logsumexp(scores, axis=0) - np.log(len(scores))
        return result
