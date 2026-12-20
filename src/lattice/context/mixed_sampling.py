"""Autoregressive sampling for mixed numerical and categorical tables."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/unsupervised/model.py

# Algorithm provenance: Prior Labs GmbH, copyright 2025, Apache-2.0.
# https://github.com/PriorLabs/tabpfn-extensions/tree/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions/unsupervised
# Reworked for Lattice classifiers and quantile regressors.

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ..data._labels import label_vector
from ._columns import as_frame, categorical_columns, fit_column, typed_frame


class MixedTabularSampler(BaseEstimator):
    """Generate DataFrames in training column order using the pandas extra.

    Fit on training rows only. Pass categorical_features to include integer
    codes. Nonconstant columns after the first use the preceding columns
    as predictors. Reorder before fitting to change the factorization.
    Synthetic rows can reproduce training records and carry no privacy
    guarantee. Check domain constraints before use.
    """

    def __init__(self, *, categorical_features=None, classifier=None, regressor=None, n_quantiles=64):
        self.categorical_features = categorical_features
        self.classifier = classifier
        self.regressor = regressor
        self.n_quantiles = n_quantiles

    def fit(self, X, y=None) -> "MixedTabularSampler":
        """Fit each conditional on rows where its target is observed."""
        frame = as_frame(X)
        if isinstance(self.n_quantiles, bool) or not isinstance(self.n_quantiles, Integral) or self.n_quantiles < 2:
            raise ValueError("n_quantiles must be an integer at least 2.")
        categorical = categorical_columns(frame, self.categorical_features)
        frame = typed_frame(frame, categorical)
        models, marginals = {}, {}
        for j, key in enumerate(frame.columns):
            observed = frame[key].notna()
            labels = frame.loc[observed, key]
            if labels.empty or (key not in categorical and not np.isfinite(labels).all()):
                raise ValueError("Every column needs observed values and numeric targets must be finite.")
            if j == 0 or labels.nunique() == 1:
                marginals[key] = label_vector(labels) if key in categorical else labels.to_numpy(copy=True)
                continue
            models[key] = fit_column(
                frame.loc[observed].iloc[:, :j], labels, self.classifier, self.regressor,
                classification=key in categorical,
            )
        self.columns_ = frame.columns.copy()
        self.categorical_features_ = tuple(categorical)
        self.models_ = models
        self.marginals_ = marginals
        self.levels_ = (np.arange(self.n_quantiles) + .5) / self.n_quantiles
        return self

    def generate(self, n_samples: int, *, random_state=None) -> pd.DataFrame:
        """Draw independent rows with seeded marginal and conditional draws."""
        check_is_fitted(self, "models_")
        if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer.")
        rng = np.random.default_rng(random_state)
        result = pd.DataFrame(index=pd.RangeIndex(n_samples))
        for key in self.columns_:
            if key in self.marginals_:
                values = rng.choice(self.marginals_[key], size=n_samples)
            elif key in self.categorical_features_:
                model = self.models_[key]
                p = np.asarray(model.predict_proba(result), dtype=float)
                if (p.shape != (n_samples, len(model.classes_)) or (p < 0).any()
                        or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1)):
                    raise ValueError("Expected normalized probabilities.")
                cumulative = p.cumsum(axis=1)
                cumulative /= cumulative[:, -1:]
                indices = (rng.random((n_samples, 1)) >= cumulative).sum(axis=1)
                values = np.asarray(model.classes_)[indices]
            else:
                quantiles = self.models_[key].predict(result, output_type="quantiles", alphas=self.levels_.tolist())
                quantiles = np.asarray(quantiles, dtype=float)
                if quantiles.shape != (n_samples, len(self.levels_)) or not np.isfinite(quantiles).all():
                    raise ValueError("Expected a finite quantile matrix.")
                values = quantiles[np.arange(n_samples), rng.integers(len(self.levels_), size=n_samples)]
            result[key] = pd.Categorical(values) if key in self.categorical_features_ else values
        return result
