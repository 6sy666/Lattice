"""Conditional prediction on named tables or positional arrays."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/conditional.py

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.utils.validation import check_is_fitted

from ..prediction.distributions import PredictiveDistribution, predict_distribution
from ._columns import as_frame, categorical_columns, fit_column, typed_frame


class ConditionalPredictor(BaseEstimator):
    """Predict one column using only a declared list of observed columns.

    Use the pandas extra. Fit on a separate reference table. Missing targets
    are excluded. Boolean and nonnumeric targets are categorical by default.
    Set categorical_features explicitly for integer codes. Named queries
    only need the given columns. Arrays must retain the original layout.
    """

    def __init__(self, *, target, given, categorical_features=None, classifier=None, regressor=None):
        self.target = target
        self.given = given
        self.categorical_features = categorical_features
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y=None) -> "ConditionalPredictor":
        """Fit a fresh column model on rows with an observed target."""
        table = as_frame(X)
        if isinstance(self.given, (str, bytes)):
            raise ValueError("Supply a sequence of columns.")
        given = pd.Index(self.given)
        if (not len(given) or not given.is_unique or not given.isin(table.columns).all()
                or self.target not in table or self.target in given):
            raise ValueError("Choose distinct known columns excluding the target.")
        categorical = categorical_columns(table, self.categorical_features)
        observed = table[self.target].notna()
        if not observed.any():
            raise ValueError("No observed training targets.")
        features = typed_frame(table.loc[observed].reindex(columns=given), categorical)
        target = table.loc[observed, self.target]
        classification = self.target in categorical
        if not classification and not np.isfinite(target.to_numpy(dtype=float)).all():
            raise ValueError("Regression targets must be finite.")
        classifier, regressor = self.classifier, self.regressor
        if target.nunique() == 1:
            classifier, regressor = DummyClassifier(), DummyRegressor()
        model = fit_column(features, target, classifier, regressor, classification=classification)
        self.model_ = model
        self.given_ = given
        self.categorical_features_ = tuple(categorical)
        self.classes_ = np.array(model.classes_, copy=True) if classification else None
        self.columns_ = table.columns.copy()
        self.named_ = isinstance(X, pd.DataFrame)
        return self

    def _query(self, X):
        check_is_fitted(self, "model_")
        table = as_frame(X)
        if (self.named_ != isinstance(X, pd.DataFrame) or not self.given_.isin(table.columns).all()
                or (not self.named_ and not self.columns_.equals(table.columns))):
            raise ValueError("Provide the conditioning columns in the fitted input format.")
        return typed_frame(table.reindex(columns=self.given_), self.categorical_features_)

    def predict(self, X) -> np.ndarray:
        """Predict labels or point estimates without reading the query target."""
        features = self._query(X)
        return self.model_.predict(features)

    def predict_proba(self, X) -> np.ndarray:
        """Return class probabilities in classes_ order for a categorical target."""
        features = self._query(X)
        if self.classes_ is None or not np.array_equal(self.classes_, self.model_.classes_):
            raise ValueError("Expected a categorical target and unchanged classes.")
        p = np.asarray(self.model_.predict_proba(features), dtype=float)
        if (p.shape != (len(features), len(self.classes_)) or not np.isfinite(p).all()
                or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
            raise ValueError("Expected normalized class probabilities.")
        return p

    def predict_distribution(self, X) -> PredictiveDistribution:
        """Return a predictive distribution for a nonconstant Lattice regression target."""
        features = self._query(X)
        if self.classes_ is not None or not hasattr(self.model_, "model_"):
            raise ValueError("A fitted distributional Lattice regressor is required.")
        return predict_distribution(self.model_, features)
