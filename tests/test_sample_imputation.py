import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError

from lattice.context.impute import LatticeImputer
from lattice.context.sample_imputation import sample_imputation


def test_conditional_draws_preserve_observations_and_categories():
    train = pd.DataFrame({"x": [1, 2, 3], "label": ["a", "b", "a"], "fixed": 7.})
    imputer = LatticeImputer(columns=["label", "fixed"], classifier=DummyClassifier()).fit(train)
    query = pd.DataFrame({"x": [0, 1, 2], "label": pd.Categorical([None, "z", None]),
                          "fixed": [np.nan, 8., np.nan]}, index=[5, 1, 5])
    before = query.copy()
    out = sample_imputation(imputer, query, random_state=4)
    pd.testing.assert_frame_equal(query, before)
    pd.testing.assert_frame_equal(out, sample_imputation(imputer, query, random_state=4))
    assert out.index.equals(query.index)
    assert out.label.iloc[1] == "z" and not out.label.isna().any()
    np.testing.assert_array_equal(out.fixed, [7, 8, 7])


def test_unselected_columns_and_arrays():
    model = LatticeImputer(columns=[1]).fit([[0., 1.], [1., 1.]])
    out = sample_imputation(model, [[np.nan, np.nan]])
    assert np.isnan(out[0, 0]) and out[0, 1] == 1


def test_bad_schema_and_unfitted():
    with pytest.raises(NotFittedError):
        sample_imputation(LatticeImputer(), [[1]])
    with pytest.raises(ValueError):
        sample_imputation(LatticeImputer().fit([[1]]), [[1, 2]])


def test_bad_probabilities():
    class Bad(DummyClassifier):
        def predict_proba(self, X):
            return np.zeros((len(X), 2))

    imputer = LatticeImputer(columns=[1], categorical_features=[1], classifier=Bad()).fit([[1, 1], [2, 2]])
    with pytest.raises(ValueError):
        sample_imputation(imputer, [[2, np.nan]])
