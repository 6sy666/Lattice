import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier

from lattice.context.mixed_sampling import MixedTabularSampler


class Quantiles(BaseEstimator):
    def fit(self, X, y):
        self.columns_ = list(X.columns)
        return self

    def predict(self, X, *, output_type, alphas):
        assert list(X.columns) == self.columns_
        return np.tile(alphas, (len(X), 1))


def test_chain_no_future_features_and_repeatability():
    frame = pd.DataFrame({"x": [0, 1, 0, 1], "y": ["a", "b", None, "b"],
                          "z": [1, 2, 3, 4], "constant": 7})
    sampler = MixedTabularSampler(classifier=DecisionTreeClassifier(), regressor=Quantiles()).fit(frame)
    assert list(sampler.models_["y"].feature_names_in_) == ["x"]
    assert sampler.models_["z"].columns_ == ["x", "y"]
    out = sampler.generate(30, random_state=0)
    pd.testing.assert_frame_equal(out, sampler.generate(30, random_state=0))
    assert (out.constant == 7).all() and out.z.between(0, 1).all()
    assert ((out.y == "a") == (out.x == 0)).all()


@pytest.mark.parametrize("values", [[[np.nan]], [[np.inf]], [], [[1, np.nan], [2, np.nan]]])
def test_invalid_table(values):
    with pytest.raises(ValueError):
        MixedTabularSampler().fit(values)


@pytest.mark.parametrize("size", [0, True, -1, 1.5])
def test_bad_sample_size(size):
    with pytest.raises(ValueError):
        MixedTabularSampler().fit([[1]]).generate(size)


def test_no_lossy_labels_or_frozen_preprocessing():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    class Frozen(StandardScaler):
        def __sklearn_clone__(self):
            return self

    def fit(frame, classifier):
        return MixedTabularSampler(classifier=classifier).fit(frame)

    frame = pd.DataFrame({"x": [1, 2, 3, 4], "label": [1, "1", 2, "2"]})
    with pytest.raises(ValueError, match="types"):
        fit(frame, DecisionTreeClassifier())
    pipeline = make_pipeline(Frozen().fit(frame[["x"]]), DecisionTreeClassifier())
    with pytest.raises(ValueError, match="frozen"):
        fit(frame.assign(label=["a", "b"] * 2), pipeline)
