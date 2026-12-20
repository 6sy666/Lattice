import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from lattice.prediction.mixed_anomaly import MixedAnomalyDetector


def test_marginal_frequencies_unknown_and_constant():
    X = pd.DataFrame({"a": ["a", "a", "b"], "c": [4] * 3})
    model = MixedAnomalyDetector(n_orders=3).fit(X)
    query = pd.DataFrame({"a": ["a", "b", "z", "a"], "c": [4, 4, 4, 5]})
    result = model.score_samples(query)
    np.testing.assert_allclose(result[:2], np.log([2 / 3, 1 / 3]))
    assert np.isneginf(result[2:]).all()


def test_gaussian_marginal():
    model = MixedAnomalyDetector().fit([[-1], [1]])
    values = model.score_samples([[1], [2]])
    assert values[0] - values[1] == pytest.approx(1.5)


def test_dependency_scoring():
    X = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]})
    model = MixedAnomalyDetector(classifier=DecisionTreeClassifier(), categorical_features=["a", "b"],
                                 n_orders=3).fit(X)
    assert np.isfinite(model.score_samples(X)).all()
    assert np.isneginf(model.score_samples(X.assign(b=X.a))).all()
    with pytest.raises(ValueError):
        model.score_samples(X[["b", "a"]])


@pytest.mark.parametrize("bad", [[[np.nan]], [[np.inf]], [], [1]])
def test_bad_tables(bad):
    with pytest.raises(ValueError):
        MixedAnomalyDetector().fit(bad)


def test_no_lossy_labels_or_frozen_preprocessing():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    class Frozen(StandardScaler):
        def __sklearn_clone__(self):
            return self

    def fit(frame, classifier):
        return MixedAnomalyDetector(classifier=classifier, random_state=0).fit(frame)

    frame = pd.DataFrame({"x": [1, 2, 3, 4], "label": [1, "1", 2, "2"]})
    with pytest.raises(ValueError, match="types"):
        fit(frame, DecisionTreeClassifier())
    pipeline = make_pipeline(Frozen().fit(frame[["x"]]), DecisionTreeClassifier())
    with pytest.raises(ValueError, match="frozen"):
        fit(frame.assign(label=["a", "b"] * 2), pipeline)



def test_changed_class_vocabulary():
    X = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]})
    model = MixedAnomalyDetector(classifier=DecisionTreeClassifier(), categorical_features=["a", "b"]).fit(X)
    model.chains_[0][1][2].classes_ = np.array([0, 2])
    with pytest.raises(ValueError, match="classes changed"):
        model.score_samples(X)
