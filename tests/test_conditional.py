import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from lattice.context.conditional import ConditionalPredictor


data = pd.DataFrame({"x": [1, 2, 3, 4], "y": ["a", "b", None, "a"], "z": [5, 6, 7, 8]})


def test_observed_only_and_no_query_target():
    model = ConditionalPredictor(target="y", given=["x"], classifier=DecisionTreeClassifier()).fit(data)
    assert model.model_.tree_.n_node_samples[0] == 3
    assert list(model.model_.feature_names_in_) == ["x"]
    query = data[["x"]]
    np.testing.assert_array_equal(model.predict(query), model.predict(data.assign(y="other", z=-1)))
    np.testing.assert_allclose(model.predict_proba(query).sum(axis=1), 1)


def test_positional_and_constant():
    X = data[["x", "z"]].to_numpy()
    model = ConditionalPredictor(target=1, given=[0], regressor=DecisionTreeRegressor()).fit(X)
    np.testing.assert_array_equal(model.predict(X), data.z)
    with pytest.raises(ValueError):
        model.predict(X[:, :1])
    with pytest.raises(ValueError):
        model.predict_proba(X)
    model.fit(np.ones((4, 2)))
    np.testing.assert_array_equal(model.predict(X), 1)


@pytest.mark.parametrize("given", [["y"], ["x", "y"], ["x", "x"], [], ["unknown"], "x"])
def test_invalid_features(given):
    with pytest.raises(ValueError):
        ConditionalPredictor(target="y", given=given).fit(data)


def test_missing_target_and_missing_query_column():
    model = ConditionalPredictor(target="y", given=["x"])
    with pytest.raises(ValueError):
        model.fit(data.assign(y=None))
    with pytest.raises(ValueError):
        model.fit(data.assign(y="same")).predict(data[["z"]])


def test_no_lossy_labels_or_frozen_preprocessing():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    class Frozen(StandardScaler):
        def __sklearn_clone__(self):
            return self

    def fit(frame, classifier):
        return ConditionalPredictor(given=["x"], target="label", classifier=classifier).fit(frame)

    frame = pd.DataFrame({"x": [1, 2, 3, 4], "label": [1, "1", 2, "2"]})
    with pytest.raises(ValueError, match="types"):
        fit(frame, DecisionTreeClassifier())
    pipeline = make_pipeline(Frozen().fit(frame[["x"]]), DecisionTreeClassifier())
    with pytest.raises(ValueError, match="frozen"):
        fit(frame.assign(label=["a", "b"] * 2), pipeline)
