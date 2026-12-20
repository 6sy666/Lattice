import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

from lattice.prediction.multi_target_classifier import MultiTargetClassifier


X = pd.DataFrame({"x": range(6)})
y = pd.DataFrame({"a": list("abccab"), "b": [2, 3] * 3, "c": [4] * 6})


def test_mixed_classes_constant_and_exact_match():
    base = DecisionTreeClassifier()
    model = MultiTargetClassifier(base).fit(X, y)
    assert not hasattr(base, "classes_")
    assert len(set(map(id, model.estimators_))) == 3
    assert [p.shape for p in model.predict_proba(X)] == [(6, 3), (6, 2), (6, 1)]
    np.testing.assert_array_equal(model.predict(X), y)
    wrong = y.copy()
    wrong.loc[0, "b"] = 3
    assert model.score(X, wrong) == pytest.approx(5 / 6)
    assert model.score(X, wrong, [1, 0, 0, 0, 0, 0]) == 0
    assert model.score(X, y.iloc[:, ::-1]) == 1
    with pytest.raises(ValueError):
        model.score(X, y.rename(columns={"a": "unknown"}))
    with pytest.raises(NotFittedError):
        clone(model).predict(X)


@pytest.mark.parametrize("bad", [y[::-1], y.iloc[:0], y["a"], y[["a", "a"]],
                                 y.assign(a=np.nan), y.assign(a=pd.NA), y.assign(a=[1, "1"] * 3)])
def test_bad_targets(bad):
    with pytest.raises(ValueError):
        MultiTargetClassifier(DecisionTreeClassifier()).fit(X, bad)


def test_leak_and_changed_classes():
    model = MultiTargetClassifier(DecisionTreeClassifier())
    with pytest.raises(ValueError, match="out of X"):
        model.fit(X.join(y), y)
    model.fit(X, y)
    model.estimators_[0].classes_ = model.classes_[0][::-1]
    with pytest.raises(ValueError, match="order"):
        model.predict(X)


def test_constant_targets_still_check_feature_schema():
    model = MultiTargetClassifier().fit(X, y[["c"]])
    assert model.n_features_in_ == 1
    with pytest.raises(ValueError):
        model.predict(X.rename(columns={"x": "different"}))
    with pytest.raises(ValueError):
        model.predict(X.assign(other=0))


def test_preserve_classifier_threshold_and_fit_weights():
    from sklearn.dummy import DummyClassifier

    class Threshold(DummyClassifier):
        def predict(self, X):
            return self.classes_[(self.predict_proba(X)[:, 1] > .8).astype(int)]

    target = np.array([0, 0, 0, 1, 1, 1])[:, None]
    model = MultiTargetClassifier(Threshold()).fit(X, target, sample_weight=[1, 1, 1, 3, 3, 3])
    assert model.target_names_ == (0,)
    assert isinstance(model.estimators_, tuple)
    np.testing.assert_allclose(model.predict_proba(X)[0][:, 1], .75)
    np.testing.assert_array_equal(model.predict(X), 0)


def test_reject_overlapping_views_and_misaligned_weights():
    table = np.arange(12).reshape(6, 2)
    model = MultiTargetClassifier(DecisionTreeClassifier())
    with pytest.raises(ValueError, match="out of X"):
        model.fit(table, table[:, :1])
    wrong = pd.Series(np.ones(6))[::-1]
    with pytest.raises(ValueError, match="indices"):
        model.fit(X, y, sample_weight=wrong)
    model.fit(X, y)
    with pytest.raises(ValueError, match="indices"):
        model.score(X, y, sample_weight=wrong)


def test_no_frozen_preprocessing():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class Frozen(StandardScaler):
        def __sklearn_clone__(self):
            return self

    classifier = make_pipeline(Frozen().fit(X), DecisionTreeClassifier())
    with pytest.raises(ValueError, match="frozen"):
        MultiTargetClassifier(classifier).fit(X, y)


def test_weighted_score_checks_labels_after_column_reordering():
    model = MultiTargetClassifier(DecisionTreeClassifier()).fit(X, y)
    wrong = y.copy()
    wrong.loc[0, "b"] = 3
    weights = pd.Series([1., 0., 0., 0., 0., 0.])
    assert model.score(X, wrong.iloc[:, ::-1], weights) == 0
    with pytest.raises(ValueError, match="indices"):
        model.score(X, wrong, weights[::-1])
