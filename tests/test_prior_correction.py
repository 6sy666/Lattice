import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lattice.adapt.prior_correction import PriorCorrectionClassifier
from lattice.context.balanced_context import BalancedContext
from lattice.context.context import ContextBudgetClassifier
from lattice.evaluate.oof import oof_predict


X = np.arange(48).reshape(24, 2)
y = np.array(["rare"] * 3 + ["other"] * 21)


class Recorder(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.X_ = X.copy()
        self.y_ = y.copy()
        self.classes_ = np.unique(y)[::-1]
        return self

    def predict_proba(self, X):
        return np.tile([0.8, 0.2], (len(X), 1))


def test_priors_follow_classifier_order_and_actual_draw():
    base = Recorder()
    policy = BalancedContext(12, random_state=2)
    model = PriorCorrectionClassifier(base, policy).fit(X, y)
    np.testing.assert_array_equal(model.classes_, ["rare", "other"])
    np.testing.assert_allclose(model.class_prior_, [1 / 8, 7 / 8])
    np.testing.assert_allclose(model.context_prior_, [1 / 4, 3 / 4])
    np.testing.assert_array_equal(model.context_indices_, policy.fit(X, y).select())
    assert model.n_synthetic_ == 0 and not hasattr(base, "classes_")
    np.testing.assert_array_equal(model.estimator_.X_, X[model.context_indices_])
    np.testing.assert_allclose(model.predict_proba(X[:1]), [[12 / 19, 7 / 19]])
    assert model.predict(X[:1])[0] == "rare"
    model.estimator_.classes_ = model.classes_[::-1]
    with pytest.raises(ValueError, match="classes changed"):
        model.predict_proba(X)


def test_no_resampling_and_failed_refit():
    model = PriorCorrectionClassifier(Recorder())
    with pytest.raises(NotFittedError):
        model.predict(X)
    model.fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), model.estimator_.predict_proba(X))
    with pytest.raises(ValueError, match="indices"):
        model.fit(pd.DataFrame(X), pd.Series(y)[::-1])
    with pytest.raises(NotFittedError):
        model.predict_proba(X)


def test_group_oof_fits_both_priors_from_training_folds_only():
    groups = np.repeat(np.arange(4), 6)
    labels = np.array(list("abcccc" "aaabbc" "aaabcc" "abbccc"))
    model = PriorCorrectionClassifier(DummyClassifier(), BalancedContext(9))
    result = oof_predict(model, X, labels, cv=4, groups=groups, refit=True)
    assert not hasattr(model, "estimator_")
    for row, group in enumerate(groups):
        train = labels[groups != group]
        prior = [(train == c).mean() for c in result.classes]
        np.testing.assert_allclose(result.predictions[row], prior)
    np.testing.assert_allclose(result.estimator.class_prior_, [(labels == c).mean() for c in result.classes])


def test_fold_local_processing_and_unused_categories():
    train = pd.DataFrame({"x": X[:, 0], "c": pd.Categorical(y, categories=["rare", "other", "unseen"])})
    snapshot = train.copy()
    model = PriorCorrectionClassifier(Recorder(), BalancedContext(10)).fit(train, y)
    assert "unseen" not in model.estimator_.X_.c.cat.categories
    pd.testing.assert_frame_equal(train, snapshot)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    model = PriorCorrectionClassifier(pipe, BalancedContext(10)).fit(X, y)
    np.testing.assert_allclose(model.estimator_[0].mean_, X[model.context_indices_].mean(0))
    assert not hasattr(pipe[0], "mean_")


def test_labeled_probability_alignment():
    query = pd.DataFrame(X[:2], index=[11, 12])
    model = PriorCorrectionClassifier(Recorder()).fit(X, y)
    frame = pd.DataFrame([[.1, .9], [.7, .3]], index=query.index, columns=["other", "rare"])
    model.estimator_.predict_proba = lambda X: frame
    np.testing.assert_allclose(model.predict_proba(query), [[.9, .1], [.3, .7]])
    frame.index = [12, 11]
    with pytest.raises(ValueError, match="indices"):
        model.predict_proba(query)
    frame.index = query.index
    frame.columns = ["other", "other"]
    with pytest.raises(ValueError, match="columns"):
        model.predict_proba(query)


@pytest.mark.parametrize("values", [
    [[0.5, np.nan]], [[-1, 2]], [[0.1, 0.2]], [[1]], [[1, 0], [0, 1]],
    np.ma.array([[1., 0.]], mask=[[False, True]]),
])
def test_invalid_probabilities(values):
    model = PriorCorrectionClassifier(Recorder()).fit(X, y)
    model.estimator_.predict_proba = lambda X: values
    with pytest.raises(ValueError):
        model.predict_proba(X[:1])


@pytest.mark.parametrize("kwargs", [
    {"oversampling": "random"}, {"k_neighbors": 0}, {"k_neighbors": True}, {"k_neighbors": 1.5},
    {"categorical_indices": [0, 0]}, {"categorical_indices": [-1]}, {"categorical_indices": [True]},
    {"categorical_indices": [2]}, {"context_selector": "auto"},
])
def test_invalid_parameters(kwargs):
    with pytest.raises((TypeError, ValueError)):
        PriorCorrectionClassifier(Recorder(), **kwargs).fit(X, y)


def test_incompatible_estimators():
    class Frozen(Recorder):
        def __sklearn_clone__(self):
            return self

    with pytest.raises(ValueError, match="frozen"):
        PriorCorrectionClassifier(make_pipeline(Frozen())).fit(X, y)
    with pytest.raises(TypeError, match="classifier"):
        PriorCorrectionClassifier(DummyRegressor()).fit(X, y)
    weighted = LogisticRegression(class_weight="balanced")
    for estimator in (ContextBudgetClassifier(), PriorCorrectionClassifier(), weighted):
        with pytest.raises(ValueError, match="sampler|weight"):
            PriorCorrectionClassifier(estimator).fit(X, y)
    with pytest.raises(ValueError, match="training fold"):
        PriorCorrectionClassifier(CalibratedClassifierCV(), BalancedContext(12), oversampling="smote").fit(X, y)


def test_missing_extra_and_insufficient_neighbors(monkeypatch):
    monkeypatch.setitem(sys.modules, "imblearn.over_sampling", None)
    model = PriorCorrectionClassifier(Recorder(), BalancedContext(12))
    model.fit(X, y)
    model.set_params(oversampling="smote")
    with pytest.raises(ImportError, match=r"hachure-lattice\[smote\]"):
        model.fit(X, y)
    with pytest.raises(ValueError, match="at least two"):
        model.fit(X[2:], y[2:])
    model.set_params(context_selector=BalancedContext(6)).fit(X, y)
    assert model.n_synthetic_ == 0


@pytest.mark.parametrize("kind", ["numeric", "mixed", "categorical", "coded"])
def test_smote_fixed_budget_and_types(kind):
    pytest.importorskip("imblearn")
    table = pd.DataFrame(X, columns=["a", "b"])
    if kind in ("mixed", "categorical"):
        table["a"] = pd.Categorical(list("abc") * 8)
    if kind == "categorical":
        table["b"] = list("ab") * 12
    if kind == "coded":
        table = X.copy()
    before = table.copy()
    model = PriorCorrectionClassifier(
        Recorder(), BalancedContext(12), oversampling="smote", k_neighbors=30,
        categorical_indices=[0] if kind == "coded" else None,
    ).fit(table, y)
    fitted = model.estimator_
    assert model.n_synthetic_ == 3 and len(model.context_indices_) == 9
    np.testing.assert_array_equal(np.unique(fitted.y_, return_counts=True)[1], [6, 6])
    np.testing.assert_allclose(model.context_prior_, [.5, .5])
    np.testing.assert_array_equal(np.asarray(table), np.asarray(before))
    held = np.asarray(fitted.X_)
    np.testing.assert_array_equal(held[:9], np.asarray(table)[model.context_indices_])
    np.testing.assert_array_equal(held, np.asarray(clone(model).fit(table, y).estimator_.X_))
    if kind != "numeric":
        assert set(held[-3:, 0]) <= set(np.asarray(table)[:3, 0])
    if kind != "categorical":
        assert np.all((held[-3:, 1] >= 1) & (held[-3:, 1] <= 5))


def test_smote_scaling_excludes_discarded_rows(monkeypatch):
    pytest.importorskip("imblearn")
    observed = []
    original = StandardScaler.fit

    def capture(self, values, *args, **kwargs):
        observed.append(values.copy())
        return original(self, values, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", capture)
    model = PriorCorrectionClassifier(Recorder(), BalancedContext(12), oversampling="smote").fit(X, y)
    np.testing.assert_array_equal(observed[0], X[model.context_indices_])
    changed = X.astype(float)
    changed[np.setdiff1d(np.arange(len(y)), model.context_indices_)] = 1e9
    second = clone(model).fit(changed, y)
    np.testing.assert_allclose(second.estimator_.X_, model.estimator_.X_)
    changed[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        model.fit(changed, y)
    changed[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        model.fit(changed, y)


@pytest.mark.parametrize("smote", [False, True])
def test_group_holdout_labels_and_features_cannot_change_their_predictions(smote):
    if smote:
        pytest.importorskip("imblearn")
    groups = np.repeat(np.arange(6), 10)
    labels = np.tile([0] * 9 + [1], 6)
    features = np.arange(len(labels))[:, None]
    wrapper = PriorCorrectionClassifier(
        DummyClassifier(), BalancedContext(20), oversampling="smote" if smote else None,
    )
    before = oof_predict(wrapper, features, labels, cv=3, groups=groups)
    held = before.fold == before.fold[0]
    features[held] = 123456
    labels[held] = 1
    after = oof_predict(wrapper, features, labels, cv=3, groups=groups)
    np.testing.assert_array_equal(before.fold, after.fold)
    np.testing.assert_allclose(before.predictions[held], after.predictions[held])
    np.testing.assert_allclose(after.predictions[held, 1], .1)


def test_multiclass_synthesis_and_integer_remainder():
    pytest.importorskip("imblearn")
    labels = np.array(["x"] * 2 + ["a"] * 19 + ["b"] * 3)
    model = PriorCorrectionClassifier(DummyClassifier(), BalancedContext(17), oversampling="smote")
    model.fit(X, labels)
    assert model.n_synthetic_ == 6
    np.testing.assert_allclose(model.context_prior_, np.array([6, 6, 5]) / 17)
    np.testing.assert_allclose(model.predict_proba(X[:1]), np.array([[19, 3, 2]]) / 24)


def test_reject_changed_support_and_missing_classes():
    class Resampled(Recorder):
        def fit(self, X, y):
            self.context_indices_ = np.arange(len(y) - 1)
            return super().fit(X, y)

    class Missing(Recorder):
        def fit(self, X, y):
            self.classes_ = np.unique(y)[:1]
            return self

    with pytest.raises(ValueError, match="sampled context"):
        PriorCorrectionClassifier(Resampled()).fit(X, y)
    with pytest.raises(ValueError, match="Fitted classes"):
        PriorCorrectionClassifier(Missing()).fit(X, y)


def test_real_context_with_large_integer_labels_and_aliases():
    labels = np.where(y == "rare", 2**54, 2**54 + 1)
    frame = pd.DataFrame({"a": X[:, 0], "target": labels})
    with pytest.raises(ValueError, match="target"):
        PriorCorrectionClassifier(DummyClassifier()).fit(frame, frame.target.copy())
    model = PriorCorrectionClassifier(DummyClassifier(), BalancedContext(6)).fit(X, labels)
    np.testing.assert_array_equal(model.classes_, [2**54, 2**54 + 1])
    np.testing.assert_array_equal(model.predict(X[:1]), [2**54 + 1])
