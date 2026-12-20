import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.neighbors import KNeighborsClassifier

from lattice.adapt.soft_targets import distill_predictions


X = np.arange(2)[:, None]
p = np.array([[.8, .2], [.4, .6]])


@pytest.mark.parametrize("alpha", [0, .25, 1])
def test_teacher_mass_and_clone(alpha):
    student = DummyClassifier()
    out = distill_predictions(student, X, ["a", "b"], p, classes=["b", "a"], alpha=alpha)
    assert out.class_prior_[1] == pytest.approx(.5 + .1 * alpha)
    assert not hasattr(student, "class_prior_")
    np.testing.assert_array_equal(p, [[.8, .2], [.4, .6]])
    reg = distill_predictions(DummyRegressor(), X, [1, 3], [2, 8], alpha=alpha)
    assert reg.predict(X)[0] == pytest.approx(2 + 3 * alpha)


@pytest.mark.parametrize("kwargs", [dict(alpha=-1), dict(alpha=np.nan), dict(alpha=True),
                                     dict(max_expanded_rows=3)])
def test_invalid_or_excessive_expansion(kwargs):
    with pytest.raises(ValueError):
        distill_predictions(DummyClassifier(), X, [0, 1], p, classes=[0, 1], **kwargs)


def test_incompatible_inputs():
    with pytest.raises(ValueError, match="sample_weight"):
        distill_predictions(KNeighborsClassifier(), X, [0, 1], p, classes=[0, 1])
    with pytest.raises(ValueError, match="indices"):
        distill_predictions(DummyRegressor(), pd.DataFrame(X), pd.Series([1, 2])[::-1], [1, 2])
    with pytest.raises(ValueError, match="columns"):
        distill_predictions(DummyClassifier(), X, [0, 1], pd.DataFrame(p), classes=[1, 0])


def test_exclude_direct_target_leakage():
    frame = pd.DataFrame({"y": [0, 1]})
    with pytest.raises(ValueError, match="target column"):
        distill_predictions(DummyRegressor(), frame, frame.y, [1., 2.])


def test_reject_shared_target_view_and_mixed_labels():
    table = np.arange(12).reshape(6, 2)
    with pytest.raises(ValueError, match="target column"):
        distill_predictions(DummyRegressor(), table, table[:, 0], np.ones(6))
    with pytest.raises(ValueError, match="types"):
        distill_predictions(DummyClassifier(), X, [1, "1"], p, classes=["1", "2"])


def test_reject_frozen_pipeline_before_fit():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class Frozen(StandardScaler):
        def __sklearn_clone__(self):
            return self

    student = make_pipeline(Frozen().fit(X), DummyRegressor())
    with pytest.raises(ValueError, match="frozen"):
        distill_predictions(student, X, [0, 1], [1., 2.])
