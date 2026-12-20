import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from lattice.ensemble.adaptive import predict_adaptive
from lattice.ensemble.ensembles import FittedClassifierEnsemble


X = pd.DataFrame({"x": [0, 1, 2, 3]}, index=[10, 3, 2, 0])


class Recorder:
    def __init__(self, slope):
        self.slope = slope
        self.calls = []

    def predict(self, X):
        self.calls.append(list(X.index))
        return X["x"] * self.slope


def test_route_subset_without_repeating_leaders():
    a, b, c = map(Recorder, [0, 2, 4])
    out = predict_adaptive([a, None, b, c], X, first_stage=3, weights=[1, 0, 1, 2], threshold=1)
    np.testing.assert_array_equal(out.routed, [False, False, True, True])
    np.testing.assert_allclose(out.predictions, [0, 1, 5, 7.5])
    assert a.calls == b.calls == [list(X.index)]
    assert c.calls == [[2, 0]]


@pytest.mark.parametrize("fraction", [0, .5, 1])
def test_class_alignment_and_budget(fraction):
    models = [DummyClassifier().fit(X, [v] * 4) for v in ["z", "a", "c"]]
    out = predict_adaptive(models, X, first_stage=2, fraction=fraction)
    assert out.routed.sum() == round(4 * fraction)
    np.testing.assert_allclose(out.disagreement, np.log(2))
    expected = FittedClassifierEnsemble(models).predict_proba(X)
    np.testing.assert_allclose(out.probabilities[out.routed], expected[out.routed])
    np.testing.assert_array_equal(out.probabilities[~out.routed, 1], 0)


@pytest.mark.parametrize("kwargs", [{}, dict(fraction=2), dict(threshold=-1), dict(fraction=True),
                                    dict(threshold=0, fraction=0), dict(weights=[0, 1], threshold=0)])
def test_bad_policy(kwargs):
    with pytest.raises(ValueError):
        predict_adaptive([Recorder(1), Recorder(2)], X, first_stage=1, **kwargs)


def test_no_extra_calls_when_nothing_selected():
    extra = Recorder(2)
    predict_adaptive([Recorder(1), extra], X, first_stage=1, threshold=0)
    assert not extra.calls


def test_extreme_weights_cannot_move_an_extra_model_into_the_first_stage():
    a, b, c = map(Recorder, [0, 1, 2])
    out = predict_adaptive([a, b, c], X, weights=[1e-300, 1e300, 1e300], first_stage=2, fraction=1)
    np.testing.assert_allclose(out.predictions, X.x * 1.5)
    assert not a.calls and len(b.calls) == len(c.calls) == 1


def test_zero_weight_tail_is_never_routed():
    tail = Recorder(3)
    out = predict_adaptive([Recorder(1), tail], X, weights=[1, 0], first_stage=1, fraction=1)
    assert not out.routed.any()
    assert not tail.calls


def test_roundoff_cannot_trigger_routing_or_flip_a_label():
    class Fixed:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.tile([.1, .9], (len(X), 1))

    extra = DummyClassifier(strategy="constant", constant=0).fit(X, [0, 1, 0, 1])
    out = predict_adaptive([Fixed(), Fixed(), extra], X, first_stage=2, weights=[1, 2, 3], threshold=0)
    assert not out.routed.any()
    np.testing.assert_array_equal(out.disagreement, 0)
    np.testing.assert_array_equal(out.predictions, 1)


def test_offset_does_not_change_threshold_decision():
    class Offset(Recorder):
        def predict(self, X):
            return np.full(len(X), 1e16 + self.slope)

    out = predict_adaptive([Offset(0), Offset(2), Offset(4)], X, first_stage=2, threshold=1.1)
    assert not out.routed.any()
    np.testing.assert_allclose(out.disagreement, 1)
