import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from lattice.ensemble.disagreement import predict_disagreement
from lattice.ensemble.ensembles import FittedClassifierEnsemble, FittedRegressorEnsemble


X = np.zeros((3, 1))


def test_disjoint_classes_and_zero_weights():
    members = [DummyClassifier().fit(X, [c] * 3) for c in ("z", "a")]
    ens = FittedClassifierEnsemble([*members, None], weights=[1, 1, 0])
    out = predict_disagreement(ens, X, return_members=True)
    np.testing.assert_allclose(out.predictions, ens.predict_proba(X))
    np.testing.assert_allclose(out.disagreement, np.log(2))
    np.testing.assert_array_equal(out.members[0], [[0, 1], [1, 0]])
    members[0].classes_ = np.array(["b"])
    with pytest.raises(ValueError):
        predict_disagreement(ens, X)


@pytest.mark.parametrize("weights", [[1, 1], [3, 1], [0, 1]])
def test_weighted_spread(weights):
    members = [DummyRegressor().fit(X, [v] * 3) for v in (1, 5)]
    ens = FittedRegressorEnsemble(members, weights=weights)
    out = predict_disagreement(ens, X)
    assert out.members is None
    np.testing.assert_allclose(out.predictions, ens.predict(X))
    np.testing.assert_allclose(out.variance, 16 * np.prod(weights) / sum(weights) ** 2)
    np.testing.assert_allclose(out.disagreement ** 2, out.variance)


def test_agreement_is_distinct_from_entropy():
    model = DummyClassifier(strategy="uniform").fit(X, [0, 1, 1])
    out = predict_disagreement(FittedClassifierEnsemble([model, model]), X)
    np.testing.assert_allclose(out.ensemble_entropy, np.log(2))
    np.testing.assert_allclose(out.disagreement, 0)


def test_stable_variance_at_large_offset():
    models = [DummyRegressor(strategy="constant", constant=value).fit(X, [0, 1, 2])
              for value in (1e16, 1e16 + 2)]
    out = predict_disagreement(FittedRegressorEnsemble(models), X)
    np.testing.assert_allclose(out.variance, 1)
    np.testing.assert_allclose(out.disagreement, 1)


def test_identical_probabilities_have_exact_zero_divergence():
    class Fixed:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.tile([.1, .9], (len(X), 1))

    out = predict_disagreement(FittedClassifierEnsemble([Fixed(), Fixed()], weights=[1, 2]), X)
    np.testing.assert_array_equal(out.disagreement, 0)
