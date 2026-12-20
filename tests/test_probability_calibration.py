import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from lattice.decisions.probability_calibration import ProbabilityCalibrator


def test_platt_intercept_and_frame_reordering():
    p = pd.DataFrame({"z": [.5] * 4, "a": [.5] * 4})
    model = ProbabilityCalibrator("platt").fit(p, list("zaaa"))
    np.testing.assert_allclose(model.transform(p)[:, 1], .75, atol=1e-4)
    query = pd.DataFrame({"a": [.8], "z": [.2]})
    np.testing.assert_allclose(model.transform(query), model.transform([[.2, .8]]))
    with pytest.raises(ValueError):
        model.transform(query.rename(columns={"z": "b"}))


def test_multiclass_temperature_keeps_ranking():
    p = np.eye(3)
    model = ProbabilityCalibrator().fit(p, [1, 2, 0], classes=[0, 1, 2])
    result = model.transform(p)
    assert model.temperature_ > 1
    np.testing.assert_allclose(result.sum(axis=1), 1)
    np.testing.assert_array_equal(result.argmax(axis=1), np.arange(3))


@pytest.mark.parametrize("classes, method", [([1, 1], "platt"), ([1, 2, 3], "platt"),
                                             ([1, 2, 3], "temperature"), (None, "temperature")])
def test_invalid_fit(classes, method):
    with pytest.raises(ValueError):
        ProbabilityCalibrator(method).fit([[.2, .8]], [1], classes=classes)


def test_index_and_probability_checks():
    with pytest.raises(NotFittedError):
        ProbabilityCalibrator().transform([[.5, .5]])
    with pytest.raises(ValueError, match="indices"):
        ProbabilityCalibrator().fit(pd.DataFrame(np.eye(2)), pd.Series([0, 1])[::-1])
    with pytest.raises(ValueError):
        ProbabilityCalibrator().fit([[.1, .5], [.2, .8]], [0, 1], classes=[0, 1])


@pytest.mark.parametrize("labels", [[False, True], [True, False], [0, 1], [1, 0]])
def test_boolean_and_integer_column_positions(labels):
    y = pd.Series(labels * 2)
    p = pd.DataFrame([[.9, .1], [.1, .9], [.8, .2], [.2, .8]], columns=labels)
    expected = ProbabilityCalibrator().fit(p.to_numpy(), y, classes=labels)
    model = ProbabilityCalibrator().fit(p, y)
    np.testing.assert_allclose(model.transform(p.iloc[:, ::-1]), expected.transform(p.to_numpy()))
