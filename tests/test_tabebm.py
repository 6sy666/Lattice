import numpy as np
import pytest
import torch

from lattice.context import tabebm


X = np.array([[0., .1], [1., .1], [2., .1], [3., .1]])
y = ["a", "a", "b", "b"]


class Quadratic(torch.nn.Module):
    def forward(self, table, labels):
        query = table[:, labels.shape[1]:]
        return -query.square().sum(dim=-1, keepdim=True).expand(-1, -1, 2)


def test_energy_gradient_and_rng_isolation(monkeypatch):
    monkeypatch.setattr(tabebm, "_network", lambda estimator: (Quadratic(), "cpu"))
    sampler = tabebm.TabEBM()
    state = torch.get_rng_state()
    out = sampler.generate(X, y, n_samples=4, steps=1, step_size=.5, noise=0)
    assert set(out) == {"a", "b"}
    for values in out.values():
        np.testing.assert_allclose(values[:, 0], 1.5, atol=1e-6)
        np.testing.assert_array_equal(values[:, 1], .1)
    assert torch.equal(torch.get_rng_state(), state)


def test_constant_and_inference_mode():
    out = tabebm.TabEBM().generate(np.ones_like(X), y, n_samples=2)
    np.testing.assert_array_equal(out["a"], np.ones((2, 2)))
    with torch.inference_mode(), pytest.raises(RuntimeError):
        tabebm.TabEBM().generate(X, y, n_samples=1)


@pytest.mark.parametrize("kwargs", [dict(steps=0), dict(noise=-1), dict(step_size=0), dict(noise=np.nan)])
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        tabebm.TabEBM().generate(X, y, n_samples=1, **kwargs)


@pytest.mark.parametrize("targets", [[1], ["1", 1, "2", 2], [1, 2, 3, np.nan]])
def test_bad_labels(targets):
    with pytest.raises(ValueError):
        tabebm.TabEBM().generate(X, targets, n_samples=1)


def test_nonfinite_model_output(monkeypatch):
    class Bad(Quadratic):
        def forward(self, table, labels):
            return super().forward(table, labels) * float("nan")

    monkeypatch.setattr(tabebm, "_network", lambda estimator: (Bad(), "cpu"))
    with pytest.raises(ValueError, match="finite binary"):
        tabebm.TabEBM().generate(X, y, n_samples=1)
