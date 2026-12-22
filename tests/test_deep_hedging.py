import numpy as np
import pytest

from omm import black_scholes as bs
from omm import hedging as h
from omm.deep_hedging import DeepHedger, entropic_risk
from omm.mc_pricing import gbm_paths
from omm.nn import MLP, Adam


def numeric_gradient(f, param, eps=1e-6):
    grad = np.zeros_like(param)
    for i in np.ndindex(param.shape):
        old = param[i]
        param[i] = old + eps
        up = f()
        param[i] = old - eps
        down = f()
        param[i] = old
        grad[i] = (up - down) / (2 * eps)
    return grad


def test_backprop_matches_finite_differences(rng):
    net = MLP([3, 5, 4, 2], rng, dtype=np.float64)
    x, target = rng.standard_normal((7, 3)), rng.standard_normal((7, 2))
    loss = lambda: 0.5 * np.sum((net.forward(x)[0] - target) ** 2)
    out, cache = net.forward(x)
    grads, grad_x = net.backward(cache, out - target)
    for p, g in zip(net.params, grads):
        np.testing.assert_allclose(g, numeric_gradient(loss, p), atol=1e-6)
    np.testing.assert_allclose(grad_x, numeric_gradient(loss, x), atol=1e-6)


def test_adam_fits_a_function(rng):
    net = MLP([1, 16, 1], rng)
    adam = Adam(net.params, lr=0.02)
    x = np.linspace(-2, 2, 128, dtype=np.float32)[:, None]
    y = np.sin(2 * x)
    for _ in range(1_000):
        out, cache = net.forward(x)
        adam.step(net.backward(cache, (out - y) / len(x))[0])
    assert np.mean((net.forward(x)[0] - y) ** 2) < 1e-3


@pytest.mark.parametrize("cost", [0.0, 0.01])
def test_gradient_through_time(rng, cost):
    hedger = DeepHedger(100.0, 0.1, cost, 0.5, rng, n_extra=1, hidden=(4,), dtype=np.float64)
    paths = gbm_paths(100.0, 0.0, 0.2, 0.1, 4, 12, rng)
    extra = [rng.standard_normal((12, 4))]
    _, grads = hedger.loss_and_grads(paths, extra)
    for p, g in zip(hedger.net.params, grads):
        numeric = numeric_gradient(lambda: hedger.loss_and_grads(paths, extra)[0], p)
        np.testing.assert_allclose(g, numeric, atol=1e-6)


def test_loss_agrees_with_hedge_pnl(rng):
    hedger = DeepHedger(100.0, 0.1, 0.002, 1.0, rng, dtype=np.float64)
    paths = gbm_paths(100.0, 0.0, 0.2, 0.1, 10, 500, rng)
    payoff = np.maximum(paths[:, -1] - 100.0, 0.0)
    pnl = h.hedge_pnl(paths, hedger.positions(paths), payoff, 0.0, 0.0, 0.1, 0.002)
    assert hedger.loss_and_grads(paths)[0] == pytest.approx(entropic_risk(pnl, 1.0))


def test_entropic_risk_of_a_normal(rng):
    # exact value: a sd^2 / 2 - mean
    assert entropic_risk(rng.normal(1.0, 0.5, 400_000), 2.0) == pytest.approx(-0.75, abs=0.01)


def test_learns_delta_without_costs(rng):
    t = 1 / 12
    hedger = DeepHedger(100.0, t, 0.0, 1.0, rng, hidden=(16, 16))
    hedger.train(lambda: (gbm_paths(100.0, 0.0, 0.2, t, 10, 1_024, rng), None), 500, lr=0.01)
    paths = gbm_paths(100.0, 0.0, 0.2, t, 10, 20_000, rng)
    learned, delta = hedger.positions(paths), h.bs_delta_positions(paths, 100.0, t, 0.0, 0.2)
    assert np.abs(learned - delta).mean() < 0.05
    payoff = np.maximum(paths[:, -1] - 100.0, 0.0)
    premium = float(bs.price(100.0, 100.0, t, 0.0, 0.2))
    risk = [
        entropic_risk(h.hedge_pnl(paths, x, payoff, premium, 0.0, t), 1.0) for x in (learned, delta)
    ]
    assert risk[0] < risk[1] + 0.02
