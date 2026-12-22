import numpy as np
import pytest

from omm import black_scholes as bs
from omm import hedging as h
from omm.mc_pricing import gbm_paths

S, K, T, R, VOL = 100.0, 100.0, 0.25, 0.02, 0.2


def run(rng, n_steps, n_paths=20_000, cost=0.0, realized=VOL, hedge_vol=VOL, implied=VOL, mu=R):
    paths = gbm_paths(S, mu, realized, T, n_steps, n_paths, rng)
    payoff = np.maximum(paths[:, -1] - K, 0.0)
    premium = float(bs.price(S, K, T, R, implied))
    positions = h.bs_delta_positions(paths, K, T, R, hedge_vol)
    return h.hedge_pnl(paths, positions, payoff, premium, R, T, cost)


def test_pnl_by_hand():
    paths = np.array([[100.0, 110.0, 105.0]])
    positions = np.array([[0.5, 0.8]])
    pnl = h.hedge_pnl(paths, positions, np.array([5.0]), 4.0, 0.0, 1.0, cost=0.01)
    gains = 0.5 * 10 + 0.8 * -5
    costs = 0.01 * (0.5 * 100 + 0.3 * 110 + 0.8 * 105)
    assert pnl[0] == pytest.approx(4.0 - 5.0 + gains - costs)


def test_frictionless_hedge_breaks_even(rng):
    # holds for any drift of the stock
    for mu in (R, 0.15):
        pnl = run(rng, 63, mu=mu)
        assert abs(pnl.mean()) < 0.03
        assert pnl.std() < 0.15 * float(bs.price(S, K, T, R, VOL))


def test_error_shrinks_like_sqrt_steps(rng):
    coarse, fine = run(rng, 16).std(), run(rng, 64).std()
    assert coarse / fine == pytest.approx(2.0, rel=0.08)


def test_hedge_error_size(rng):
    # Derman-Kamal: sd ~ sqrt(pi / 4) * vega * sigma / sqrt(n)
    n = 100
    expected = np.sqrt(np.pi / 4) * float(bs.vega(S, K, T, R, VOL)) * VOL / np.sqrt(n)
    assert run(rng, n).std() == pytest.approx(expected, rel=0.08)


def test_selling_rich_vol_earns_the_difference(rng):
    pnl = run(rng, 250, implied=0.25)
    edge = float(bs.price(S, K, T, R, 0.25) - bs.price(S, K, T, R, VOL))
    assert pnl.mean() == pytest.approx(edge, abs=0.02)


def test_costs_grow_with_rebalancing(rng):
    assert run(rng, 250, cost=0.001).mean() < run(rng, 16, cost=0.001).mean() < 0


def test_band_trades_less(rng):
    paths = gbm_paths(S, R, VOL, T, 63, 5_000, rng)
    delta = h.bs_delta_positions(paths, K, T, R, VOL)
    band = h.band_positions(paths, K, T, R, VOL, cost=0.002, risk_aversion=1.0)
    turnover = lambda x: np.abs(np.diff(x, axis=1, prepend=0.0)).sum(axis=1).mean()
    assert turnover(band) < 0.7 * turnover(delta)
    no_cost = h.band_positions(paths, K, T, R, VOL, cost=0.0, risk_aversion=1.0)
    np.testing.assert_allclose(no_cost, delta)


def test_cvar():
    pnl = -np.arange(1.0, 101.0)
    assert h.cvar(pnl, 0.95) == pytest.approx(98.0)
