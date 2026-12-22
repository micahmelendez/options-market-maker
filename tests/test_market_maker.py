from dataclasses import replace

import numpy as np
import pytest

from omm.market_maker import TICK, Market, Quoter, simulate


def runs(market, quoter, n=60):
    return [simulate(market, quoter, np.random.default_rng(seed)) for seed in range(n)]


def test_quotes_skew_against_inventory():
    q = Quoter(risk_aversion=0.5)
    flat = q.quotes(4.0, 0, 0.05, 25.0)
    long = q.quotes(4.0, 10, 0.05, 25.0)
    short = q.quotes(4.0, -10, 0.05, 25.0)
    assert long[0] < flat[0] < short[0]
    assert long[1] < flat[1] < short[1]
    assert flat[0] * TICK < 4.0 < flat[1] * TICK
    unskewed = Quoter(risk_aversion=0.5, skew=False)
    assert unskewed.quotes(4.0, 10, 0.05, 25.0) == flat


def test_no_customers_no_pnl():
    r = simulate(Market(arrivals=0.0), Quoter(), np.random.default_rng(0))
    assert r.pnl == 0.0 and r.n_trades == 0


def test_uninformed_flow_pays_the_spread():
    results = runs(Market(), Quoter())
    assert np.mean([r.spread_pnl for r in results]) > 0
    assert np.mean([r.pnl for r in results]) > 0


def test_skew_controls_inventory():
    skewed = runs(Market(), Quoter(risk_aversion=0.5))
    plain = runs(Market(), Quoter(risk_aversion=0.5, skew=False))
    assert np.mean([r.max_inventory for r in skewed]) < 0.7 * np.mean(
        [r.max_inventory for r in plain]
    )
    assert np.std([r.pnl for r in skewed]) < np.std([r.pnl for r in plain])


def test_informed_flow_costs_money():
    clean = np.mean([r.pnl for r in runs(Market(), Quoter())])
    toxic = np.mean([r.pnl for r in runs(replace(Market(), informed=0.5), Quoter())])
    assert toxic < clean


def test_same_seed_same_result():
    a = simulate(Market(), Quoter(), np.random.default_rng(5))
    b = simulate(Market(), Quoter(), np.random.default_rng(5))
    assert a.pnl == pytest.approx(b.pnl)
