import numpy as np
import pytest

from omm import black_scholes as bs
from omm import heston, svi
from omm.implied_vol import Slice, implied_vol

MODEL = heston.Heston(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)


@pytest.mark.parametrize("call", [True, False])
def test_implied_vol_round_trip(call):
    k, vol, t = np.meshgrid(np.linspace(70, 140, 15), [0.08, 0.2, 0.6, 1.5], [0.05, 0.5, 2.0])
    price = bs.price(100.0, k, t, 0.03, vol, 0.01, call=call)
    recovered = implied_vol(price, 100.0, k, t, 0.03, 0.01, call=call)
    # skip contracts whose price carries no information about vol
    informative = bs.vega(100.0, k, t, 0.03, vol, 0.01) > 1e-4
    np.testing.assert_allclose(recovered[informative], vol[informative], atol=1e-5)
    assert informative.mean() > 0.75


def test_implied_vol_rejects_arbitrage():
    assert np.isnan(implied_vol(0.5, 110.0, 100.0, 1.0, 0.0))  # below intrinsic
    assert np.isnan(implied_vol(111.0, 110.0, 100.0, 1.0, 0.0))  # above spot


def test_svi_recovers_parameters():
    truth = svi.SVI(0.01, 0.12, -0.6, 0.02, 0.1)
    k = np.linspace(-0.4, 0.25, 40)
    fitted = svi.fit(k, truth.total_variance(k))
    np.testing.assert_allclose(fitted.total_variance(k), truth.total_variance(k), atol=1e-6)
    assert fitted.rho == pytest.approx(truth.rho, abs=0.01)


def test_svi_density_factor():
    k = np.linspace(-1, 1, 201)
    assert svi.SVI(0.01, 0.12, -0.6, 0.02, 0.1).density_factor(k).min() > 0
    # Gatheral and Jacquier (2014), example of a slice with butterfly arbitrage
    bad = svi.SVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    assert bad.density_factor(np.linspace(-1.5, 1.5, 301)).min() < 0


def test_heston_reference_prices():
    # Fang and Oosterlee (2008), tables 4 and 5
    assert heston.price(MODEL, 100.0, 100.0, 1.0)[0] == pytest.approx(5.785155450, abs=1e-6)
    assert heston.price(MODEL, 100.0, 100.0, 10.0)[0] == pytest.approx(22.318945791, abs=1e-6)


def test_heston_tends_to_black_scholes():
    flat = heston.Heston(0.04, 1.0, 0.04, 1e-3, 0.0)
    k = np.array([80.0, 100.0, 125.0])
    np.testing.assert_allclose(
        heston.price(flat, 100.0, k, 0.5), bs.price(100.0, k, 0.5, 0.0, 0.2), atol=1e-4
    )


def test_heston_put_call_parity():
    k = np.array([80.0, 100.0, 125.0])
    call = heston.price(MODEL, 100.0, k, 0.5, 0.98)
    put = heston.price(MODEL, 100.0, k, 0.5, 0.98, call=False)
    np.testing.assert_allclose(call - put, 0.98 * (100.0 - k), atol=1e-10)


def test_heston_simulation_matches_formula(rng):
    spots, variances = heston.simulate(MODEL, 100.0, 0.0, 0.5, 5, 60_000, rng, substeps=20)
    assert variances.min() >= 0
    payoff = np.maximum(spots[:, -1] - 100.0, 0.0)
    stderr = payoff.std() / np.sqrt(payoff.size)
    # allow for Euler bias on top of sampling error
    assert abs(payoff.mean() - heston.price(MODEL, 100.0, 100.0, 0.5)[0]) < 4 * stderr + 0.02


def test_heston_calibration_recovers_model():
    slices = []
    for t in (0.1, 0.5, 1.5):
        k = 100 * np.exp(np.linspace(-0.6, 0.4, 9) * np.sqrt(t))
        vols = implied_vol(heston.price(MODEL, 100.0, k, t), 100.0, k, t, 0.0)
        slices.append(Slice(t, 100.0, k, vols))
    fitted, rmse = heston.calibrate(slices)
    assert rmse < 0.01
    assert fitted.v0 == pytest.approx(MODEL.v0, rel=0.02)
    assert fitted.xi == pytest.approx(MODEL.xi, rel=0.05)
    assert fitted.rho == pytest.approx(MODEL.rho, rel=0.05)
