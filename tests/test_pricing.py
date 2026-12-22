import numpy as np
import pytest

from omm import black_scholes as bs
from omm import mc_pricing as mc

S, K, T, R, VOL, Q = 100.0, 105.0, 0.75, 0.03, 0.22, 0.01


def test_reference_price():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, vol=20%, T=0.5
    assert bs.price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.005)
    assert bs.price(42, 40, 0.5, 0.10, 0.20, call=False) == pytest.approx(0.81, abs=0.005)


def test_put_call_parity():
    k = np.linspace(60, 160, 21)
    call = bs.price(S, k, T, R, VOL, Q)
    put = bs.price(S, k, T, R, VOL, Q, call=False)
    np.testing.assert_allclose(call - put, S * np.exp(-Q * T) - k * np.exp(-R * T), atol=1e-10)


@pytest.mark.parametrize("call", [True, False])
def test_greeks_match_finite_differences(call):
    def f(s=S, t=T, r=R, vol=VOL):
        return bs.price(s, K, t, r, vol, Q, call=call)

    h = 1e-4
    delta = (f(s=S + h) - f(s=S - h)) / (2 * h)
    gamma = (f(s=S + 0.01) - 2 * f() + f(s=S - 0.01)) / 0.01**2
    vega = (f(vol=VOL + h) - f(vol=VOL - h)) / (2 * h)
    theta = -(f(t=T + h) - f(t=T - h)) / (2 * h)
    rho = (f(r=R + h) - f(r=R - h)) / (2 * h)
    assert bs.delta(S, K, T, R, VOL, Q, call=call) == pytest.approx(delta, abs=1e-6)
    assert bs.gamma(S, K, T, R, VOL, Q) == pytest.approx(gamma, abs=1e-5)
    assert bs.vega(S, K, T, R, VOL, Q) == pytest.approx(vega, abs=1e-4)
    assert bs.theta(S, K, T, R, VOL, Q, call=call) == pytest.approx(theta, abs=1e-4)
    assert bs.rho(S, K, T, R, VOL, Q, call=call) == pytest.approx(rho, abs=1e-4)


def test_gbm_paths_moments(rng):
    paths = mc.gbm_paths(S, 0.05, 0.2, 1.0, 12, 200_000, rng)
    assert paths.shape == (200_000, 13)
    assert np.all(paths[:, 0] == S)
    assert paths[:, -1].mean() == pytest.approx(S * np.exp(0.05), rel=0.005)
    assert np.log(paths[:, -1] / S).std() == pytest.approx(0.2, rel=0.01)


@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
@pytest.mark.parametrize("call", [True, False])
def test_mc_matches_black_scholes(rng, method, call):
    est = mc.european(S, K, T, R, VOL, 200_000, rng, call=call, method=method)
    exact = bs.price(S, K, T, R, VOL, call=call)
    assert abs(est.value - exact) < 4 * est.stderr


def test_variance_reduction_helps(rng):
    plain = mc.european(S, 90, T, R, VOL, 100_000, rng)
    antithetic = mc.european(S, 90, T, R, VOL, 100_000, rng, method="antithetic")
    control = mc.european(S, 90, T, R, VOL, 100_000, rng, method="control")
    assert antithetic.stderr < 0.75 * plain.stderr
    assert control.stderr < 0.5 * plain.stderr


def test_antithetic_needs_even_paths(rng):
    with pytest.raises(ValueError):
        mc.gbm_paths(S, R, VOL, T, 1, 11, rng, antithetic=True)


def test_pathwise_delta(rng):
    est = mc.pathwise_delta(S, K, T, R, VOL, 200_000, rng)
    assert abs(est.value - bs.delta(S, K, T, R, VOL)) < 4 * est.stderr


def test_asian_control_variate(rng):
    plain = mc.arithmetic_asian_call(S, S, 1.0, R, VOL, 12, 50_000, rng, control=False)
    control = mc.arithmetic_asian_call(S, S, 1.0, R, VOL, 12, 50_000, rng)
    assert abs(plain.value - control.value) < 4 * plain.stderr
    assert control.stderr < plain.stderr / 10


def test_geometric_asian_single_fixing_is_european():
    assert mc.geometric_asian_call(S, K, T, R, VOL, 1) == pytest.approx(
        float(bs.price(S, K, T, R, VOL))
    )
