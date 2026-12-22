"""Monte Carlo pricing under geometric Brownian motion, with variance reduction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.special import ndtr

from omm.montecarlo import summarize


@dataclass(frozen=True)
class Estimate:
    value: float
    stderr: float


def _estimate(samples: np.ndarray) -> Estimate:
    s = summarize(samples)
    return Estimate(s.mean, s.stderr)


def gbm_paths(
    s0: float,
    mu: float,
    sigma: float,
    t: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    antithetic: bool = False,
) -> np.ndarray:
    """Exact GBM paths, shape (n_paths, n_steps + 1).

    With ``antithetic=True`` the second half of the paths mirrors the first
    (path ``i + n_paths // 2`` uses the negated normals of path ``i``).
    """
    if antithetic:
        if n_paths % 2:
            raise ValueError("antithetic sampling needs an even number of paths")
        half = rng.standard_normal((n_paths // 2, n_steps))
        z = np.concatenate([half, -half])
    else:
        z = rng.standard_normal((n_paths, n_steps))
    dt = t / n_steps
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_steps, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


def control_variate(samples: np.ndarray, control: np.ndarray, control_mean: float) -> np.ndarray:
    """Samples adjusted by a control with known mean, using the least-squares beta."""
    c = control - control.mean()
    beta = np.dot(c, samples - samples.mean()) / np.dot(c, c)
    return samples - beta * (control - control_mean)


def european(
    s0: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    n_paths: int,
    rng: np.random.Generator,
    call: bool = True,
    method: str = "plain",
) -> Estimate:
    """European option by Monte Carlo.

    ``method`` is "plain", "antithetic" or "control" (discounted terminal spot
    as the control variate). Every method uses ``n_paths`` terminal prices.
    """
    w = 1.0 if call else -1.0
    discount = np.exp(-r * t)
    paths = gbm_paths(s0, r, sigma, t, 1, n_paths, rng, antithetic=method == "antithetic")
    st = paths[:, -1]
    payoff = discount * np.maximum(w * (st - k), 0.0)
    if method == "plain":
        return _estimate(payoff)
    if method == "antithetic":
        half = n_paths // 2
        return _estimate(0.5 * (payoff[:half] + payoff[half:]))
    if method == "control":
        return _estimate(control_variate(payoff, discount * st, s0))
    raise ValueError(f"unknown method: {method}")


def pathwise_delta(
    s0: float, k: float, t: float, r: float, sigma: float, n_paths: int, rng: np.random.Generator
) -> Estimate:
    """Call delta from the pathwise derivative e^{-rT} 1{S_T > K} S_T / S_0."""
    st = gbm_paths(s0, r, sigma, t, 1, n_paths, rng)[:, -1]
    return _estimate(np.exp(-r * t) * (st > k) * st / s0)


def geometric_asian_call(
    s0: float, k: float, t: float, r: float, sigma: float, n_steps: int
) -> float:
    """Closed-form call on the geometric average of ``n_steps`` equally spaced fixings."""
    n = n_steps
    var = sigma**2 * t * (n + 1) * (2 * n + 1) / (6 * n**2)
    mean = np.log(s0) + (r - 0.5 * sigma**2) * t * (n + 1) / (2 * n)
    d2 = (mean - np.log(k)) / np.sqrt(var)
    d1 = d2 + np.sqrt(var)
    forward = np.exp(mean + 0.5 * var)
    return float(np.exp(-r * t) * (forward * ndtr(d1) - k * ndtr(d2)))


def arithmetic_asian_call(
    s0: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    control: bool = True,
) -> Estimate:
    """Arithmetic-average Asian call, with the geometric Asian as control variate."""
    fixings = gbm_paths(s0, r, sigma, t, n_steps, n_paths, rng)[:, 1:]
    discount = np.exp(-r * t)
    payoff = discount * np.maximum(fixings.mean(axis=1) - k, 0.0)
    if not control:
        return _estimate(payoff)
    geometric = discount * np.maximum(np.exp(np.log(fixings).mean(axis=1)) - k, 0.0)
    known = geometric_asian_call(s0, k, t, r, sigma, n_steps)
    return _estimate(control_variate(payoff, geometric, known))
