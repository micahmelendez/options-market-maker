"""Heston (1993) stochastic volatility: pricing, simulation and calibration.

    dS = r S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + xi sqrt(v) dW2,   corr(dW1, dW2) = rho
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from scipy.optimize import least_squares

from omm import black_scholes as bs

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(160)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS  # on (0, 1)


@dataclass(frozen=True)
class Heston:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def characteristic(self, u, t):
        """E[exp(iu log(S_T / F))], in the form that stays on one branch of the log."""
        iu = 1j * np.asarray(u, dtype=complex)
        beta = self.kappa - self.rho * self.xi * iu
        d = np.sqrt(beta**2 + self.xi**2 * (iu + np.square(u)))
        g = (beta - d) / (beta + d)
        e = np.exp(-d * t)
        c = self.kappa * self.theta / self.xi**2
        c *= (beta - d) * t - 2.0 * np.log((1.0 - g * e) / (1.0 - g))
        v = (beta - d) / self.xi**2 * (1.0 - e) / (1.0 - g * e)
        return np.exp(c + v * self.v0)


def price(model: Heston, forward, k, t: float, discount: float = 1.0, call=True) -> np.ndarray:
    """European prices for one expiry, by the single-integral formula of Lewis (2001)."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    average = model.theta + (model.v0 - model.theta) * -np.expm1(-model.kappa * t) / (model.kappa * t)
    scale = 2.0 / np.sqrt(average * t)
    u = scale * _NODES / (1.0 - _NODES)
    jacobian = scale / (1.0 - _NODES) ** 2
    phi = model.characteristic(u - 0.5j, t) * jacobian * _WEIGHTS / (u**2 + 0.25)
    integral = np.real(np.exp(1j * np.outer(np.log(forward / k), u)) @ phi)
    calls = forward - np.sqrt(forward * k) / np.pi * integral
    return discount * np.where(call, calls, calls - forward + k)


def simulate(
    model: Heston,
    s0: float,
    r: float,
    t: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    substeps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Spot and variance paths, shape (n_paths, n_steps + 1), full-truncation Euler."""
    dt = t / (n_steps * substeps)
    x = np.full(n_paths, np.log(s0))
    v = np.full(n_paths, model.v0)
    spots, variances = np.empty((2, n_paths, n_steps + 1))
    spots[:, 0], variances[:, 0] = s0, model.v0
    for j in range(n_steps * substeps):
        z1, z2 = rng.standard_normal((2, n_paths))
        z2 = model.rho * z1 + np.sqrt(1.0 - model.rho**2) * z2
        positive = np.maximum(v, 0.0)
        root = np.sqrt(positive * dt)
        x += (r - 0.5 * positive) * dt + root * z1
        v += model.kappa * (model.theta - positive) * dt + model.xi * root * z2
        if (j + 1) % substeps == 0:
            spots[:, (j + 1) // substeps] = np.exp(x)
            variances[:, (j + 1) // substeps] = np.maximum(v, 0.0)
    return spots, variances


@dataclass(frozen=True)
class Slice:
    """Implied vols at one expiry."""

    t: float
    forward: float
    strikes: np.ndarray
    vols: np.ndarray


def calibrate(slices: list[Slice], start: Heston | None = None) -> tuple[Heston, float]:
    """Fit to implied vols; returns the model and its RMSE in vol points.

    Residuals are price errors over vega, a first-order stand-in for vol errors.
    """
    start = start or Heston(0.03, 2.0, 0.04, 0.8, -0.6)
    lower, upper = [1e-4, 0.05, 1e-4, 0.05, -0.99], [1.0, 20.0, 1.0, 5.0, 0.5]
    market = []
    for s in slices:
        target = bs.price(s.forward, s.strikes, s.t, 0.0, s.vols)
        vega = np.maximum(bs.vega(s.forward, s.strikes, s.t, 0.0, s.vols), 1e-3 * s.forward)
        market.append((s, target, vega))

    def residuals(p):
        model = Heston(*p)
        return np.concatenate([(price(model, s.forward, s.strikes, s.t) - c) / v for s, c, v in market])

    fit = least_squares(residuals, astuple(start), bounds=(lower, upper), x_scale=[0.02, 2.0, 0.03, 0.5, 0.3])
    return Heston(*map(float, fit.x)), float(100 * np.sqrt(np.mean(fit.fun**2)))
