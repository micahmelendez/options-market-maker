"""Implied volatility from option prices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from omm import black_scholes as bs


@dataclass(frozen=True)
class Slice:
    """Implied vols at one expiry."""

    t: float
    forward: float
    strikes: np.ndarray
    vols: np.ndarray


def implied_vol(price, s, k, t, r, q=0.0, call=True, tol=1e-10, max_iter=100):
    """Black-Scholes implied volatility, vectorized.

    Newton steps on vega, falling back to bisection whenever a step leaves the
    current bracket. Prices outside the no-arbitrage bounds return NaN.
    """
    price, s, k, t, r, q, call = np.broadcast_arrays(price, s, k, t, r, q, call)
    price = price.astype(float)
    spot_leg, strike_leg = s * np.exp(-q * t), k * np.exp(-r * t)
    intrinsic = np.maximum(np.where(call, spot_leg - strike_leg, strike_leg - spot_leg), 0.0)
    upper = np.where(call, spot_leg, strike_leg)
    valid = (price > intrinsic) & (price < upper) & (t > 0)

    lo, hi = np.full(price.shape, 1e-6), np.full(price.shape, 10.0)
    # inflection point of the price in vol: Newton converges monotonically from here
    vol = np.sqrt(2.0 * np.abs(np.log(spot_leg / strike_leg)) / np.where(t > 0, t, 1.0))
    vol = np.clip(vol, 0.05, 5.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(max_iter):
            error = bs.price(s, k, t, r, vol, q, call=call) - price
            if np.all(np.abs(error[valid]) < tol):
                break
            lo, hi = np.where(error < 0, vol, lo), np.where(error > 0, vol, hi)
            step = vol - error / bs.vega(s, k, t, r, vol, q)
            inside = (step > lo) & (step < hi)
            vol = np.where(inside, step, 0.5 * (lo + hi))
    return np.where(valid, vol, np.nan)
