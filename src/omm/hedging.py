"""Discrete delta hedging of a short option position with proportional costs.

All P&L figures are discounted to time 0. Paths have shape
(n_paths, n_steps + 1) and hedge positions (n_paths, n_steps), where column j is
the holding between step j and step j + 1.
"""

from __future__ import annotations

import numpy as np

from omm import black_scholes as bs


def times_to_expiry(t: float, n_steps: int) -> np.ndarray:
    """Time to expiry at each rebalancing date."""
    return t * (1.0 - np.arange(n_steps) / n_steps)


def hedge_pnl(
    paths: np.ndarray,
    positions: np.ndarray,
    payoff: np.ndarray,
    premium: float,
    r: float,
    t: float,
    cost: float = 0.0,
) -> np.ndarray:
    """P&L of selling the option for ``premium`` and holding ``positions`` in the stock.

    ``cost`` is charged on the traded notional, including the final unwind.
    """
    n_steps = positions.shape[1]
    discounted = paths * np.exp(-r * t * np.arange(n_steps + 1) / n_steps)
    gains = np.sum(positions * np.diff(discounted, axis=1), axis=1)
    trades = np.abs(np.diff(positions, axis=1, prepend=0.0, append=0.0))
    costs = cost * np.sum(trades * discounted, axis=1)
    return premium - np.exp(-r * t) * payoff + gains - costs


def bs_delta_positions(
    paths: np.ndarray, k: float, t: float, r: float, sigma: float, call: bool = True
) -> np.ndarray:
    """Black-Scholes delta at every rebalancing date, hedging at volatility ``sigma``."""
    tau = times_to_expiry(t, paths.shape[1] - 1)
    return bs.delta(paths[:, :-1], k, tau, r, sigma, call=call)


def band_positions(
    paths: np.ndarray,
    k: float,
    t: float,
    r: float,
    sigma: float,
    cost: float,
    risk_aversion: float,
    call: bool = True,
) -> np.ndarray:
    """Whalley-Wilmott hedge: trade only when the holding leaves a band around delta.

    The half-width is (3/2 e^{-r tau} cost S gamma^2 / risk_aversion)^{1/3}, and
    trades go to the nearest edge of the band.
    """
    s = paths[:, :-1]
    tau = times_to_expiry(t, s.shape[1])
    delta = bs.delta(s, k, tau, r, sigma, call=call)
    gamma = bs.gamma(s, k, tau, r, sigma)
    width = np.cbrt(1.5 * np.exp(-r * tau) * cost * s * gamma**2 / risk_aversion)
    positions = np.empty_like(delta)
    held = np.zeros(len(paths))
    for j in range(s.shape[1]):
        held = np.clip(held, delta[:, j] - width[:, j], delta[:, j] + width[:, j])
        positions[:, j] = held
    return positions


def cvar(pnl: np.ndarray, level: float = 0.95) -> float:
    """Expected loss in the worst ``1 - level`` share of outcomes (positive is a loss)."""
    losses = np.sort(-np.asarray(pnl))
    return float(losses[int(np.ceil(level * losses.size)) :].mean())
