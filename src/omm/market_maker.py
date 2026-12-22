"""Quoting one option through the order book, with delta hedging and inventory skew.

The market maker re-quotes every step around the option's fair value, hedges its
delta in the underlying, and is left with vega risk because implied volatility
moves. Quotes follow Avellaneda and Stoikov (2008), with the price variance taken
from the option's vega exposure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from omm import black_scholes as bs
from omm.orderbook import BUY, SELL, OrderBook

TICK = 0.01


@dataclass(frozen=True)
class Market:
    s0: float = 100.0
    strike: float = 100.0
    expiry: float = 0.25  # years
    vol0: float = 0.2
    vol_of_vol: float = 0.8  # annualized, lognormal
    horizon: float = 1 / 252  # one trading day
    n_steps: int = 390
    arrivals: float = 0.6  # expected customers per step
    fill_decay: float = 25.0  # customers accept distance d from fair with prob exp(-k d)
    informed: float = 0.0  # share of customers who know the next fair value
    hedge_cost: float = 0.00002  # share of traded underlying notional


@dataclass(frozen=True)
class Quoter:
    risk_aversion: float = 0.1
    skew: bool = True
    extra_spread: float = 0.0  # added to the half spread

    def quotes(self, fair: float, inventory: int, variance_left: float, fill_decay: float):
        """Bid and ask in ticks. ``variance_left`` is the price variance to the horizon."""
        g = self.risk_aversion
        reservation = fair - (inventory * g * variance_left if self.skew else 0.0)
        half = 0.5 * g * variance_left + np.log1p(g / fill_decay) / g + self.extra_spread
        bid = int(np.floor((reservation - half) / TICK))
        ask = int(np.ceil((reservation + half) / TICK))
        return bid, max(ask, bid + 1)


@dataclass(frozen=True)
class Result:
    pnl: float
    spread_pnl: float  # edge against fair value at the time of each fill
    hedge_costs: float
    n_trades: int
    max_inventory: int
    inventory: np.ndarray


def simulate(market: Market, quoter: Quoter, rng: np.random.Generator) -> Result:
    m, n = market, market.n_steps
    dt = m.horizon / n
    z = rng.standard_normal((2, n))
    vol = m.vol0 * np.exp(
        np.cumsum(np.r_[0.0, m.vol_of_vol * np.sqrt(dt) * z[0] - 0.5 * m.vol_of_vol**2 * dt])
    )
    spot = m.s0 * np.exp(
        np.cumsum(np.r_[0.0, vol[:-1] * np.sqrt(dt) * z[1] - 0.5 * vol[:-1] ** 2 * dt])
    )
    tau = m.expiry - dt * np.arange(n + 1)
    fair = bs.price(spot, m.strike, tau, 0.0, vol)
    delta = bs.delta(spot, m.strike, tau, 0.0, vol)
    vega_var = (bs.vega(spot, m.strike, tau, 0.0, vol) * vol * m.vol_of_vol) ** 2
    variance_left = vega_var * dt * (n - np.arange(n + 1))

    arrivals = rng.poisson(m.arrivals, n)
    book = OrderBook()
    cash = spread_pnl = hedge_costs = 0.0
    inventory = n_trades = 0
    stock = 0.0
    history = np.zeros(n + 1, dtype=int)

    for j in range(n):
        bid, ask = quoter.quotes(fair[j], inventory, variance_left[j], m.fill_decay)
        # one lot per side for every arrival, so quotes stay up through the step
        size = max(int(arrivals[j]), 1)
        bid_id, _ = book.limit(BUY, bid, size)
        ask_id, _ = book.limit(SELL, ask, size)

        for _ in range(arrivals[j]):
            if rng.random() < m.informed:
                side = BUY if fair[j + 1] > fair[j] else SELL
                limit = fair[j + 1]
            else:
                side = BUY if rng.random() < 0.5 else SELL
                limit = fair[j] + side * rng.exponential(1.0 / m.fill_decay)
            ticks = int(np.floor(limit / TICK) if side == BUY else np.ceil(limit / TICK))
            taker_id, trades = book.limit(side, ticks, 1)
            book.cancel(taker_id)
            for trade in trades:
                inventory -= side * trade.qty
                cash += side * trade.qty * trade.price * TICK
                spread_pnl += side * trade.qty * (trade.price * TICK - fair[j])
                n_trades += 1

        book.cancel(bid_id)
        book.cancel(ask_id)

        target = -inventory * delta[j]
        cost = m.hedge_cost * abs(target - stock) * spot[j]
        cash -= (target - stock) * spot[j] + cost
        hedge_costs += cost
        stock = target
        history[j + 1] = inventory

    pnl = cash + inventory * fair[n] + stock * spot[n]
    return Result(
        pnl=float(pnl),
        spread_pnl=float(spread_pnl),
        hedge_costs=float(hedge_costs),
        n_trades=n_trades,
        max_inventory=int(np.abs(history).max()),
        inventory=history,
    )
