"""Implied vol surface and Heston calibration for SPY options.

Downloads the newest day of quotes and fits it. Pass a date to fit another day:

    python experiments/vol_surface.py 2026-12-21

Quotes are kept in data/raw/, so each day is downloaded once.
"""

import datetime as dt
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from style import BLUE, GREY, ORANGE, ROOT, save

from omm import chain, heston, svi
from omm.implied_vol import implied_vol

SYMBOL = "SPY"
MIN_DAYS, MIN_QUOTES = 7, 8


def load(date: dt.date) -> list[dict]:
    path = ROOT / "data" / "raw" / f"{SYMBOL}_{date}.json"
    if not path.exists():
        rows = chain.download(SYMBOL, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), newline="\n")
    return json.loads(path.read_text())


def usable_slices(date: dt.date) -> list:
    slices = []
    for expiry in chain.expiries(load(date), date):
        if 365 * expiry.t < MIN_DAYS:
            continue
        s = chain.vol_slice(expiry)
        if len(s.strikes) >= MIN_QUOTES:
            slices.append(s)
    return slices


def fit_svi(s) -> svi.SVI:
    k = np.log(s.strikes / s.forward)
    weights = np.exp(-0.5 * (k / (s.vols * np.sqrt(s.t))) ** 2) + 0.1  # favor the center
    return svi.fit(k, s.vols**2 * s.t, weights)


def export(date: dt.date, slices: list, fits: list) -> None:
    """The fitted surface for the web page, blank outside each expiry's quoted strikes."""
    ranges = [np.log(s.strikes[[0, -1]] / s.forward) for s in slices]
    low, high = min(r[0] for r in ranges), max(r[1] for r in ranges)
    grid = np.arange(np.ceil(200 * low), np.floor(200 * high) + 1) / 200
    surface = {
        "symbol": SYMBOL,
        "date": f"{date:%B} {date.day}, {date.year}",
        "quotes": sum(len(s.strikes) for s in slices),
        "days": [round(365 * s.t) for s in slices],
        "log_moneyness": grid.tolist(),
        "vols": [
            [round(float(fit.vol(k, s.t)), 4) if a <= k <= b else None for k in grid]
            for s, fit, (a, b) in zip(slices, fits, ranges)
        ],
    }
    path = ROOT / "docs" / "data" / "surface.json"
    path.write_text(json.dumps(surface, separators=(",", ":")) + "\n", newline="\n")


def plot(slices: list, fits: list, model: heston.Heston) -> None:
    fig, axes = plt.subplots(1, len(slices), figsize=(2.8 * len(slices), 3.4), sharey=True)
    for ax, s, fit in zip(axes, slices, fits):
        k = np.log(s.strikes / s.forward)
        x = np.linspace(k[0], k[-1], 200)
        strikes = s.forward * np.exp(x)
        prices = heston.price(model, s.forward, strikes, s.t, call=x >= 0)
        vols = implied_vol(prices, s.forward, strikes, s.t, 0.0, call=x >= 0)
        ax.plot(100 * np.exp(x), 100 * fit.vol(x, s.t), color=BLUE, label="SVI")
        ax.plot(100 * np.exp(x), 100 * vols, color=ORANGE, label="Heston")
        ax.plot(100 * np.exp(k), 100 * s.vols, "o", ms=4, color=GREY, label="Market mid")
        ax.set(title=f"{365 * s.t:.0f} days", xlabel="Strike (% of forward)")
    axes[0].set_ylabel("Implied vol (%)")
    axes[0].legend()
    save(fig, "vol_surface")


def main() -> None:
    date = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else chain.newest_date()
    slices = usable_slices(date)
    if len(slices) < 2:
        sys.exit(f"too few {SYMBOL} quotes on {date}")
    fits = [fit_svi(s) for s in slices]

    print(f"{SYMBOL}, {date}")
    for s, fit in zip(slices, fits):
        k = np.log(s.strikes / s.forward)
        rmse = 100 * np.sqrt(np.mean((fit.vol(k, s.t) - s.vols) ** 2))
        density = fit.density_factor(np.linspace(k[0], k[-1], 200)).min()
        print(
            f"  {365 * s.t:3.0f} days  forward {s.forward:.2f}  {len(k)} quotes  "
            f"ATM vol {fit.vol(0.0, s.t):.1%}  SVI rmse {rmse:.2f} vol points  "
            f"lowest g(k) {density:.2f}"
        )
    for near, far, s, t in zip(fits, fits[1:], slices, slices[1:]):
        low = np.log(max(s.strikes[0] / s.forward, t.strikes[0] / t.forward))
        high = np.log(min(s.strikes[-1] / s.forward, t.strikes[-1] / t.forward))
        k = np.linspace(low, high, 200)
        gap = (far.total_variance(k) - near.total_variance(k)).min()
        print(
            f"  {365 * s.t:.0f} to {365 * t.t:.0f} days: "
            f"{'no ' if gap >= 0 else ''}calendar arbitrage"
        )

    model, rmse = heston.calibrate(slices)
    values = ", ".join(f"{name} {value:.3g}" for name, value in vars(model).items())
    print(f"  Heston rmse {rmse:.2f} vol points: {values}")
    for s in slices:
        call = s.strikes >= s.forward
        prices = heston.price(model, s.forward, s.strikes, s.t, call=call)
        errors = implied_vol(prices, s.forward, s.strikes, s.t, 0.0, call=call) - s.vols
        print(f"  {365 * s.t:3.0f} days  Heston rmse {100 * np.sqrt(np.mean(errors**2)):.2f}")

    export(date, slices, fits)
    plot(slices, fits, model)


if __name__ == "__main__":
    main()
