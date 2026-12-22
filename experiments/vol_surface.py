"""Implied vol surface and Heston calibration for a real option chain.

Download a chain as CSV from Cboe's delayed-quotes page (for example
https://www.cboe.com/delayed_quotes/spy/quote_table, all strikes and expiries)
into data/raw/, then run this script. The newest file is used unless a path is
given. With --model it only exports the surface of the Heston model from
deep_hedging.py, for the web page.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from style import BLUE, GREY, ORANGE, ROOT, save

from omm import chain, heston, svi
from omm.implied_vol import implied_vol

RAW = ROOT / "data" / "raw"
MIN_DAYS, MAX_DAYS, MIN_QUOTES, MAX_EXPIRIES = 7, 800, 12, 12
GRID = np.linspace(-0.25, 0.15, 61)  # log-moneyness


def select(quotes: chain.Chain):
    """Liquid expiries, thinned to about ``MAX_EXPIRIES`` evenly spaced in sqrt(time)."""
    usable = []
    for e in quotes.expiries:
        if MIN_DAYS <= 365 * e.t <= MAX_DAYS:
            try:
                s = chain.vol_slice(e, quotes.spot)
            except ValueError:
                continue
            if len(s.strikes) >= MIN_QUOTES:
                usable.append((e, s))
    if len(usable) <= MAX_EXPIRIES:
        return usable
    roots = np.sqrt([s.t for _, s in usable])
    wanted = np.linspace(roots[0], roots[-1], MAX_EXPIRIES)
    return [usable[i] for i in sorted({int(np.argmin(np.abs(roots - w))) for w in wanted})]


def export_model() -> None:
    from deep_hedging import MODEL

    days = [7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365]
    vols = []
    for d in days:
        t, strikes = d / 365, np.exp(GRID)
        reach = np.abs(GRID) <= 4 * np.sqrt(MODEL.v0 * t)
        row = implied_vol(
            heston.price(MODEL, 1.0, strikes, t, call=GRID >= 0),
            1.0,
            strikes,
            t,
            0.0,
            call=GRID >= 0,
        )
        vols.append([round(float(v), 4) if ok else None for v, ok in zip(row, reach)])
    write_surface(
        {
            "kind": "model",
            "label": "Heston model",
            "log_moneyness": np.round(GRID, 4).tolist(),
            "days": days,
            "vols": vols,
        }
    )


def write_surface(surface: dict) -> None:
    path = ROOT / "docs" / "data" / "surface.json"
    path.write_text(json.dumps(surface, separators=(",", ":")) + "\n", newline="\n")


def main() -> None:
    if sys.argv[1:] == ["--model"]:
        return export_model()
    files = sorted(RAW.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    path = sys.argv[1] if len(sys.argv) > 1 else (files[-1] if files else sys.exit(__doc__))
    quotes = chain.read_cboe_csv(path)
    selected = select(quotes)
    print(
        f"spot {quotes.spot}, {quotes.as_of:%Y-%m-%d %H:%M}, "
        f"{len(quotes.expiries)} expiries, using {len(selected)}"
    )

    expiries, fits = [], []
    for e, s in selected:
        k = np.log(s.strikes / s.forward)
        weights = (
            np.exp(-0.5 * (k / (s.vols * np.sqrt(s.t))) ** 2) + 0.1
        )  # favour the liquid centre
        fit = svi.fit(k, s.vols**2 * s.t, weights)
        errors = 100 * (fit.vol(k, s.t) - s.vols)
        inside = GRID[(GRID >= k.min()) & (GRID <= k.max())]
        fits.append(fit)
        expiries.append(
            {
                "date": e.date.isoformat(),
                "days": round(365 * s.t, 1),
                "forward": round(s.forward, 2),
                "quotes": len(k),
                "atm_vol": round(float(fit.vol(0.0, s.t)), 4),
                "svi_rmse_vol_points": round(float(np.sqrt(np.mean(errors**2))), 3),
                "butterfly_free": bool(fit.density_factor(inside).min() >= 0),
                "k_range": [round(float(k.min()), 4), round(float(k.max()), 4)],
            }
        )
        print(
            "  {date}  {days:>6} days  {quotes:>3} quotes  ATM {atm_vol:.1%}  "
            "SVI rmse {svi_rmse_vol_points:.2f}".format(**expiries[-1])
        )

    slices = [s for _, s in selected]
    calendar = [
        bool(np.all(far.total_variance(GRID) >= near.total_variance(GRID) - 1e-6))
        for near, far in zip(fits, fits[1:])
    ]
    model, rmse = heston.calibrate(slices)
    print(
        f"Heston: {model}\n  rmse {rmse:.2f} vol points; "
        f"calendar-free pairs {sum(calendar)}/{len(calendar)}"
    )

    summary = {
        "as_of": quotes.as_of.isoformat(timespec="minutes"),
        "spot": quotes.spot,
        "expiries": expiries,
        "calendar_free_pairs": f"{sum(calendar)}/{len(calendar)}",
        "heston": {k: round(v, 4) for k, v in vars(model).items()},
        "heston_rmse_vol_points": round(rmse, 3),
    }
    (ROOT / "docs" / "data" / "vol_surface.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )

    surface = {
        "kind": "market",
        "label": f"SPY, {quotes.as_of.day} {quotes.as_of:%B %Y}",
        "log_moneyness": np.round(GRID, 4).tolist(),
        "days": [x["days"] for x in expiries],
        "vols": [
            [
                round(float(fit.vol(k, s.t)), 4)
                if x["k_range"][0] <= k <= x["k_range"][1]
                else None
                for k in GRID
            ]
            for fit, s, x in zip(fits, slices, expiries)
        ],
    }
    write_surface(surface)

    shown = np.unique(np.linspace(0, len(slices) - 1, 4).round().astype(int))
    fig, axes = plt.subplots(
        1, len(shown), figsize=(3.6 * len(shown), 3.6), sharey=True, squeeze=False
    )
    for ax, i in zip(axes[0], shown):
        s, k = slices[i], np.log(slices[i].strikes / slices[i].forward)
        x = np.linspace(k.min(), k.max(), 200)
        fitted = heston.price(model, s.forward, s.forward * np.exp(x), s.t, call=x >= 0)
        ax.plot(k, 100 * s.vols, "o", ms=3, color=GREY, alpha=0.5, label="market mid")
        ax.plot(x, 100 * fits[i].vol(x, s.t), color=BLUE, label="SVI")
        ax.plot(
            x,
            100 * implied_vol(fitted, s.forward, s.forward * np.exp(x), s.t, 0.0, call=x >= 0),
            color=ORANGE,
            label="Heston",
        )
        ax.set(title=f"{expiries[i]['days']:.0f} days", xlabel="log(strike / forward)")
    axes[0][0].set_ylabel("implied vol (%)")
    axes[0][0].legend()
    save(fig, "vol_surface")


if __name__ == "__main__":
    main()
