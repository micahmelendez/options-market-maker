"""One trading day of quoting an option, with and without inventory skew."""

import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from style import BLUE, ORANGE, ROOT, save

from omm.market_maker import Market, Quoter, simulate

N_DAYS = 2_000


def run(market: Market, quoter: Quoter):
    # the same seeds for every configuration, so differences are paired
    return [simulate(market, quoter, np.random.default_rng(seed)) for seed in range(N_DAYS)]


def main() -> None:
    market = Market()
    configs = {
        "no skew": Quoter(risk_aversion=0.5, skew=False),
        "inventory skew": Quoter(risk_aversion=0.5),
    }
    results = {name: run(market, q) for name, q in configs.items()}
    for name, rs in results.items():
        pnl = np.array([r.pnl for r in rs])
        print(
            f"{name:<15} mean {pnl.mean():.3f}  sd {pnl.std():.3f}  "
            f"5th pct {np.quantile(pnl, 0.05):.3f}  "
            f"max |inventory| {np.mean([r.max_inventory for r in rs]):.1f}  "
            f"trades {np.mean([r.n_trades for r in rs]):.0f}"
        )

    shares = [0.0, 0.2, 0.4, 0.6, 0.8]
    toxic = [
        np.mean([r.pnl for r in run(replace(market, informed=x), configs["inventory skew"])[:500]])
        for x in shares
    ]
    for x, p in zip(shares, toxic):
        print(f"informed share {x:.1f}: mean P&L {p:.3f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(-3, 9, 61)
    for (name, rs), color in zip(results.items(), (ORANGE, BLUE)):
        a.hist([r.pnl for r in rs], bins=bins, histtype="stepfilled", alpha=0.25, color=color)
        a.hist([r.pnl for r in rs], bins=bins, histtype="step", lw=2, color=color, label=name)
        b.step(
            range(market.n_steps + 1),
            rs[4].inventory,
            where="post",
            lw=1.5,
            color=color,
            label=name,
        )
    a.set(
        xlabel="daily P&L (per share of underlying)",
        ylabel="days",
        title=f"P&L over {N_DAYS:,} simulated days",
    )
    b.set(xlabel="step", ylabel="contracts held", title="Inventory on one day, same customers")
    a.legend()
    b.legend()
    save(fig, "market_making")

    export = {"bins": np.round(bins, 3).tolist()}
    for name, rs in results.items():
        pnl = np.array([r.pnl for r in rs])
        export[name] = {
            "share": (np.histogram(pnl, bins)[0] / len(pnl)).round(5).tolist(),
            "mean": round(float(pnl.mean()), 3),
            "sd": round(float(pnl.std()), 3),
            "max_inventory": round(float(np.mean([r.max_inventory for r in rs])), 2),
        }
    path = ROOT / "docs" / "data" / "market_making.json"
    path.write_text(json.dumps(export, separators=(",", ":")) + "\n", newline="\n")


if __name__ == "__main__":
    main()
