"""Hedging error against rebalancing frequency, with and without trading costs."""

import matplotlib.pyplot as plt
import numpy as np
from style import BLUE, GREY, ORANGE, save

from omm import black_scholes as bs
from omm import hedging as h
from omm.mc_pricing import gbm_paths

S, K, T, R, VOL, COST = 100.0, 100.0, 0.25, 0.02, 0.2, 0.001


def main() -> None:
    rng = np.random.default_rng(3)
    premium = float(bs.price(S, K, T, R, VOL))
    steps = np.array([4, 8, 16, 32, 63, 126, 252])
    free, mean, std = [], [], []
    for n in steps:
        paths = gbm_paths(S, R, VOL, T, n, 40_000, rng)
        payoff = np.maximum(paths[:, -1] - K, 0.0)
        positions = h.bs_delta_positions(paths, K, T, R, VOL)
        free.append(h.hedge_pnl(paths, positions, payoff, premium, R, T).std())
        pnl = h.hedge_pnl(paths, positions, payoff, premium, R, T, COST)
        mean.append(pnl.mean())
        std.append(pnl.std())
        print(
            f"{n:>4} rebalances: sd {free[-1]:.3f} without costs | "
            f"mean {mean[-1]:+.3f}, sd {std[-1]:.3f} at 10bp"
        )

    theory = np.sqrt(np.pi / 4) * float(bs.vega(S, K, T, R, VOL)) * VOL / np.sqrt(steps)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.loglog(steps, free, "o", color=BLUE, label="simulated")
    a.loglog(steps, theory, color=GREY, lw=1.5, zorder=1, label="Derman-Kamal approximation")
    a.set(xlabel="rebalances", ylabel="P&L standard deviation", title="Hedging error without costs")
    a.legend()
    b.plot(steps, -np.array(mean), "o-", color=ORANGE, label="mean loss")
    b.plot(steps, std, "o-", color=BLUE, label="standard deviation")
    b.set(
        xscale="log",
        xlabel="rebalances",
        ylabel="P&L per share",
        title="Trade-off with 10bp costs",
        ylim=0,
    )
    b.legend()
    save(fig, "hedging_costs")


if __name__ == "__main__":
    main()
