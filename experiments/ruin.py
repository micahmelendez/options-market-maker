"""Risk of ruin for a bettor with an edge, as a function of bankroll.

Each bet wins 11 or loses 9 with equal probability (edge +1, sd 10).
"""

import matplotlib.pyplot as plt
import numpy as np
from style import BLUE, GREY, save

from omm.montecarlo import random_walks, ruin_probability


def main() -> None:
    rng = np.random.default_rng(7)
    paths = random_walks([11, -9], [0.5, 0.5], n_paths=20_000, n_steps=2_000, rng=rng)
    bankrolls = np.arange(10, 251, 10)
    ruin = np.array([ruin_probability(paths, b) for b in bankrolls])
    # Brownian approximation: P(ever hit -b) = exp(-2 mu b / sigma^2)
    approx = np.exp(-2 * 1 * bankrolls / 10**2)

    for b in (50, 100, 200):
        print(f"bankroll {b:>3}: ruin probability {ruin[bankrolls == b][0]:.3f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(bankrolls, ruin, "o", ms=6, color=BLUE, label="simulated")
    ax.plot(bankrolls, approx, color=GREY, lw=1.5, zorder=1, label=r"$e^{-2\mu b/\sigma^2}$")
    ax.set(
        xlabel="bankroll",
        ylabel="probability of ruin",
        title="Risk of ruin with a positive edge",
        ylim=0,
    )
    ax.legend()
    save(fig, "ruin")


if __name__ == "__main__":
    main()
