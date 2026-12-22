"""Learned hedge against Black-Scholes delta and no-trade bands, out of sample.

Trains three networks per market (GBM and Heston) and scores everything on fresh
paths. The network with training seed 0 is saved for the web demo.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core per worker process

import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from style import AQUA, BLUE, BLUES, ORANGE, ROOT, save

from omm import black_scholes as bs
from omm import hedging as h
from omm import heston
from omm.deep_hedging import DeepHedger, entropic_risk
from omm.mc_pricing import gbm_paths

K, T, STEPS, VOL = 100.0, 1 / 12, 21, 0.2
COST, RISK_AVERSION = 0.002, 1.0
MODEL = heston.Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.7)
BATCH, ITERATIONS, TEST_PATHS, SEEDS = 4_096, 2_000, 200_000, (0, 1, 2)


def sample(market: str, n_paths: int, rng: np.random.Generator, vol: float = VOL):
    """Paths and the volatility a hedger would use at each date."""
    if market == "gbm":
        return gbm_paths(K, 0.0, vol, T, STEPS, n_paths, rng), np.full((n_paths, STEPS), VOL)
    spots, variances = heston.simulate(MODEL, K, 0.0, T, STEPS, n_paths, rng, substeps=4)
    return spots, np.sqrt(np.maximum(variances[:, :-1], 1e-4))


def extra(market: str, vols: np.ndarray):
    return None if market == "gbm" else [vols / VOL]


def premium(market: str) -> float:
    if market == "gbm":
        return float(bs.price(K, K, T, 0.0, VOL))
    return float(heston.price(MODEL, K, K, T)[0])


def pnl(market: str, paths: np.ndarray, positions: np.ndarray) -> np.ndarray:
    payoff = np.maximum(paths[:, -1] - K, 0.0)
    return h.hedge_pnl(paths, positions, payoff, premium(market), 0.0, T, COST)


def make_hedger(market: str, seed: int) -> DeepHedger:
    rng = np.random.default_rng([seed, 1])
    return DeepHedger(K, T, COST, RISK_AVERSION, rng, n_extra=int(market == "heston"))


def train(job):
    market, seed = job
    hedger = make_hedger(market, seed)
    rng = np.random.default_rng([seed, 2])

    def batch():
        paths, vols = sample(market, BATCH, rng)
        return paths, extra(market, vols)

    hedger.train(batch, ITERATIONS)
    return market, seed, hedger.net.params


def tune_band(market: str) -> float:
    """Band risk aversion that minimizes the risk on a training sample."""
    paths, vols = sample(market, 50_000, np.random.default_rng(777))
    grid = RISK_AVERSION * np.array([0.5, 1, 2, 4, 8, 16, 32, 64, 128])
    risks = [
        entropic_risk(
            pnl(market, paths, h.band_positions(paths, K, T, 0.0, vols, COST, a)), RISK_AVERSION
        )
        for a in grid
    ]
    return float(grid[int(np.argmin(risks))])


def score(x: np.ndarray) -> dict:
    batches = [entropic_risk(b, RISK_AVERSION) for b in np.array_split(x, 40)]
    return {
        "mean": float(x.mean()),
        "sd": float(x.std()),
        "cvar95": h.cvar(x),
        "risk": entropic_risk(x, RISK_AVERSION),
        "risk_se": float(np.std(batches, ddof=1) / np.sqrt(len(batches))),
    }


def main() -> None:
    jobs = [(m, s) for m in ("gbm", "heston") for s in SEEDS]
    hedgers = {}
    with ProcessPoolExecutor(max_workers=min(len(jobs), max((os.cpu_count() or 2) - 2, 1))) as pool:
        for market, seed, params in pool.map(train, jobs):
            hedgers[market, seed] = make_hedger(market, seed)
            for target, value in zip(hedgers[market, seed].net.params, params):
                target[...] = value

    results, samples = {}, {}
    tests = [("gbm", "gbm", VOL), ("heston", "heston", VOL), ("gbm, realized vol 25%", "gbm", 0.25)]
    for name, market, vol in tests:
        paths, vols = sample(market, TEST_PATHS, np.random.default_rng(2_024), vol)
        tuned = tune_band(market)
        strategies = {
            "BS delta": h.bs_delta_positions(paths, K, T, 0.0, vols),
            "Whalley-Wilmott band": h.band_positions(paths, K, T, 0.0, vols, COST, RISK_AVERSION),
            "tuned band": h.band_positions(paths, K, T, 0.0, vols, COST, tuned),
        }
        for seed in SEEDS:
            strategies[f"network (seed {seed})"] = hedgers[market, seed].positions(
                paths, extra(market, vols)
            )
        samples[name] = {k: pnl(market, paths, x) for k, x in strategies.items()}
        results[name] = {k: score(x) for k, x in samples[name].items()}
        print(f"\n{name}   (tuned band risk aversion {tuned:g})")
        for k, r in results[name].items():
            print(
                f"  {k:<22} mean {r['mean']:+.3f}  sd {r['sd']:.3f}  CVaR95 {r['cvar95']:.3f}  "
                f"risk {r['risk']:.4f} +/- {r['risk_se']:.4f}"
            )
    (ROOT / "docs" / "data" / "deep_hedging.json").write_text(
        json.dumps(results, indent=2) + "\n", newline="\n"
    )

    net = hedgers["gbm", 0]
    network = {
        "strike": K,
        "t": T,
        "vol": VOL,
        "scale": net.scale,
        "cost": COST,
        "weights": [np.round(w.astype(float), 5).tolist() for w in net.net.weights],
        "biases": [np.round(b.astype(float), 5).tolist() for b in net.net.biases],
    }
    (ROOT / "docs" / "data" / "network.json").write_text(
        json.dumps(network, separators=(",", ":")) + "\n", newline="\n"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    bins = np.linspace(-2.5, 1.5, 90)
    for ax, name in zip(axes, ("gbm", "heston")):
        for k, color in (("BS delta", ORANGE), ("tuned band", AQUA), ("network (seed 0)", BLUE)):
            ax.hist(
                samples[name][k],
                bins=bins,
                histtype="step",
                lw=2,
                density=True,
                color=color,
                label=k,
            )
        title = "GBM" if name == "gbm" else "Heston"
        ax.set(title=f"Hedged P&L, {title}", xlabel="P&L per share", ylabel="density")
        ax.legend()
    spots = np.linspace(90, 110, 201)
    tau = T / 2
    for held, color in zip((0.2, 0.5, 0.8), BLUES):
        out, _ = net.net.forward(net.inputs(spots, tau, held))
        axes[2].plot(
            spots, 1 / (1 + np.exp(-out[:, 0])), color=color, label=f"network, holding {held}"
        )
    axes[2].plot(spots, bs.delta(spots, K, tau, 0.0, VOL), color=ORANGE, label="BS delta")
    axes[2].set(title="Learned hedge, halfway to expiry", xlabel="spot", ylabel="shares held")
    axes[2].legend()
    save(fig, "deep_hedging")


if __name__ == "__main__":
    main()
