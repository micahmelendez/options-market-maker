"""Deep hedging (Buehler et al., 2019) of a short call with proportional costs.

One network is applied at every rebalancing date. Its inputs are the scaled
log-moneyness, the square root of the remaining time, any extra market features,
and the current holding; its output is the new holding. Because the holding feeds
into the next date, training backpropagates through the whole path.
"""

from __future__ import annotations

import numpy as np

from omm.nn import MLP, Adam


def entropic_risk(pnl: np.ndarray, risk_aversion: float) -> float:
    """log E[exp(-a X)] / a, the cash that makes an exponential-utility trader indifferent."""
    x = -risk_aversion * np.asarray(pnl, dtype=float)
    top = x.max()
    return float((top + np.log(np.mean(np.exp(x - top)))) / risk_aversion)


class DeepHedger:
    def __init__(
        self,
        strike: float,
        t: float,
        cost: float,
        risk_aversion: float,
        rng: np.random.Generator,
        n_extra: int = 0,
        hidden: tuple[int, ...] = (24, 24),
        vol_scale: float = 0.2,
        dtype=np.float32,
    ) -> None:
        self.strike, self.t, self.cost, self.risk_aversion = strike, t, cost, risk_aversion
        self.scale = vol_scale * np.sqrt(t)
        self.dtype = dtype
        self.net = MLP([3 + n_extra, *hidden, 1], rng, dtype)

    def inputs(self, spot, tau, held, extra=None) -> np.ndarray:
        columns = [
            np.log(spot / self.strike) / self.scale,
            np.sqrt(tau / self.t),
            *(extra or []),
            held,
        ]
        return np.stack(np.broadcast_arrays(*columns), axis=1).astype(self.dtype)

    def _rollout(self, paths, extra):
        n_paths, n_steps = paths.shape[0], paths.shape[1] - 1
        positions = np.empty((n_paths, n_steps), dtype=self.dtype)
        caches = []
        held = np.zeros(n_paths, dtype=self.dtype)
        for j in range(n_steps):
            features = None if extra is None else [e[:, j] for e in extra]
            tau = self.t * (1.0 - j / n_steps)
            out, cache = self.net.forward(self.inputs(paths[:, j], tau, held, features))
            held = 1.0 / (1.0 + np.exp(-out[:, 0]))
            positions[:, j] = held
            caches.append(cache)
        return positions, caches

    def positions(self, paths: np.ndarray, extra=None) -> np.ndarray:
        return self._rollout(paths, extra)[0]

    def loss_and_grads(self, paths: np.ndarray, extra=None):
        """Entropic risk of the hedged short call (zero rates, no premium) and its gradient."""
        positions, caches = self._rollout(paths, extra)
        n_steps = positions.shape[1]
        padded = np.pad(positions, ((0, 0), (1, 1)))
        trades = np.diff(padded, axis=1)
        moves = np.diff(paths, axis=1)
        pnl = (
            (positions * moves).sum(axis=1)
            - self.cost * (np.abs(trades) * paths).sum(axis=1)
            - np.maximum(paths[:, -1] - self.strike, 0.0)
        )
        x = -self.risk_aversion * pnl
        weights = np.exp(x - x.max())
        weights /= weights.sum()  # -dL/dpnl

        charge = self.cost * np.sign(trades) * paths
        direct = -weights[:, None] * (moves - charge[:, :-1] + charge[:, 1:])
        totals = [np.zeros_like(p) for p in self.net.params]
        carry = 0.0
        for j in reversed(range(n_steps)):
            h = positions[:, j]
            grad_out = ((direct[:, j] + carry) * h * (1.0 - h)).astype(self.dtype)
            grads, grad_in = self.net.backward(caches[j], grad_out[:, None])
            for total, g in zip(totals, grads):
                total += g
            carry = grad_in[:, -1]
        return entropic_risk(pnl, self.risk_aversion), totals

    def train(self, sample_paths, n_iterations: int, lr: float = 5e-3, log_every: int = 0):
        """Minimise the risk on fresh paths from ``sample_paths()`` -> (paths, extra)."""
        optimiser = Adam(self.net.params, lr)
        history = []
        for i in range(n_iterations):
            optimiser.lr = lr * 0.5 * (1.0 + np.cos(np.pi * i / n_iterations)) + 1e-5
            paths, extra = sample_paths()
            loss, grads = self.loss_and_grads(paths, extra)
            optimiser.step(grads)
            history.append(loss)
            if log_every and (i + 1) % log_every == 0:
                print(f"iteration {i + 1:>5}: risk {np.mean(history[-log_every:]):.4f}", flush=True)
        return history
