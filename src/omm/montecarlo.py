"""Monte Carlo utilities: discrete games, random walks, ruin probabilities.

All sampling functions take an explicit ``numpy.random.Generator`` so results
are reproducible from a seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def simulate_game(
    outcomes: ArrayLike,
    probabilities: ArrayLike,
    n_plays: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate independent plays of a game with discrete payoffs.

    Parameters
    ----------
    outcomes : payoff of each possible result.
    probabilities : probability of each result, same order as ``outcomes``.
    n_plays : number of plays.
    rng : random generator.

    Returns
    -------
    ndarray of shape (n_plays,) with the payoff of each play.

    Raises
    ------
    ValueError
        If the lengths differ, a probability is negative, or the probabilities
        do not sum to 1.
    """
    return rng.choice(np.asarray(outcomes), size=n_plays, p=np.asarray(probabilities, dtype=float))


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    std: float
    stderr: float


def summarize(samples: ArrayLike) -> Summary:
    """Sample size, mean, sample standard deviation (ddof=1) and standard error of the mean."""
    x = np.asarray(samples, dtype=float)
    std = float(x.std(ddof=1))
    return Summary(n=x.size, mean=float(x.mean()), std=std, stderr=std / float(np.sqrt(x.size)))


def random_walks(
    step_values: ArrayLike,
    step_probabilities: ArrayLike,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Running totals of i.i.d. discrete steps, starting at 0.

    Returns
    -------
    ndarray of shape (n_paths, n_steps + 1); column 0 is all zeros.
    """
    steps = simulate_game(step_values, step_probabilities, n_paths * n_steps, rng)
    steps = steps.reshape(n_paths, n_steps)
    start = np.zeros((n_paths, 1), dtype=steps.dtype)
    return np.hstack([start, np.cumsum(steps, axis=1)])


def ruin_probability(paths: np.ndarray, bankroll: float) -> float:
    """Fraction of paths that ever reach ``-bankroll`` or below."""
    return float((np.min(paths, axis=1) <= -bankroll).mean())


def hit_probability(paths: np.ndarray, target: float) -> float:
    """Fraction of paths that ever reach ``target`` or above."""
    return float((np.max(paths, axis=1) >= target).mean())
