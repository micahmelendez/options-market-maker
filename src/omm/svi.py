"""Raw SVI slices: w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)).

k is log(strike / forward) and w is total implied variance, vol^2 * T
(Gatheral, 2004).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def total_variance(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x**2 + self.sigma**2))

    def vol(self, k, t):
        return np.sqrt(self.total_variance(k) / t)

    def density_factor(self, k):
        """Gatheral's g(k). Negative values mean butterfly arbitrage."""
        x = np.asarray(k, dtype=float) - self.m
        root = np.sqrt(x**2 + self.sigma**2)
        w = self.total_variance(k)
        d1 = self.b * (self.rho + x / root)
        d2 = self.b * self.sigma**2 / root**3
        return (1 - np.asarray(k) * d1 / (2 * w)) ** 2 - d1**2 / 4 * (1 / w + 0.25) + d2 / 2


def fit(k, total_variance, weights=None) -> SVI:
    """Weighted least-squares fit, from several starting points."""
    k, w = np.asarray(k, dtype=float), np.asarray(total_variance, dtype=float)
    weights = np.ones_like(w) if weights is None else np.asarray(weights, dtype=float)
    scale = w.mean()
    lower = [-2 * w.max(), 1e-8, -0.999, k.min() - 0.5, 1e-4]
    upper = [w.max(), 10.0, 0.999, k.max() + 0.5, 2.0]

    def residuals(p):
        slice_ = SVI(*p)
        # keep the minimum total variance positive
        floor = p[0] + p[1] * p[4] * np.sqrt(1 - p[2] ** 2)
        return np.r_[weights * (slice_.total_variance(k) - w) / scale, 1e3 * min(floor, 0.0)]

    best = None
    slope = max((w.max() - w.min()) / (np.ptp(k) + 1e-12), 1e-3)
    for rho in (-0.7, -0.2, 0.3):
        for sigma in (0.03, 0.15):
            start = [0.5 * w.min(), slope, rho, k[np.argmin(w)], sigma]
            result = least_squares(
                residuals,
                np.clip(start, lower, upper),
                bounds=(lower, upper),
                x_scale=[scale, slope, 0.5, 0.1, 0.1],
            )
            if best is None or result.cost < best.cost:
                best = result
    return SVI(*map(float, best.x))
