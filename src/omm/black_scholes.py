"""Black-Scholes prices and Greeks for European options.

All functions broadcast over their arguments. ``q`` is a continuous dividend
yield. Greeks are per unit of the variable: vega per 1.00 of vol, theta per
year, rho per 1.00 of rate.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def norm_pdf(x):
    return np.exp(-0.5 * np.square(x)) / SQRT_2PI


def d1_d2(s, k, t, r, sigma, q=0.0):
    s, k, t, sigma = (np.asarray(a, dtype=float) for a in (s, k, t, sigma))
    vol = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r - q) * t) / vol + 0.5 * vol
    return d1, d1 - vol


def price(s, k, t, r, sigma, q=0.0, call=True):
    d1, d2 = d1_d2(s, k, t, r, sigma, q)
    w = np.where(call, 1.0, -1.0)
    return w * (s * np.exp(-q * t) * ndtr(w * d1) - k * np.exp(-r * t) * ndtr(w * d2))


def delta(s, k, t, r, sigma, q=0.0, call=True):
    d1, _ = d1_d2(s, k, t, r, sigma, q)
    w = np.where(call, 1.0, -1.0)
    return w * np.exp(-q * t) * ndtr(w * d1)


def gamma(s, k, t, r, sigma, q=0.0):
    d1, _ = d1_d2(s, k, t, r, sigma, q)
    return np.exp(-q * t) * norm_pdf(d1) / (s * sigma * np.sqrt(t))


def vega(s, k, t, r, sigma, q=0.0):
    d1, _ = d1_d2(s, k, t, r, sigma, q)
    return s * np.exp(-q * t) * norm_pdf(d1) * np.sqrt(t)


def theta(s, k, t, r, sigma, q=0.0, call=True):
    d1, d2 = d1_d2(s, k, t, r, sigma, q)
    w = np.where(call, 1.0, -1.0)
    decay = -s * np.exp(-q * t) * norm_pdf(d1) * sigma / (2.0 * np.sqrt(t))
    carry = w * (q * s * np.exp(-q * t) * ndtr(w * d1) - r * k * np.exp(-r * t) * ndtr(w * d2))
    return decay + carry


def rho(s, k, t, r, sigma, q=0.0, call=True):
    _, d2 = d1_d2(s, k, t, r, sigma, q)
    w = np.where(call, 1.0, -1.0)
    return w * k * t * np.exp(-r * t) * ndtr(w * d2)
