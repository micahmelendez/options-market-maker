"""Option chains from the CSV that Cboe's delayed-quotes page exports.

Each row holds the call and the put for one strike and expiry. Implied vols are
computed from mid quotes of out-of-the-money options, against the forward implied
by put-call parity.
"""

from __future__ import annotations

import csv
import datetime as dt
import pathlib
import re
from dataclasses import dataclass

import numpy as np

from omm.implied_vol import Slice, implied_vol

_OSI = re.compile(r"^([A-Z^]+)\s*(\d{6})([CP])(\d{8})$")
_STAMP = re.compile(r"([A-Z][a-z]+ \d{1,2}, \d{4}) at (\d{1,2}:\d{2} [AP]M)")


@dataclass(frozen=True)
class Expiry:
    date: dt.date
    t: float  # years
    strikes: np.ndarray
    call_bid: np.ndarray
    call_ask: np.ndarray
    put_bid: np.ndarray
    put_ask: np.ndarray


@dataclass(frozen=True)
class Chain:
    as_of: dt.datetime
    spot: float
    expiries: list[Expiry]


def read_cboe_csv(path: str | pathlib.Path) -> Chain:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    start = next(i for i, row in enumerate(rows) if "Strike" in row and "Calls" in row)
    preamble = " ".join(cell for row in rows[:start] for cell in row)
    day, clock = _STAMP.search(preamble).groups()
    as_of = dt.datetime.strptime(f"{day} {clock}", "%B %d, %Y %I:%M %p")
    spot = float(re.search(r"Last:\s*([\d.,]+)", preamble).group(1).replace(",", ""))

    header = rows[start]
    calls, puts = header.index("Calls"), header.index("Puts")
    columns = [header.index("Bid", calls), header.index("Ask", calls)]
    columns += [header.index("Bid", puts), header.index("Ask", puts)]
    table: dict[dt.date, list[list[float]]] = {}
    for row in rows[start + 1 :]:
        match = _OSI.match(row[calls].strip()) if len(row) == len(header) else None
        if match:
            date = dt.datetime.strptime(match.group(2), "%y%m%d").date()
            strike = int(match.group(4)) / 1000
            table.setdefault(date, []).append([strike, *(float(row[c] or 0) for c in columns)])

    expiries = []
    for date, quotes in sorted(table.items()):
        close = dt.datetime.combine(date, dt.time(16))
        t = (close - as_of).total_seconds() / (365 * 86_400)
        if t > 0:
            expiries.append(Expiry(date, t, *np.array(sorted(quotes)).T))
    return Chain(as_of, spot, expiries)


def implied_forward(expiry: Expiry, spot: float, width: float = 0.05) -> tuple[float, float]:
    """Forward and discount factor from a spread-weighted fit of C - P = D (F - K)."""
    e = expiry
    use = (e.call_bid > 0) & (e.put_bid > 0) & (np.abs(e.strikes / spot - 1) < width)
    if use.sum() < 3:
        raise ValueError(f"too few two-sided quotes at {e.date}")
    parity = 0.5 * (e.call_bid + e.call_ask - e.put_bid - e.put_ask)[use]
    noise = np.maximum((e.call_ask - e.call_bid + e.put_ask - e.put_bid)[use], 0.01)
    slope, intercept = np.polyfit(e.strikes[use] - spot, parity, 1, w=1.0 / noise)
    return spot - intercept / slope, -slope


def vol_slice(
    expiry: Expiry, spot: float, min_bid: float = 0.05, max_spread: float = 0.3, n_sd: float = 4.0
) -> Slice:
    """Implied vols of the liquid out-of-the-money options at one expiry.

    Drops quotes with a low bid, with a spread wider than ``max_spread`` of mid,
    or more than ``n_sd`` standard deviations from the forward.
    """
    e = expiry
    forward, discount = implied_forward(e, spot)
    call = e.strikes >= forward
    bid, ask = np.where(call, e.call_bid, e.put_bid), np.where(call, e.call_ask, e.put_ask)
    mid = 0.5 * (bid + ask)
    with np.errstate(divide="ignore", invalid="ignore"):
        liquid = (bid >= min_bid) & ((ask - bid) / mid <= max_spread)
    vols = implied_vol(mid / discount, forward, e.strikes, e.t, 0.0, call=call)
    k = np.log(e.strikes / forward)
    usable = liquid & np.isfinite(vols)
    if not usable.any():
        raise ValueError(f"no liquid quotes at {e.date}")
    atm = vols[usable][np.argmin(np.abs(k[usable]))]
    keep = usable & (np.abs(k) <= n_sd * atm * np.sqrt(e.t))
    return Slice(e.t, float(forward), e.strikes[keep], vols[keep])
