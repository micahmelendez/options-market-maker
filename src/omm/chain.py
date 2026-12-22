"""Option chains from the public ``post-no-preference/options`` database on DoltHub.

The database needs no account. It records quotes for a few expiries per symbol every
weekday, treated here as end-of-day quotes. Implied vols are computed from mid quotes
of out-of-the-money options, against the forward implied by put-call parity.
"""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

from omm.implied_vol import Slice, implied_vol

API = "https://www.dolthub.com/api/v2/databases/post-no-preference/options/sql"


@dataclass(frozen=True)
class Expiry:
    date: dt.date
    t: float  # years
    strikes: np.ndarray
    call_bid: np.ndarray
    call_ask: np.ndarray
    put_bid: np.ndarray
    put_ask: np.ndarray


def query(sql: str, timeout: int = 60) -> list[dict]:
    """Rows returned by a read-only query, which can take the server half a minute."""
    options = urllib.parse.urlencode({"ref": "master", "q": sql, "timeout_ms": 1000 * timeout})
    with urllib.request.urlopen(f"{API}?{options}", timeout=timeout + 30) as response:
        result = json.load(response)["data"]
    if result["status"] != "success":
        raise RuntimeError(f"DoltHub: {result.get('message') or result['status']}")
    names = [column["name"] for column in result["columns"]]
    return [dict(zip(names, row)) for row in result["rows"]]


def newest_date() -> dt.date:
    return dt.date.fromisoformat(query("SELECT MAX(date) AS date FROM option_chain")[0]["date"])


def download(symbol: str, date: dt.date) -> list[dict]:
    """Every quote for one symbol at the end of one day."""
    if not symbol.isalnum():
        raise ValueError(f"bad symbol {symbol!r}")
    rows = query(
        "SELECT expiration, strike, call_put, bid, ask FROM option_chain "
        f"WHERE date = '{date.isoformat()}' AND act_symbol = '{symbol}'"
    )
    if not rows:
        raise ValueError(f"no {symbol} quotes on {date}")
    return rows


def expiries(rows: list[dict], date: dt.date) -> list[Expiry]:
    """Quotes grouped by expiry, keeping strikes that have both a call and a put."""
    table: dict[str, dict[float, dict[str, tuple[float, float]]]] = {}
    for row in rows:
        strike = table.setdefault(row["expiration"], {}).setdefault(float(row["strike"]), {})
        strike[row["call_put"]] = (float(row["bid"] or 0), float(row["ask"] or 0))
    result = []
    for day, strikes in sorted(table.items()):
        expiry = dt.date.fromisoformat(day)
        pairs = [(k, *q["Call"], *q["Put"]) for k, q in sorted(strikes.items()) if len(q) == 2]
        if expiry > date and pairs:
            result.append(Expiry(expiry, (expiry - date).days / 365, *np.array(pairs).T))
    return result


def implied_forward(expiry: Expiry, discount: float, width: float = 0.05) -> float:
    """Forward from put-call parity, C - P = D (F - K), averaged with weights 1 / spread^2.

    Uses strikes within ``width`` of the one where call and put cost the same.
    """
    e = expiry
    quoted = (e.call_bid > 0) & (e.put_bid > 0)
    if not quoted.any():
        raise ValueError(f"no two-sided quotes at {e.date}")
    parity = 0.5 * (e.call_bid + e.call_ask - e.put_bid - e.put_ask)
    spread = np.maximum(e.call_ask - e.call_bid + e.put_ask - e.put_bid, 0.01)
    center = e.strikes[quoted][np.argmin(np.abs(parity[quoted]))]
    near = quoted & (np.abs(e.strikes / center - 1) < width)
    return float(np.average((e.strikes + parity / discount)[near], weights=spread[near] ** -2))


def vol_slice(
    expiry: Expiry,
    rate: float = 0.04,
    min_bid: float = 0.05,
    max_spread: float = 0.3,
    n_sd: float = 4.0,
) -> Slice:
    """Implied vols of the liquid out-of-the-money options at one expiry.

    Drops quotes with a low bid, with a spread wider than ``max_spread`` of mid,
    or more than ``n_sd`` standard deviations from the forward.
    """
    e = expiry
    discount = np.exp(-rate * e.t)
    forward = implied_forward(e, discount)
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
    return Slice(e.t, forward, e.strikes[keep], vols[keep])
