import datetime as dt
import io
import json

import numpy as np
import pytest

from omm import chain, heston
from omm.implied_vol import implied_vol

MODEL = heston.Heston(v0=0.025, kappa=2.0, theta=0.04, xi=0.7, rho=-0.7)
DAY = dt.date(2026, 3, 2)
SPOT, RATE, DIVIDEND = 600.0, 0.04, 0.012


def forward(t):
    return SPOT * np.exp((RATE - DIVIDEND) * t)


def make_rows(days=(18, 46, 109), itm_spread=0.02):
    """A chain priced under Heston and quoted in cents, as the database returns it."""
    rows = []
    for n in days:
        t, strikes = n / 365, np.arange(450.0, 700.0, 5.0)
        for side in ("Call", "Put"):
            call = side == "Call"
            prices = heston.price(MODEL, forward(t), strikes, t, np.exp(-RATE * t), call=call)
            for k, x in zip(strikes, prices):
                in_the_money = (k < forward(t)) == call
                rows.append(
                    {
                        "expiration": (DAY + dt.timedelta(days=n)).isoformat(),
                        "strike": f"{k:.2f}",
                        "call_put": side,
                        "bid": f"{max(x - 0.01, 0):.2f}",
                        "ask": f"{x - 0.01 + (itm_spread if in_the_money else 0.02):.2f}",
                    }
                )
    return rows


@pytest.fixture
def expiries():
    return chain.expiries(make_rows(), DAY)


def test_expiries(expiries):
    assert [e.date for e in expiries] == [
        dt.date(2026, 3, 20),
        dt.date(2026, 4, 17),
        dt.date(2026, 6, 19),
    ]
    first = expiries[0]
    assert first.t == pytest.approx(18 / 365)
    assert len(first.strikes) == 50 and np.all(np.diff(first.strikes) > 0)
    assert np.all(first.call_ask > first.call_bid)


def test_incomplete_and_expired_quotes_are_dropped():
    row = {"expiration": "2026-03-20", "strike": "600.00", "bid": "5.00", "ask": "5.10"}
    rows = [
        {**row, "call_put": "Call"},
        {**row, "call_put": "Put", "bid": None},
        {**row, "call_put": "Call", "strike": "610.00"},  # no put
        {**row, "call_put": "Call", "expiration": "2026-03-02"},
        {**row, "call_put": "Put", "expiration": "2026-03-02"},
    ]
    (only,) = chain.expiries(rows, DAY)
    assert only.strikes.tolist() == [600.0]
    assert only.put_bid.tolist() == [0.0]


def test_forward_from_parity(expiries):
    for e in expiries:
        assert chain.implied_forward(e, np.exp(-RATE * e.t)) == pytest.approx(
            forward(e.t), abs=0.01
        )


def test_wide_in_the_money_quotes():
    # real in-the-money quotes are dollars wide, with a mid well above fair value
    for e in chain.expiries(make_rows(itm_spread=2.0), DAY):
        s = chain.vol_slice(e)
        model = heston.price(MODEL, forward(e.t), s.strikes, e.t)
        exact = implied_vol(model, forward(e.t), s.strikes, e.t, 0.0)
        np.testing.assert_allclose(s.vols, exact, atol=3e-3)


def test_slices_match_the_model(expiries):
    for e in expiries:
        s = chain.vol_slice(e)
        model = heston.price(MODEL, s.forward, s.strikes, s.t)
        np.testing.assert_allclose(
            s.vols, implied_vol(model, s.forward, s.strikes, s.t, 0.0), atol=3e-3
        )
        assert len(s.strikes) > 15


def test_calibration_from_quotes(expiries):
    fitted, rmse = heston.calibrate([chain.vol_slice(e) for e in expiries])
    assert rmse < 0.1
    assert fitted.rho == pytest.approx(MODEL.rho, abs=0.05)
    assert fitted.v0 == pytest.approx(MODEL.v0, abs=0.002)


@pytest.fixture
def server(monkeypatch):
    """Stands in for the database: records the URLs and returns ``reply``."""
    urls, reply = [], {}

    def urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(json.dumps({"data": reply}).encode())

    monkeypatch.setattr(chain.urllib.request, "urlopen", urlopen)
    return urls, reply


def test_download(server):
    urls, reply = server
    rows = make_rows(days=(18,))
    reply.update(
        status="success",
        columns=[{"name": name} for name in rows[0]],
        rows=[list(row.values()) for row in rows],
    )
    assert chain.download("SPY", DAY) == rows
    assert "2026-03-02" in urls[0] and "SPY" in urls[0]
    reply.update(rows=[])
    with pytest.raises(ValueError, match="no SPY quotes"):
        chain.download("SPY", DAY)


def test_database_errors_are_raised(server):
    _, reply = server
    reply.update(status="error", rows=[], message="context deadline exceeded")
    with pytest.raises(RuntimeError, match="deadline"):
        chain.newest_date()
