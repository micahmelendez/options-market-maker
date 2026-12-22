import csv
import datetime as dt

import numpy as np
import pytest

from omm import chain, heston
from omm.implied_vol import implied_vol

MODEL = heston.Heston(v0=0.025, kappa=2.0, theta=0.04, xi=0.7, rho=-0.7)
AS_OF = dt.datetime(2026, 3, 2, 11, 0)
SPOT, RATE, DIVIDEND = 600.0, 0.04, 0.012


def write_chain(path, days=(18, 46, 109)):
    """A chain priced under Heston, quoted in cents, in Cboe's CSV layout."""
    side = ["Last Sale", "Net", "Bid", "Ask", "Volume", "IV", "Delta", "Gamma", "Open Interest"]
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["SPDR S&P 500 ETF TRUST", f"Last: {SPOT}", "Change: 1.2"])
        out.writerow(["Date: March 2, 2026 at 11:00 AM EST", "Bid: 599.99", "Ask: 600.01"])
        out.writerow(["Expiration Date", "Calls", *side, "Strike", "Puts", *side])
        for n in days:
            date = AS_OF.date() + dt.timedelta(days=n)
            t = (dt.datetime.combine(date, dt.time(16)) - AS_OF).total_seconds() / (365 * 86_400)
            forward, discount = SPOT * np.exp((RATE - DIVIDEND) * t), np.exp(-RATE * t)
            strikes = np.arange(450.0, 700.0, 5.0)
            calls = heston.price(MODEL, forward, strikes, t, discount)
            puts = heston.price(MODEL, forward, strikes, t, discount, call=False)
            for k, c, p in zip(strikes, calls, puts):
                code = f"{date:%y%m%d}{{}}{int(k * 1000):08d}"
                quote = lambda x: [
                    0,
                    0,
                    f"{max(x - 0.01, 0):.4f}",
                    f"{x + 0.01:.4f}",
                    1,
                    0,
                    0,
                    0,
                    1,
                ]
                out.writerow(
                    [f"{date:%a %b %d %Y}", "SPY" + code.format("C"), *quote(c), f"{k:.3f}"]
                    + ["SPY" + code.format("P"), *quote(p)]
                )


@pytest.fixture
def quotes(tmp_path):
    write_chain(tmp_path / "chain.csv")
    return chain.read_cboe_csv(tmp_path / "chain.csv")


def test_read(quotes):
    assert quotes.as_of == AS_OF
    assert quotes.spot == SPOT
    assert [e.date for e in quotes.expiries] == [
        dt.date(2026, 3, 20),
        dt.date(2026, 4, 17),
        dt.date(2026, 6, 19),
    ]
    first = quotes.expiries[0]
    assert len(first.strikes) == 50
    assert first.t == pytest.approx((18 + 5 / 24) / 365)
    assert np.all(first.call_ask > first.call_bid)


def test_forward_from_parity(quotes):
    for e in quotes.expiries:
        forward, discount = chain.implied_forward(e, quotes.spot)
        assert forward == pytest.approx(SPOT * np.exp((RATE - DIVIDEND) * e.t), abs=0.01)
        assert discount == pytest.approx(np.exp(-RATE * e.t), abs=1e-4)


def test_slices_match_the_model(quotes):
    for e in quotes.expiries:
        s = chain.vol_slice(e, quotes.spot)
        model = heston.price(MODEL, s.forward, s.strikes, s.t)
        np.testing.assert_allclose(
            s.vols, implied_vol(model, s.forward, s.strikes, s.t, 0.0), atol=2e-3
        )
        assert len(s.strikes) > 15


def test_calibration_from_quotes(quotes):
    slices = [chain.vol_slice(e, quotes.spot) for e in quotes.expiries]
    fitted, rmse = heston.calibrate(slices)
    assert rmse < 0.1
    assert fitted.rho == pytest.approx(MODEL.rho, abs=0.05)
    assert fitted.v0 == pytest.approx(MODEL.v0, abs=0.002)
