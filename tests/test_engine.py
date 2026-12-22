import random

import numpy as np
import pytest

from omm import engine
from omm.orderbook import BUY, SELL, OrderBook

pytestmark = pytest.mark.skipif(not engine.available(), reason="C++ engine not built")


@pytest.mark.parametrize("seed", range(5))
def test_matches_python_book(seed):
    gen = random.Random(seed)
    python, cpp = OrderBook(), engine.EngineBook(1_000)
    issued = 0
    for _ in range(20_000):
        u, side, qty = gen.random(), gen.choice((BUY, SELL)), gen.randint(1, 20)
        if u < 0.35 and issued:
            order = gen.randint(1, issued + 3)
            assert python.cancel(order) == cpp.cancel(order)
        elif u < 0.45:
            assert python.market(side, qty) == cpp.market(side, qty)
            issued += 1
        else:
            price = min(max(int(gen.gauss(500, 60)), 0), 999)
            assert python.limit(side, price, qty) == cpp.limit(side, price, qty)
            issued += 1
        assert (python.best_bid, python.best_ask, len(python)) == (
            cpp.best_bid,
            cpp.best_ask,
            len(cpp),
        )
    for side in (BUY, SELL):
        for price, qty in python.depth(side, 1_000):
            assert cpp.quantity_at(side, price) == qty


def test_batch_matches_single_calls():
    gen = np.random.default_rng(3)
    ops = np.zeros(20_000, dtype=engine.OPS)
    ops["kind"] = gen.choice(
        [engine.LIMIT, engine.CANCEL, engine.MARKET], 20_000, p=[0.6, 0.35, 0.05]
    )
    ops["side"] = gen.choice([BUY, SELL], 20_000)
    ops["price"] = gen.integers(450, 550, 20_000)
    ops["qty"] = gen.integers(1, 20, 20_000)
    ops["id"] = gen.integers(1, np.arange(20_000) + 2)
    single, batch = OrderBook(), engine.EngineBook(1_000)
    expected = []
    for kind, side, price, qty, order in ops.tolist():
        if kind == engine.CANCEL:
            single.cancel(order)
        elif kind == engine.LIMIT:
            expected += single.limit(side, price, qty)[1]
        else:
            expected += single.market(side, qty)[1]
    trades = batch.process(ops)
    assert trades.tolist() == [(t.maker_id, t.taker_id, t.price, t.qty) for t in expected]
    assert len(trades) > 1_000
    assert len(single) == len(batch)
    assert len(batch.process(ops[:0])) == 0


def test_invalid_orders():
    book = engine.EngineBook(100)
    for args in ((0, 10, 1), (BUY, 100, 1), (BUY, -1, 1), (BUY, 10, 0)):
        with pytest.raises(ValueError):
            book.limit(*args)
    with pytest.raises(ValueError):
        book.market(BUY, 0)
