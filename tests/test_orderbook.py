import random

import pytest

from omm.orderbook import BUY, SELL, OrderBook, Trade


def test_empty_book():
    book = OrderBook()
    assert book.best_bid is None and book.best_ask is None
    assert book.market(BUY, 5)[1] == []
    assert len(book) == 0


def test_price_then_time_priority():
    book = OrderBook()
    first, _ = book.limit(SELL, 101, 5)
    better, _ = book.limit(SELL, 100, 5)
    second, _ = book.limit(SELL, 101, 5)
    taker, trades = book.limit(BUY, 101, 12)
    assert trades == [
        Trade(better, taker, 100, 5),
        Trade(first, taker, 101, 5),
        Trade(second, taker, 101, 2),
    ]
    assert book.depth(SELL) == [(101, 3)]
    assert book.best_bid is None


def test_partial_fill_rests():
    book = OrderBook()
    book.limit(SELL, 100, 3)
    order, trades = book.limit(BUY, 100, 10)
    assert sum(t.qty for t in trades) == 3
    assert book.best_bid == 100 and book.best_ask is None
    assert book.depth(BUY) == [(100, 7)]
    assert book.cancel(order)
    assert len(book) == 0


def test_partially_filled_maker_keeps_priority():
    book = OrderBook()
    first, _ = book.limit(BUY, 50, 10)
    book.limit(BUY, 50, 10)
    book.market(SELL, 4)
    _, trades = book.market(SELL, 6)
    assert [t.maker_id for t in trades] == [first]


def test_cancel():
    book = OrderBook()
    order, _ = book.limit(BUY, 99, 1)
    book.limit(BUY, 98, 1)
    assert book.cancel(order)
    assert not book.cancel(order)
    assert not book.cancel(12345)
    assert book.best_bid == 98


def test_market_order_discards_remainder():
    book = OrderBook()
    book.limit(SELL, 100, 3)
    _, trades = book.market(BUY, 10)
    assert sum(t.qty for t in trades) == 3
    assert len(book) == 0


@pytest.mark.parametrize("side, qty", [(0, 1), (BUY, 0), (SELL, -3)])
def test_invalid_orders(side, qty):
    with pytest.raises(ValueError):
        OrderBook().limit(side, 100, qty)


def test_random_flow_keeps_invariants():
    gen = random.Random(1)
    book, ids = OrderBook(), []
    added = traded = cancelled = 0
    resting = {}
    for _ in range(20_000):
        if ids and gen.random() < 0.3:
            order = ids.pop(gen.randrange(len(ids)))
            if book.cancel(order):
                cancelled += resting.pop(order)
            continue
        side, qty = gen.choice((BUY, SELL)), gen.randint(1, 20)
        order, trades = book.limit(side, 1_000 + gen.randint(-10, 10), qty)
        added += qty
        filled = 0
        for t in trades:
            filled += t.qty
            resting[t.maker_id] -= t.qty
        traded += filled
        resting[order] = qty - filled
        ids.append(order)
        if book.best_bid is not None and book.best_ask is not None:
            assert book.best_bid < book.best_ask
    left = sum(q for s in (BUY, SELL) for _, q in book.depth(s, 100))
    assert added == 2 * traded + cancelled + left
