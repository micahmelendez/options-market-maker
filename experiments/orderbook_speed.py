"""Speed of the order book from Python: pure Python, and C++ through ctypes.

Same flow as engine/benchmark.cpp, which times the C++ book without Python.
"""

import random
import time

import numpy as np

from omm import engine
from omm.orderbook import BUY, SELL, OrderBook

PRELOAD, N = 100_000, 300_000


def make_flow(seed: int = 42) -> np.ndarray:
    gen = random.Random(seed)
    book, live, ops, mid = OrderBook(), [], [], 5_000.0
    while len(ops) < PRELOAD + N:
        preload = len(ops) < PRELOAD
        mid += 0.0 if preload else gen.gauss(0.0, 0.05)
        u = 0.45 if preload else gen.random()
        if u < 0.45 and len(book) < PRELOAD:
            u = 0.45  # add instead, to hold the depth
        if u < 0.45:
            while live:
                i = gen.randrange(len(live))
                live[i], live[-1] = live[-1], live[i]
                order = live.pop()
                if book.cancel(order):
                    ops.append((engine.CANCEL, BUY, 0, 0, order))
                    break
        else:
            side = gen.choice((BUY, SELL))
            offset = -5 if u >= 0.95 else 1 + min(int(gen.expovariate(0.1625)), 500)
            price, qty = int(mid) - side * offset, gen.randint(1, 10)
            live.append(book.limit(side, price, qty)[0])
            ops.append((engine.LIMIT, side, price, qty, 0))
    return np.array(ops, dtype=engine.OPS)


def one_by_one(book, ops) -> None:
    for kind, side, price, qty, order in ops:
        if kind == engine.CANCEL:
            book.cancel(order)
        else:
            book.limit(side, price, qty)


def main() -> None:
    ops = make_flow()
    setup, timed = ops[:PRELOAD].tolist(), ops[PRELOAD:]
    cases = [("Python", OrderBook, one_by_one, timed.tolist())]
    if engine.available():
        cases += [
            ("C++, one call per order", engine.EngineBook, one_by_one, timed.tolist()),
            ("C++, one batch call", engine.EngineBook, engine.EngineBook.process, timed),
        ]
    for name, make_book, run, flow in cases:
        times = []
        for _ in range(5):
            book = make_book()
            one_by_one(book, setup)
            start = time.perf_counter()
            run(book, flow)
            times.append((time.perf_counter() - start) / N * 1e9)
        ns = sorted(times)[2]
        print(f"{name:<25}{ns:7,.0f} ns/op  {1e3 / ns:6.2f} million ops/s")


if __name__ == "__main__":
    main()
