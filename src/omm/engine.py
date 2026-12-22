"""ctypes wrapper around the C++ order book, with the interface of ``omm.orderbook``.

Build the library first with ``python engine/build.py``. Prices must lie in
[0, n_ticks).
"""

from __future__ import annotations

import ctypes
import pathlib
import sys

import numpy as np

from omm.orderbook import BUY, SELL, Trade

_NAME = {"win32": "_engine.dll", "darwin": "_engine.dylib"}.get(sys.platform, "_engine.so")
LIBRARY = pathlib.Path(__file__).with_name(_NAME)


LIMIT, CANCEL, MARKET = 0, 1, 2
OPS = np.dtype(
    [("kind", "i4"), ("side", "i4"), ("price", "i4"), ("qty", "i4"), ("id", "u4")]
)
TRADES = np.dtype([("maker_id", "u4"), ("taker_id", "u4"), ("price", "i4"), ("qty", "i4")])


class _Trade(ctypes.Structure):
    _fields_ = [
        ("maker_id", ctypes.c_uint32),
        ("taker_id", ctypes.c_uint32),
        ("price", ctypes.c_int32),
        ("qty", ctypes.c_int32),
    ]


def available() -> bool:
    return LIBRARY.exists()


def _load() -> ctypes.CDLL:
    if not available():
        raise RuntimeError("C++ engine is not built: run `python engine/build.py`")
    lib = ctypes.CDLL(str(LIBRARY))
    book, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
    signatures = {
        "new": (book, [i32]),
        "free": (None, [book]),
        "limit": (u32, [book, i32, i32, i32]),
        "market": (u32, [book, i32, i32]),
        "cancel": (i32, [book, u32]),
        "process": (None, [book, ctypes.c_void_p, ctypes.c_size_t]),
        "trade_count": (ctypes.c_size_t, [book]),
        "trades": (ctypes.POINTER(_Trade), [book]),
        "best_bid": (i32, [book]),
        "best_ask": (i32, [book]),
        "size": (ctypes.c_size_t, [book]),
        "quantity_at": (ctypes.c_int64, [book, i32, i32]),
    }
    for name, (restype, argtypes) in signatures.items():
        f = getattr(lib, f"omm_book_{name}")
        f.restype, f.argtypes = restype, argtypes
    return lib


class EngineBook:
    def __init__(self, n_ticks: int = 10_000) -> None:
        self._handle = None
        self._lib = _load()
        self._n_ticks = n_ticks
        self._handle = self._lib.omm_book_new(n_ticks)

    def __del__(self) -> None:
        if self._handle:
            self._lib.omm_book_free(self._handle)
            self._handle = None

    def _trades(self) -> list[Trade]:
        raw = self._lib.omm_book_trades(self._handle)
        n = self._lib.omm_book_trade_count(self._handle)
        return [Trade(t.maker_id, t.taker_id, t.price, t.qty) for t in raw[:n]] if n else []

    def limit(self, side: int, price: int, qty: int) -> tuple[int, list[Trade]]:
        if side not in (BUY, SELL) or qty <= 0 or not 0 <= price < self._n_ticks:
            raise ValueError("invalid order")
        order_id = self._lib.omm_book_limit(self._handle, side, price, qty)
        return order_id, self._trades()

    def market(self, side: int, qty: int) -> tuple[int, list[Trade]]:
        if side not in (BUY, SELL) or qty <= 0:
            raise ValueError("invalid order")
        order_id = self._lib.omm_book_market(self._handle, side, qty)
        return order_id, self._trades()

    def cancel(self, order_id: int) -> bool:
        return bool(self._lib.omm_book_cancel(self._handle, order_id))

    def process(self, ops: np.ndarray) -> np.ndarray:
        """Run a batch of operations (dtype ``OPS``) in one call; returns the trades.

        Much faster than one call per order. Invalid operations are ignored.
        """
        ops = np.ascontiguousarray(ops, dtype=OPS)
        self._lib.omm_book_process(self._handle, ops.ctypes.data, len(ops))
        n = self._lib.omm_book_trade_count(self._handle)
        raw = self._lib.omm_book_trades(self._handle)
        if n == 0:
            return np.empty(0, dtype=TRADES)
        return np.ctypeslib.as_array(raw, shape=(n,)).astype(TRADES, copy=True)

    @property
    def best_bid(self) -> int | None:
        price = self._lib.omm_book_best_bid(self._handle)
        return None if price < 0 else price

    @property
    def best_ask(self) -> int | None:
        price = self._lib.omm_book_best_ask(self._handle)
        return None if price < 0 else price

    def quantity_at(self, side: int, price: int) -> int:
        return self._lib.omm_book_quantity_at(self._handle, side, price)

    def __len__(self) -> int:
        return self._lib.omm_book_size(self._handle)
