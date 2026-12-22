"""Limit order book with price-time priority. Prices are integer ticks."""

from __future__ import annotations

import heapq
from collections import OrderedDict
from dataclasses import dataclass

BUY, SELL = 1, -1


@dataclass(frozen=True)
class Trade:
    maker_id: int
    taker_id: int
    price: int
    qty: int


class OrderBook:
    def __init__(self) -> None:
        # side -> price -> {order id: remaining quantity}, oldest order first
        self._levels: dict[int, dict[int, OrderedDict[int, int]]] = {BUY: {}, SELL: {}}
        # heaps of candidate best prices; emptied levels are dropped lazily
        self._heaps: dict[int, list[int]] = {BUY: [], SELL: []}
        self._orders: dict[int, tuple[int, int]] = {}
        self._next_id = 1

    def _best(self, side: int) -> int | None:
        heap, levels = self._heaps[side], self._levels[side]
        while heap:
            price = -side * heap[0]
            if price in levels:
                return price
            heapq.heappop(heap)
        return None

    @property
    def best_bid(self) -> int | None:
        return self._best(BUY)

    @property
    def best_ask(self) -> int | None:
        return self._best(SELL)

    def limit(self, side: int, price: int, qty: int) -> tuple[int, list[Trade]]:
        """Match against the other side up to ``price``; any remainder rests in the book."""
        order_id, trades, left = self._match(side, price, qty)
        if left:
            level = self._levels[side].get(price)
            if level is None:
                level = self._levels[side][price] = OrderedDict()
                heapq.heappush(self._heaps[side], -side * price)
            level[order_id] = left
            self._orders[order_id] = (side, price)
        return order_id, trades

    def market(self, side: int, qty: int) -> tuple[int, list[Trade]]:
        """Match at any price; an unfilled remainder is discarded."""
        order_id, trades, _ = self._match(side, None, qty)
        return order_id, trades

    def cancel(self, order_id: int) -> bool:
        """Remove a resting order. False if it is unknown, filled or already cancelled."""
        entry = self._orders.pop(order_id, None)
        if entry is None:
            return False
        side, price = entry
        level = self._levels[side][price]
        del level[order_id]
        if not level:
            del self._levels[side][price]
        return True

    def depth(self, side: int, n_levels: int = 5) -> list[tuple[int, int]]:
        """(price, total quantity) for the best ``n_levels`` prices."""
        prices = sorted(self._levels[side], reverse=side == BUY)[:n_levels]
        return [(p, sum(self._levels[side][p].values())) for p in prices]

    def __len__(self) -> int:
        return len(self._orders)

    def _match(self, side: int, price: int | None, qty: int) -> tuple[int, list[Trade], int]:
        if side not in (BUY, SELL):
            raise ValueError("side must be BUY or SELL")
        if qty <= 0:
            raise ValueError("quantity must be positive")
        order_id = self._next_id
        self._next_id += 1
        trades: list[Trade] = []
        while qty:
            best = self._best(-side)
            if best is None or (price is not None and side * (best - price) > 0):
                break
            level = self._levels[-side][best]
            maker_id, available = next(iter(level.items()))
            fill = min(qty, available)
            trades.append(Trade(maker_id, order_id, best, fill))
            qty -= fill
            if fill == available:
                self.cancel(maker_id)
            else:
                level[maker_id] = available - fill
        return order_id, trades, qty
