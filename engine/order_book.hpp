// Limit order book with price-time priority over a fixed range of integer ticks.
//
// Price levels live in a flat array and hold intrusive doubly linked lists of
// orders. Order ids index straight into the order pool, so a cancel is O(1) and
// nothing is allocated per order once the pool has been reserved. The pool keeps a
// slot for every order ever submitted. A bitmap over the levels finds the next
// best price when a level empties.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace omm {

enum Side : std::int32_t { Buy = 1, Sell = -1 };

struct Trade {
    std::uint32_t maker_id;
    std::uint32_t taker_id;
    std::int32_t price;
    std::int32_t qty;
};

struct Op {
    enum Kind : std::int32_t { Limit = 0, Cancel = 1, Market = 2 };
    std::int32_t kind;
    std::int32_t side;
    std::int32_t price;
    std::int32_t qty;
    std::uint32_t id;  // order to cancel
};

class OrderBook {
public:
    static constexpr std::int32_t kNone = -1;

    explicit OrderBook(std::int32_t n_ticks, std::size_t reserve = 0)
        : n_ticks_(n_ticks), bids_(n_ticks), asks_(n_ticks) {
        orders_.reserve(reserve + 1);
        orders_.push_back({});  // id 0 marks the end of a list
    }

    // Matches up to `price`; the remainder rests. Returns the order id, or 0 for invalid input.
    template <class OnTrade>
    std::uint32_t limit(Side side, std::int32_t price, std::int32_t qty, OnTrade&& on_trade) {
        if (qty <= 0 || price < 0 || price >= n_ticks_) return 0;
        const std::uint32_t id = next_id();
        qty = side == Buy ? match<Buy>(price, qty, id, on_trade) : match<Sell>(price, qty, id, on_trade);
        if (qty > 0) rest(side, price, qty, id);
        return id;
    }

    // Matches at any price; the remainder is discarded.
    template <class OnTrade>
    std::uint32_t market(Side side, std::int32_t qty, OnTrade&& on_trade) {
        if (qty <= 0) return 0;
        const std::uint32_t id = next_id();
        if (side == Buy) match<Buy>(n_ticks_ - 1, qty, id, on_trade);
        else match<Sell>(0, qty, id, on_trade);
        return id;
    }

    bool cancel(std::uint32_t id) {
        if (!resting(id)) return false;
        unlink(id);
        return true;
    }

    // Invalid operations are ignored.
    template <class OnTrade>
    void apply(const Op& op, OnTrade&& on_trade) {
        const Side side = op.side > 0 ? Buy : Sell;
        if (op.kind == Op::Cancel) cancel(op.id);
        else if (op.kind == Op::Limit) limit(side, op.price, op.qty, on_trade);
        else if (op.kind == Op::Market) market(side, op.qty, on_trade);
    }

    bool resting(std::uint32_t id) const { return id != 0 && id < orders_.size() && orders_[id].qty != 0; }

    std::int32_t best_bid() const { return bids_.best; }
    std::int32_t best_ask() const { return asks_.best; }
    std::size_t size() const { return live_; }

    std::int64_t quantity_at(Side side, std::int32_t price) const {
        if (price < 0 || price >= n_ticks_) return 0;
        std::int64_t total = 0;
        const auto& levels = side == Buy ? bids_.levels : asks_.levels;
        for (auto id = levels[price].head; id; id = orders_[id].next) total += orders_[id].qty;
        return total;
    }

private:
    struct Order {
        std::uint32_t prev = 0, next = 0;
        std::int32_t price = 0;
        std::int32_t qty = 0;  // 0 once filled, cancelled or never rested
        Side side = Buy;
    };
    struct Level {
        std::uint32_t head = 0, tail = 0;
    };
    struct Ladder {
        explicit Ladder(std::int32_t n) : levels(n), occupied((n + 63) / 64) {}
        std::vector<Level> levels;
        std::vector<std::uint64_t> occupied;
        std::int32_t best = kNone;
    };

    std::uint32_t next_id() {
        orders_.push_back({});
        return static_cast<std::uint32_t>(orders_.size() - 1);
    }

    template <Side S, class OnTrade>
    std::int32_t match(std::int32_t price, std::int32_t qty, std::uint32_t id, OnTrade& on_trade) {
        Ladder& book = S == Buy ? asks_ : bids_;
        while (qty > 0 && book.best != kNone && (S == Buy ? book.best <= price : book.best >= price)) {
            const std::uint32_t maker_id = book.levels[book.best].head;
            Order& maker = orders_[maker_id];
            const std::int32_t fill = qty < maker.qty ? qty : maker.qty;
            on_trade(Trade{maker_id, id, maker.price, fill});
            qty -= fill;
            if (fill == maker.qty) unlink(maker_id);
            else maker.qty -= fill;
        }
        return qty;
    }

    void rest(Side side, std::int32_t price, std::int32_t qty, std::uint32_t id) {
        Ladder& book = side == Buy ? bids_ : asks_;
        Level& level = book.levels[price];
        orders_[id] = {level.tail, 0, price, qty, side};
        if (level.tail) orders_[level.tail].next = id;
        else {
            level.head = id;
            book.occupied[price >> 6] |= 1ull << (price & 63);
            if (book.best == kNone || (side == Buy ? price > book.best : price < book.best)) book.best = price;
        }
        level.tail = id;
        ++live_;
    }

    void unlink(std::uint32_t id) {
        Order& order = orders_[id];
        Ladder& book = order.side == Buy ? bids_ : asks_;
        Level& level = book.levels[order.price];
        if (order.prev) orders_[order.prev].next = order.next;
        else level.head = order.next;
        if (order.next) orders_[order.next].prev = order.prev;
        else level.tail = order.prev;
        order.qty = 0;
        --live_;
        if (!level.head) {
            book.occupied[order.price >> 6] &= ~(1ull << (order.price & 63));
            if (book.best == order.price) {
                book.best = order.side == Buy ? next_below(book, order.price) : next_above(book, order.price);
            }
        }
    }

    static std::int32_t next_below(const Ladder& book, std::int32_t price) {
        std::int32_t word = price >> 6;
        std::uint64_t bits = book.occupied[word] & ((1ull << (price & 63)) - 1);
        while (!bits) {
            if (--word < 0) return kNone;
            bits = book.occupied[word];
        }
        return word * 64 + 63 - std::countl_zero(bits);
    }

    static std::int32_t next_above(const Ladder& book, std::int32_t price) {
        const auto n_words = static_cast<std::int32_t>(book.occupied.size());
        std::int32_t word = price >> 6;
        std::uint64_t bits = book.occupied[word] & ~((2ull << (price & 63)) - 1);
        while (!bits) {
            if (++word >= n_words) return kNone;
            bits = book.occupied[word];
        }
        return word * 64 + std::countr_zero(bits);
    }

    std::int32_t n_ticks_;
    Ladder bids_, asks_;
    std::vector<Order> orders_;
    std::size_t live_ = 0;
};

}  // namespace omm
