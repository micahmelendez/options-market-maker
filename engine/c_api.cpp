// C interface to the order book, loaded from Python with ctypes.
#include "order_book.hpp"

#if defined(_WIN32)
#define OMM_API extern "C" __declspec(dllexport)
#else
#define OMM_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Handle {
    omm::OrderBook book;
    std::vector<omm::Trade> trades;  // from the last order
};
}  // namespace

OMM_API Handle* omm_book_new(std::int32_t n_ticks) { return new Handle{omm::OrderBook(n_ticks), {}}; }
OMM_API void omm_book_free(Handle* h) { delete h; }

OMM_API std::uint32_t omm_book_limit(Handle* h, std::int32_t side, std::int32_t price, std::int32_t qty) {
    h->trades.clear();
    return h->book.limit(side > 0 ? omm::Buy : omm::Sell, price, qty, [h](const omm::Trade& t) { h->trades.push_back(t); });
}
OMM_API std::uint32_t omm_book_market(Handle* h, std::int32_t side, std::int32_t qty) {
    h->trades.clear();
    return h->book.market(side > 0 ? omm::Buy : omm::Sell, qty, [h](const omm::Trade& t) { h->trades.push_back(t); });
}
OMM_API void omm_book_process(Handle* h, const omm::Op* ops, std::size_t n) {
    h->trades.clear();
    for (std::size_t i = 0; i < n; ++i) h->book.apply(ops[i], [h](const omm::Trade& t) { h->trades.push_back(t); });
}
OMM_API std::int32_t omm_book_cancel(Handle* h, std::uint32_t id) { return h->book.cancel(id); }

OMM_API std::size_t omm_book_trade_count(const Handle* h) { return h->trades.size(); }
OMM_API const omm::Trade* omm_book_trades(const Handle* h) { return h->trades.data(); }
OMM_API std::int32_t omm_book_best_bid(const Handle* h) { return h->book.best_bid(); }
OMM_API std::int32_t omm_book_best_ask(const Handle* h) { return h->book.best_ask(); }
OMM_API std::size_t omm_book_size(const Handle* h) { return h->book.size(); }
OMM_API std::int64_t omm_book_quantity_at(const Handle* h, std::int32_t side, std::int32_t price) {
    return h->book.quantity_at(side > 0 ? omm::Buy : omm::Sell, price);
}
