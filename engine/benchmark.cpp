// Throughput and per-operation latency on random order flow.
//
// The book is held at about 100,000 resting orders. Flow: roughly half new limit
// orders near the mid, 45% cancels of a random resting order and 5% marketable
// orders. All operations are generated before timing, and every cancel hits a live
// order.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#define OMM_HAS_TSC 1
#endif

#include "order_book.hpp"

using Clock = std::chrono::steady_clock;
using omm::Op;

constexpr std::size_t kPreload = 100'000;
constexpr std::size_t kOps = 5'000'000;
constexpr std::int32_t kTicks = 10'000;

static std::int64_t apply(omm::OrderBook& book, const Op& op) {
    std::int64_t traded = 0;
    book.apply(op, [&](const omm::Trade& t) { traded += t.qty; });
    return traded;
}

// The first kPreload operations build the book; the rest are timed.
static std::vector<Op> make_flow(unsigned seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> drift(0.0, 0.05);
    std::geometric_distribution<int> distance(0.15);
    omm::OrderBook book(kTicks, kPreload + kOps);
    std::vector<std::uint32_t> live;
    std::vector<Op> ops;
    ops.reserve(kPreload + kOps);
    std::uint32_t issued = 0;
    double mid = 5'000;
    while (ops.size() < kPreload + kOps) {
        const bool preload = ops.size() < kPreload;
        if (!preload) mid = std::clamp(mid + drift(gen), 1'000.0, 9'000.0);
        auto u = preload ? 45 : gen() % 100;
        if (u < 45 && book.size() < kPreload) u = 45;  // add instead, to hold the depth
        Op op{};
        if (u < 45) {
            while (!live.empty() && !op.id) {  // drop filled orders until a resting one comes up
                std::swap(live[gen() % live.size()], live.back());
                if (book.resting(live.back())) op = {Op::Cancel, omm::Buy, 0, 0, live.back()};
                live.pop_back();
            }
            if (!op.id) continue;
        } else {
            const bool take = u >= 95;
            const int offset = take ? -5 : 1 + std::min(distance(gen), 500);
            op.kind = Op::Limit;
            op.side = gen() % 2 ? omm::Buy : omm::Sell;
            op.price = static_cast<std::int32_t>(mid) - op.side * offset;
            op.qty = static_cast<std::int32_t>(1 + gen() % 10);
            live.push_back(++issued);
        }
        apply(book, op);
        ops.push_back(op);
    }
    const auto count = [&](std::int32_t kind) {
        return 100.0 * static_cast<double>(std::count_if(ops.begin() + kPreload, ops.end(), [&](const Op& op) { return op.kind == kind; })) / kOps;
    };
    std::printf("operations      %zu (%.0f%% cancels), %zu resting orders at the end\n", kOps, count(Op::Cancel), book.size());
    return ops;
}

#ifdef OMM_HAS_TSC
static std::uint64_t ticks() {
    unsigned aux;
    return __rdtscp(&aux);
}
static double ns_per_tick() {
    const auto t0 = Clock::now();
    const auto c0 = ticks();
    while (Clock::now() - t0 < std::chrono::milliseconds(200)) {}
    const auto c1 = ticks();
    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / static_cast<double>(c1 - c0);
}
#else
static std::uint64_t ticks() { return static_cast<std::uint64_t>(Clock::now().time_since_epoch().count()); }
static double ns_per_tick() { return 1e9 * Clock::period::num / Clock::period::den; }
#endif

static void print_quantiles(const char* label, std::vector<std::uint32_t>& x, double scale) {
    std::sort(x.begin(), x.end());
    const auto q = [&](double p) { return scale * x[static_cast<std::size_t>(p * static_cast<double>(x.size() - 1))]; };
    std::printf("%-15s p50 %.0f  p99 %.0f  p99.9 %.0f ns\n", label, q(0.5), q(0.99), q(0.999));
}

static omm::OrderBook preloaded(const std::vector<Op>& ops) {
    omm::OrderBook book(kTicks, ops.size());
    for (std::size_t i = 0; i < kPreload; ++i) apply(book, ops[i]);
    return book;
}

int main() {
    const auto ops = make_flow(42);

    std::vector<double> seconds;
    std::int64_t traded = 0;
    for (int run = 0; run < 7; ++run) {
        auto book = preloaded(ops);
        const auto start = Clock::now();
        for (std::size_t i = kPreload; i < ops.size(); ++i) traded += apply(book, ops[i]);
        seconds.push_back(std::chrono::duration<double>(Clock::now() - start).count());
    }
    std::sort(seconds.begin(), seconds.end());
    const double median = seconds[seconds.size() / 2];
    std::printf("throughput      %.1f million ops/s, %.1f ns/op (median of 7 runs)\n", kOps / median / 1e6, median / kOps * 1e9);

    const double scale = ns_per_tick();
    std::vector<std::uint32_t> latency(kOps), timer(kOps);
    auto book = preloaded(ops);
    for (std::size_t i = 0; i < kOps; ++i) {
        const auto start = ticks();
        traded += apply(book, ops[kPreload + i]);
        latency[i] = static_cast<std::uint32_t>(std::min<std::uint64_t>(ticks() - start, UINT32_MAX));
    }
    for (auto& t : timer) {
        const auto start = ticks();
        t = static_cast<std::uint32_t>(std::min<std::uint64_t>(ticks() - start, UINT32_MAX));
    }
    print_quantiles("latency", latency, scale);
    print_quantiles("timer alone", timer, scale);
    return traded > 0 ? 0 : 1;
}
