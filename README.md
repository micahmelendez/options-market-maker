# options-market-maker

[![tests](https://github.com/micahmelendez/options-market-maker/actions/workflows/tests.yml/badge.svg)](https://github.com/micahmelendez/options-market-maker/actions/workflows/tests.yml)

An options trading engine written from scratch in NumPy and C++: pricing, hedging,
quoting, volatility and a limit order book. No pricing, ML or trading libraries; SciPy is
used only for the normal CDF and least squares.

**[Live demo](https://micahmelendez.github.io/options-market-maker/)**: the hedging
network running in 3D in the browser.

[![The hedging network in 3D](docs/figures/network.png)](https://micahmelendez.github.io/options-market-maker/)

## Results

### Deep hedging

A small neural network, trained in plain NumPy without an autograd library, learns to
hedge a short one-month call when every trade costs 20bp. It minimises entropic risk
through the whole path (Buehler et al., 2019). Risk per share on 200,000 unseen paths,
lower is better:

| | Constant vol | Heston | Vol 25%, hedged at 20% |
|---|---:|---:|---:|
| **Network** (mean of 3 training runs) | 0.524 | **0.616** | **1.209** |
| No-trade band, tuned | **0.519** | 0.643 | 1.269 |
| No-trade band (Whalley-Wilmott) | 0.565 | 0.670 | 1.310 |
| Black-Scholes delta, daily | 0.614 | 0.739 | 1.396 |

It takes 13-17% less risk than daily delta hedging. Against a no-trade band tuned to the
same problem it is level when volatility is constant, and 4-5% better when volatility is
stochastic or higher than expected.

![Hedged P&L distributions and the learned hedge](docs/figures/deep_hedging.png)

### Market making

The agent quotes one option through the order book around its fair value, delta hedges
the stock, and is left with vega risk. Skewing quotes against inventory (Avellaneda and
Stoikov, 2008) cuts the standard deviation of daily P&L by 58% and gives up 5% of the
mean, over 2,000 simulated days with the same customers.

![Daily P&L and inventory with and without skew](docs/figures/market_making.png)

### Order book

Price-time priority in C++20: a flat array of price levels, a linked list of orders at
each level, and cancels that go straight to the order by id. The test suite runs random
order flow through it and a separate Python implementation and compares every trade.

| 5M operations, about 100,000 resting orders | |
|---|---|
| Throughput, one thread | 78M operations/s |
| Latency, median / 99th / 99.9th percentile | 20 / 110 / 275 ns, including 8 ns of timer |
| Python book, same flow | 1.3M operations/s |
| C++ from Python, batched with NumPy | 40M operations/s |

Measured on a Core i9-14900K. Calling the C++ book from Python one order at a time is
slower than the Python book, because the call costs more than the matching.

### Pricing and hedging

- Monte Carlo pricers with antithetic and control variates. The geometric control cuts
  the variance of an arithmetic Asian call by a factor of about 1,300.
- Discrete delta hedging reproduces the Derman-Kamal hedging error, and shows how
  trading costs overtake it as rebalancing gets more frequent.
- Heston prices match the reference values of Fang and Oosterlee (2008) to 1e-6.

![Hedging error against rebalancing frequency](docs/figures/hedging_costs.png)

### Volatility surface

`experiments/vol_surface.py` downloads the latest SPY option quotes from a public
database, backs out forwards from put-call parity, fits an SVI curve to each expiry,
checks for butterfly and calendar arbitrage, and calibrates Heston to all expiries at
once.

On 64 out-of-the-money options from December 21, 2026, the SVI curves match the market to
about 0.15 vol points (RMS) or better at every expiry, and show no arbitrage across the
quoted strikes. Heston has five parameters for the whole surface instead of five per
expiry. It misses by 0.45 vol points overall, and by most at the shortest expiry.

![SVI and Heston fits to SPY implied vols](docs/figures/vol_surface.png)

## Limitations

- Hedging and market-making results come from simulated markets, not live or historical
  trading.
- In the Heston test every strategy, the network included, sees the true current
  volatility. In practice it would have to be estimated.
- The surface is one day of quotes on four expiries, the longest 60 days out. That says
  little about Heston's mean reversion: fixing it anywhere from 5 to 20 changes the fit
  by less than 0.1 vol points.
- Listed SPY options are American. The surface treats out-of-the-money options as
  European, which ignores a small early-exercise premium.
- The market maker faces one customer flow and no competing quotes.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,plots]"
python engine/build.py        # needs g++ or clang++, or `pip install ziglang`
pytest
```

## Layout

```
src/omm/       montecarlo, black_scholes, mc_pricing    simulation and pricing
               hedging, nn, deep_hedging                hedging and the neural network
               implied_vol, svi, heston, chain          volatility and market data
               orderbook, market_maker, engine          order book, quoting, C++ bindings
engine/        C++ order book, C interface and benchmark
experiments/   seeded scripts behind every number and figure above
tests/         pytest suite
docs/          the demo site
```

## References

- M. Avellaneda, S. Stoikov (2008). High-frequency trading in a limit order book.
- H. Buehler, L. Gonon, J. Teichmann, B. Wood (2019). Deep hedging.
- E. Derman, M. Kamal (1999). When you cannot hedge continuously.
- F. Fang, C. Oosterlee (2008). A novel pricing method for European options based on
  Fourier-cosine series expansions.
- J. Gatheral, A. Jacquier (2014). Arbitrage-free SVI volatility surfaces.
- S. Heston (1993). A closed-form solution for options with stochastic volatility.
- E. Whalley, P. Wilmott (1997). An asymptotic analysis of an optimal hedging model for
  option pricing with transaction costs.

## License

MIT for the code. The SPY quotes come from
[post-no-preference/options](https://www.dolthub.com/repositories/post-no-preference/options)
on DoltHub, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
surface fitted to them (`docs/data/surface.json`, `docs/figures/vol_surface.png`) is
shared under the same license.
