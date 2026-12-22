# options-market-maker

Options market-making engine written from scratch in Python/NumPy (C++ later):
pricing, volatility surface, hedging, quoting, and a limit order book.
No pricing, ML, or trading libraries.

Work in progress.

## Roadmap

- [ ] Monte Carlo utilities: discrete games, random walks, standard error, ruin probability *(in progress)*
- [ ] Pricing: Monte Carlo pricer with variance reduction, Black-Scholes, Greeks
- [ ] Hedging: discrete delta hedging with transaction costs
- [ ] Market maker: limit order book, quoting with inventory skew
- [ ] Market data: implied vol solver, vol surface from real option chains, Heston calibration
- [ ] Deep hedging: NumPy neural net, learned hedge vs BS delta, out of sample
- [ ] C++ order book with Python bindings and latency benchmarks
- [ ] Web demo and write-up

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,plots]"
pytest
```

## Layout

```
src/omm/       library
tests/         pytest suite
experiments/   scripts behind the reported results
```

## License

MIT
