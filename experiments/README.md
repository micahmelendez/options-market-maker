# experiments

Seeded scripts. Each prints its numbers and writes its figure to `docs/figures/`.

| Script | What it shows |
|---|---|
| `ruin.py` | Risk of ruin for a bettor with an edge |
| `variance_reduction.py` | Standard errors with antithetic and control variates |
| `hedging_costs.py` | Hedging error against rebalancing frequency and costs |
| `market_making.py` | Daily P&L with and without inventory skew |
| `deep_hedging.py` | Trains the hedging networks and scores them out of sample (about 2 minutes) |
| `vol_surface.py` | Downloads a day of SPY option quotes and fits SVI and Heston to them (up to a minute) |
| `orderbook_speed.py` | Python order book against the C++ one through ctypes |
