# Cross-Sectional Equity Signals Under Realistic Validation

## Abstract

This study evaluates momentum, reversal, and low-volatility signals in sector-neutral long-short portfolios. Signals are formed from lagged information, positions are entered in the following holding period, and turnover costs are deducted. A block bootstrap reports uncertainty around each Sharpe ratio. Numerical results remain generated artifacts rather than hand-written claims.

## Hypotheses

1. Twelve-to-one-month momentum has positive cross-sectional predictive power.
2. Very recent returns partially reverse.
3. Combining economically distinct signals is more stable than relying on one signal.
4. Lagged volatility scaling changes the return distribution but does not necessarily improve performance after costs.

## Protocol

- Six sectors with four liquid companies per sector.
- Signal normalization within sectors.
- One long and one short name per sector.
- Non-overlapping 21-day holding periods.
- Five basis points of one-way cost applied to turnover.
- Fixed signal-combination weights selected before observing results.
- Block-bootstrap confidence intervals for the Sharpe ratio.

## Results

Run the study and inspect:

- `results/metrics.csv`;
- `results/equity_curves.png`;
- `results/rebalance_ledger.csv`.

The confidence interval matters more than the point Sharpe estimate. A positive backtest with an interval spanning zero is weak evidence.

## Interpretation constraints

The default universe uses current companies because a free point-in-time constituent database is unavailable. Survivorship bias prevents claims about the complete historical equity market. Yahoo Finance is also an unofficial source. These constraints are disclosed because a credible research process distinguishes a useful experiment from an investable conclusion.
