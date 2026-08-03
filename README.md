# Equity Alpha Lab

A compact research pipeline for cross-sectional momentum, short-term reversal, low volatility, and volatility-managed portfolios.

## Research question

Do simple equity signals retain predictive value after sector neutralization, delayed execution, turnover, and transaction costs?

The implementation avoids forecasting a raw stock price. At each rebalance it ranks stocks relative to peers in the same sector, takes one long and one short position per sector, and holds the portfolio for the next non-overlapping period.

## Reproduce

```bash
uv sync
uv run pytest
uv run python alpha_lab.py --source market
```

Use `--source synthetic` for a deterministic offline run. Research artifacts are written to `results/`; the committed summary is [RESULTS.md](RESULTS.md).

The download window ends on a pinned date so that the numbers quoted in [report.md](report.md) and on the website stay reproducible. Pass `--end` to extend the sample.

## Headline result

Momentum earns the highest Sharpe ratio at 0.48, but its deflated Sharpe ratio is 0.38 and four of the five bootstrap intervals contain zero. The honest conclusion is that this sample cannot separate these signals from luck. See [report.md](report.md).

## Signal definitions

- **Momentum:** cumulative return from month 12 to month 1 before formation.
- **Reversal:** negative five-day return.
- **Low volatility:** negative trailing 63-day volatility.
- **Combined:** fixed 50/25/25 combination of the normalized signals.
- **Vol-managed combined:** combined portfolio scaled by its own trailing realized volatility toward a 10% annual target.

The fixed combination is deliberate: selecting weights on the full sample would introduce data snooping.

## Validation

Three diagnostics are reported next to every Sharpe ratio, because a Sharpe ratio alone cannot distinguish a real edge from a lucky search.

- **Rank information coefficient:** the Spearman correlation between the signal and the subsequent holding-period return, averaged over rebalances. It measures ranking ability directly rather than through the profit and loss of a handful of positions.
- **Block-bootstrap interval:** a 95% Sharpe interval from 20-day blocks, preserving short-run dependence.
- **Deflated Sharpe ratio:** the Bailey and López de Prado correction for having tested five specifications on one sample.

A look-ahead regression test asserts that truncating the return panel leaves every result produced before the cut unchanged.

## Data warning

The free default universe consists of current, liquid U.S. companies grouped into six sectors. It is not a point-in-time constituent database and therefore contains survivorship and selection bias. The project is suitable for studying research mechanics, not for making an unbiased claim about the historical U.S. equity market.

## References

1. Jegadeesh, N. and Titman, S. (1993). *Returns to buying winners and selling losers*. Journal of Finance.
2. Lehmann, B. N. (1990). *Fads, martingales, and market efficiency*. Quarterly Journal of Economics.
3. Moreira, A. and Muir, T. (2017). *Volatility-managed portfolios*. Journal of Finance.
4. Bailey, D. H. and López de Prado, M. (2014). *The Deflated Sharpe Ratio*. Journal of Portfolio Management.

## What would be required for institutional use

- Point-in-time constituents, delisted securities, and corporate-action verification.
- Borrow availability and stock-specific borrow fees.
- Bid/ask or intraday execution data.
- Multiple-testing correction across every attempted specification.
