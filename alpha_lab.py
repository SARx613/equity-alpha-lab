"""Cross-sectional alpha research with explicit timing and trading costs.

Signals are computed using information available before the rebalance date.
Positions are then held for a non-overlapping period. The default free-data
universe is intentionally small enough to inspect and reproduce.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRADING_DAYS = 252

# A balanced, liquid universe makes sector-neutral portfolios possible.
# This is not a point-in-time constituent database; see README.md.
SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "ORCL": "Technology",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials", "MS": "Financials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy",
    "JNJ": "Health Care", "PFE": "Health Care", "MRK": "Health Care", "ABBV": "Health Care",
    "WMT": "Consumer", "COST": "Consumer", "HD": "Consumer", "MCD": "Consumer",
    "CAT": "Industrials", "GE": "Industrials", "HON": "Industrials", "UPS": "Industrials",
}


@dataclass(frozen=True)
class BacktestConfig:
    rebalance_every: int = 21
    formation_window: int = 252
    momentum_skip: int = 21
    volatility_window: int = 63
    transaction_cost_bps: float = 5.0
    volatility_target: float = 0.10
    leverage_cap: float = 1.5


def synthetic_returns(rows: int = 900, seed: int = 11) -> pd.DataFrame:
    """Create deterministic sector and asset returns for tests."""

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=rows)
    market = rng.normal(0.0002, 0.009, rows)
    sector_names = sorted(set(SECTORS.values()))
    sector_shocks = {sector: rng.normal(0.0, 0.005, rows) for sector in sector_names}
    data = {}
    for index, (ticker, sector) in enumerate(SECTORS.items()):
        drift = (index % 4 - 1.5) * 0.00003
        data[ticker] = market + sector_shocks[sector] + rng.normal(drift, 0.008, rows)
    return pd.DataFrame(data, index=dates)


def download_returns(start: str = "2012-01-01", end: str | None = None) -> pd.DataFrame:
    """Download split- and dividend-adjusted close-to-close returns."""

    import yfinance as yf

    prices = yf.download(
        list(SECTORS),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )["Close"]
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if returns.empty:
        raise RuntimeError("No usable market data were downloaded.")
    return returns[list(SECTORS)]


def _sector_zscore(values: pd.Series) -> pd.Series:
    """Normalize each signal within its sector to remove sector direction."""

    sectors = pd.Series({ticker: SECTORS[ticker] for ticker in values.index})

    def normalize(group: pd.Series) -> pd.Series:
        standard_deviation = group.std(ddof=0)
        if standard_deviation < 1e-12:
            return pd.Series(0.0, index=group.index)
        return (group - group.mean()) / standard_deviation

    return values.groupby(sectors).transform(normalize)


def compute_signals(history: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    """Compute lagged momentum, reversal, and low-volatility scores."""

    required = max(config.formation_window, config.volatility_window)
    if len(history) < required:
        raise ValueError(f"At least {required} observations are required.")

    momentum_slice = history.iloc[-config.formation_window : -config.momentum_skip]
    momentum = (1.0 + momentum_slice).prod() - 1.0
    reversal = -((1.0 + history.iloc[-5:]).prod() - 1.0)
    low_volatility = -history.iloc[-config.volatility_window :].std(ddof=1)

    signals = pd.DataFrame({
        "Momentum": _sector_zscore(momentum),
        "Reversal": _sector_zscore(reversal),
        "Low Volatility": _sector_zscore(low_volatility),
    })
    signals["Combined"] = (
        0.50 * signals["Momentum"]
        + 0.25 * signals["Reversal"]
        + 0.25 * signals["Low Volatility"]
    )
    return signals


def sector_neutral_weights(score: pd.Series, gross_exposure: float = 1.0) -> pd.Series:
    """Long the best and short the worst name in every sector."""

    weights = pd.Series(0.0, index=score.index)
    sectors = sorted(set(SECTORS.values()))
    leg_weight = gross_exposure / (2.0 * len(sectors))
    for sector in sectors:
        members = [ticker for ticker in score.index if SECTORS[ticker] == sector]
        ranked = score[members].sort_values()
        weights[ranked.index[0]] = -leg_weight
        weights[ranked.index[-1]] = leg_weight
    return weights


def walk_forward_backtest(
    returns: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run non-overlapping, next-period portfolio tests for every signal."""

    strategies = ["Momentum", "Reversal", "Low Volatility", "Combined", "Vol-Managed Combined"]
    daily_results: dict[str, list[pd.Series]] = {name: [] for name in strategies}
    previous = {name: pd.Series(0.0, index=returns.columns) for name in strategies}
    ledger: list[dict[str, float | str | pd.Timestamp]] = []

    first_rebalance = max(config.formation_window, config.volatility_window)
    for start in range(first_rebalance, len(returns), config.rebalance_every):
        stop = min(start + config.rebalance_every, len(returns))
        history = returns.iloc[:start]
        holding = returns.iloc[start:stop]
        signals = compute_signals(history, config)

        weights = {
            name: sector_neutral_weights(signals[name])
            for name in ("Momentum", "Reversal", "Low Volatility", "Combined")
        }
        market_volatility = history.iloc[-config.volatility_window :].mean(axis=1).std(ddof=1)
        annualized_market_volatility = market_volatility * np.sqrt(TRADING_DAYS)
        leverage = min(
            config.leverage_cap,
            config.volatility_target / max(annualized_market_volatility, 1e-6),
        )
        weights["Vol-Managed Combined"] = weights["Combined"] * leverage

        for name, strategy_weights in weights.items():
            turnover = float((strategy_weights - previous[name]).abs().sum())
            cost = turnover * config.transaction_cost_bps / 10_000.0
            strategy_returns = holding @ strategy_weights
            strategy_returns.iloc[0] -= cost
            daily_results[name].append(strategy_returns.rename(name))
            previous[name] = strategy_weights
            ledger.append({
                "date": holding.index[0],
                "strategy": name,
                "turnover": turnover,
                "cost": cost,
                "gross_exposure": float(strategy_weights.abs().sum()),
            })

    performance = pd.concat(
        [pd.concat(daily_results[name]) for name in strategies],
        axis=1,
    )
    return performance, pd.DataFrame(ledger)


def block_bootstrap_sharpe(
    returns: pd.Series,
    samples: int = 500,
    block_length: int = 20,
    seed: int = 17,
) -> tuple[float, float]:
    """Estimate a 95% Sharpe interval while preserving short-run dependence."""

    clean = returns.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    estimates = []
    blocks_needed = int(np.ceil(len(clean) / block_length))
    for _ in range(samples):
        starts = rng.integers(0, len(clean) - block_length + 1, blocks_needed)
        sample = np.concatenate([clean[start : start + block_length] for start in starts])[: len(clean)]
        standard_deviation = sample.std(ddof=1)
        estimates.append(sample.mean() / standard_deviation * np.sqrt(TRADING_DAYS))
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def performance_summary(performance: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in performance:
        series = performance[name].dropna()
        equity = (1.0 + series).cumprod()
        drawdown = equity / equity.cummax() - 1.0
        lower, upper = block_bootstrap_sharpe(series)
        strategy_ledger = ledger[ledger["strategy"] == name]
        rows.append({
            "strategy": name,
            "annual_return": float(series.mean() * TRADING_DAYS),
            "annual_volatility": float(series.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            "sharpe": float(series.mean() / series.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            "sharpe_ci_lower": lower,
            "sharpe_ci_upper": upper,
            "max_drawdown": float(drawdown.min()),
            "average_turnover": float(strategy_ledger["turnover"].mean()),
            "total_cost": float(strategy_ledger["cost"].sum()),
        })
    return pd.DataFrame(rows).set_index("strategy")


def save_outputs(performance: pd.DataFrame, ledger: pd.DataFrame, output: Path) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    summary = performance_summary(performance, ledger)
    summary.to_csv(output / "metrics.csv")
    performance.to_csv(output / "daily_returns.csv")
    ledger.to_csv(output / "rebalance_ledger.csv", index=False)

    ax = (1.0 + performance).cumprod().plot(figsize=(10, 5), linewidth=1.3)
    ax.set(title="Cross-sectional strategies after transaction costs", xlabel="Date", ylabel="Growth of $1")
    ax.grid(alpha=0.25)
    ax.figure.tight_layout()
    ax.figure.savefig(output / "equity_curves.png", dpi=180)
    plt.close(ax.figure)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("market", "synthetic"), default="market")
    parser.add_argument("--start", default="2012-01-01")
    parser.add_argument("--output", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    returns = download_returns(args.start) if args.source == "market" else synthetic_returns()
    performance, ledger = walk_forward_backtest(returns)
    summary = save_outputs(performance, ledger, args.output)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
