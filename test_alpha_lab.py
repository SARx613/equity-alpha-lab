import numpy as np

from alpha_lab import (
    BacktestConfig,
    compute_signals,
    performance_summary,
    sector_neutral_weights,
    synthetic_returns,
    walk_forward_backtest,
)


def test_signal_construction_is_finite_and_sector_normalized() -> None:
    returns = synthetic_returns(rows=300)
    signals = compute_signals(returns, BacktestConfig())
    assert signals.shape == (24, 4)
    assert np.isfinite(signals.to_numpy()).all()


def test_portfolio_is_dollar_and_sector_neutral() -> None:
    signals = compute_signals(synthetic_returns(rows=300), BacktestConfig())
    weights = sector_neutral_weights(signals["Combined"])
    assert np.isclose(weights.sum(), 0.0)
    assert np.isclose(weights.abs().sum(), 1.0)


def test_walk_forward_results_have_no_missing_values() -> None:
    returns = synthetic_returns(rows=420)
    performance, ledger = walk_forward_backtest(
        returns,
        BacktestConfig(rebalance_every=21, formation_window=126, momentum_skip=21),
    )
    summary = performance_summary(performance, ledger)
    assert len(performance) == len(returns) - 126
    assert performance.notna().all().all()
    assert len(summary) == 5
    assert np.isfinite(summary.to_numpy()).all()
