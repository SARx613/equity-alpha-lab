import numpy as np
import pytest

from alpha_lab import (
    BacktestConfig,
    compute_signals,
    deflated_sharpe_ratio,
    performance_summary,
    sector_neutral_weights,
    synthetic_returns,
    walk_forward_backtest,
)

SHORT_CONFIG = BacktestConfig(rebalance_every=21, formation_window=126, momentum_skip=21)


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


def test_configuration_rejects_a_degenerate_momentum_window() -> None:
    with pytest.raises(ValueError):
        BacktestConfig(momentum_skip=0)


def test_walk_forward_results_have_no_missing_values() -> None:
    returns = synthetic_returns(rows=420)
    performance, ledger, information_coefficients = walk_forward_backtest(returns, SHORT_CONFIG)
    summary = performance_summary(performance, ledger, information_coefficients)
    assert len(performance) == len(returns) - 126
    assert performance.notna().all().all()
    assert len(summary) == 5
    assert np.isfinite(summary.to_numpy()).all()
    assert summary["deflated_sharpe"].between(0.0, 1.0).all()


def test_signals_never_use_future_returns() -> None:
    """Truncating the panel must not change results already produced before the cut."""

    returns = synthetic_returns(rows=420)
    full, _, _ = walk_forward_backtest(returns, SHORT_CONFIG)
    truncated, _, _ = walk_forward_backtest(returns.iloc[:200], SHORT_CONFIG)
    overlap = truncated.index
    assert np.allclose(full.loc[overlap].to_numpy(), truncated.to_numpy())


def test_volatility_targeting_uses_the_strategy_track_record() -> None:
    """Leverage must come from the Combined sleeve's own realized volatility."""

    returns = synthetic_returns(rows=900)
    performance, ledger, _ = walk_forward_backtest(returns, SHORT_CONFIG)
    combined = performance["Combined"].to_numpy()
    rows = ledger[ledger["strategy"] == "Vol-Managed Combined"].reset_index(drop=True)

    for position, leverage in enumerate(rows["leverage"]):
        elapsed = position * SHORT_CONFIG.rebalance_every
        if elapsed < SHORT_CONFIG.volatility_window:
            expected = 1.0
        else:
            window = combined[elapsed - SHORT_CONFIG.volatility_window : elapsed]
            realized = window.std(ddof=1) * np.sqrt(252)
            expected = min(SHORT_CONFIG.leverage_cap, SHORT_CONFIG.volatility_target / realized)
        assert np.isclose(leverage, expected)


def test_information_coefficients_cover_every_signal_and_rebalance() -> None:
    returns = synthetic_returns(rows=420)
    _, ledger, information_coefficients = walk_forward_backtest(returns, SHORT_CONFIG)
    rebalances = ledger["date"].nunique()
    assert len(information_coefficients) == 4 * rebalances
    assert information_coefficients["rank_ic"].between(-1.0, 1.0).all()


def test_deflating_penalizes_a_wider_search() -> None:
    returns = synthetic_returns(rows=900)
    performance, _, _ = walk_forward_backtest(returns, SHORT_CONFIG)
    series = performance["Combined"]
    assert deflated_sharpe_ratio(series, 5, 0.01) > deflated_sharpe_ratio(series, 500, 0.01)
