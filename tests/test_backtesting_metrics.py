
import pytest

from backtesting.metrics import calculate_metrics


def test_calculates_total_pnl():
    metrics = calculate_metrics(
        equity_curve=[100000, 101000, 102000],
        initial_capital=100000,
    )

    assert metrics.total_pnl == 2000


def test_calculates_total_return():
    metrics = calculate_metrics(
        equity_curve=[100000, 105000],
        initial_capital=100000,
    )

    assert metrics.total_return == 5.0


def test_calculates_max_drawdown():
    metrics = calculate_metrics(
        equity_curve=[100000, 110000, 105000, 108000],
        initial_capital=100000,
    )

    assert metrics.max_drawdown == 5000


def test_calculates_max_drawdown_percentage():
    metrics = calculate_metrics(
        equity_curve=[100000, 110000, 105000],
        initial_capital=100000,
    )

    assert metrics.max_drawdown_pct == pytest.approx(
        5000 / 110000 * 100
    )


def test_calculates_fill_rate():
    metrics = calculate_metrics(
        equity_curve=[100000, 101000],
        initial_capital=100000,
        submitted_quantity=100,
        executed_quantity=75,
    )

    assert metrics.fill_rate == 0.75


def test_zero_submitted_quantity():
    metrics = calculate_metrics(
        equity_curve=[100000, 101000],
        initial_capital=100000,
    )

    assert metrics.fill_rate == 0


def test_sharpe_is_none_for_constant_equity():
    metrics = calculate_metrics(
        equity_curve=[100000, 100000, 100000],
        initial_capital=100000,
    )

    assert metrics.sharpe_ratio is None


def test_invalid_initial_capital():
    with pytest.raises(ValueError):
        calculate_metrics(
            equity_curve=[0, 100],
            initial_capital=0,
        )


def test_empty_equity_curve():
    with pytest.raises(ValueError):
        calculate_metrics(
            equity_curve=[],
            initial_capital=100000,
        )


def test_executed_quantity_cannot_exceed_submitted():
    with pytest.raises(ValueError):
        calculate_metrics(
            equity_curve=[100000, 101000],
            initial_capital=100000,
            submitted_quantity=10,
            executed_quantity=20,
        )


def test_equity_must_start_at_initial_capital():
    with pytest.raises(ValueError):
        calculate_metrics(
            equity_curve=[90000, 100000],
            initial_capital=100000,
        )
