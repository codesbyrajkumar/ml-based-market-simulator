
import pandas as pd
import pytest

from backtesting.execution_quality import (
    calculate_execution_quality,
    compare_execution_quality,
)


@pytest.fixture
def sample_trades():
    return pd.DataFrame([
        {
            "strategy": "basic",
            "side": "BUY",
            "price": 99,
            "quantity": 10,
            "mid_price_at_fill": 100,
            "markout_1": 2,
            "markout_5": 3,
            "markout_10": -1,
        },
        {
            "strategy": "basic",
            "side": "SELL",
            "price": 102,
            "quantity": 5,
            "mid_price_at_fill": 100,
            "markout_1": -1,
            "markout_5": 2,
            "markout_10": 1,
        },
    ])


def test_execution_quality_basic_metrics(sample_trades):
    result = calculate_execution_quality(
        sample_trades,
        submitted_quantity=20,
    )

    assert result["trade_count"] == 2
    assert result["executed_quantity"] == 15
    assert result["buy_quantity"] == 10
    assert result["sell_quantity"] == 5
    assert result["average_fill_price"] == pytest.approx(100)
    assert result["fill_rate_pct"] == pytest.approx(75)


def test_spread_capture(sample_trades):
    result = calculate_execution_quality(sample_trades)

    # BUY capture: 1; SELL capture: 2.
    # Quantity-weighted average: (10*1 + 5*2) / 15.
    assert result["average_spread_capture"] == pytest.approx(4 / 3)


def test_markouts(sample_trades):
    result = calculate_execution_quality(sample_trades)

    assert result["markouts"]["markout_1"] == pytest.approx(1)
    assert result["markouts"]["markout_5"] == pytest.approx(8 / 3)


def test_adverse_selection_rate(sample_trades):
    result = calculate_execution_quality(sample_trades)

    # 5 of 15 executed units have negative markout_1.
    assert (
        result["adverse_selection_rate_pct"]["markout_1"]
        == pytest.approx(100 / 3)
    )


def test_strategy_comparison(sample_trades):
    result = compare_execution_quality(sample_trades)

    assert "basic" in result
    assert result["basic"]["trade_count"] == 2


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        calculate_execution_quality(pd.DataFrame({"price": [100]}))
