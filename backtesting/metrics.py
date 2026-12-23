
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


@dataclass
class PerformanceMetrics:
    total_pnl: float
    total_return: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: Optional[float]
    total_submitted_quantity: int
    total_executed_quantity: int
    fill_rate: float
    equity_peak: float
    equity_final: float

    def to_dict(self) -> dict:
        return asdict(self)


def calculate_metrics(
    equity_curve: list[float],
    initial_capital: float,
    submitted_quantity: int = 0,
    executed_quantity: int = 0,
    periods_per_year: int = 252,
) -> PerformanceMetrics:
    """
    Calculate backtesting performance metrics.

    equity_curve:
        Account equity at each simulation step.
        Include initial capital as the first value.

    Quantities:
        Total submitted and executed order quantities.
    """

    if not equity_curve:
        raise ValueError("Equity curve cannot be empty.")

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if any(value <= 0 for value in equity_curve):
        raise ValueError("Equity values must remain positive.")

    if submitted_quantity < 0 or executed_quantity < 0:
        raise ValueError("Order quantities cannot be negative.")

    if executed_quantity > submitted_quantity:
        raise ValueError(
            "Executed quantity cannot exceed submitted quantity."
        )

    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")

    if not np.isclose(equity_curve[0], initial_capital):
        raise ValueError(
            "The first equity value must equal initial capital."
        )

    equity = np.asarray(equity_curve, dtype=float)

    # Overall performance
    final_equity = float(equity[-1])

    total_pnl = final_equity - initial_capital

    total_return = (
        total_pnl / initial_capital
    ) * 100

    # Drawdown
    running_peak = np.maximum.accumulate(equity)

    drawdowns = running_peak - equity

    max_drawdown = float(np.max(drawdowns))

    drawdown_percentages = (
        drawdowns / running_peak
    ) * 100

    max_drawdown_pct = float(
        np.max(drawdown_percentages)
    )

    # Period returns
    returns = np.diff(equity) / equity[:-1]

    # Annualized Sharpe ratio
    if len(returns) < 2:
        sharpe_ratio = None
    else:
        volatility = np.std(returns, ddof=1)

        if volatility == 0:
            sharpe_ratio = None
        else:
            sharpe_ratio = float(
                np.mean(returns)
                / volatility
                * np.sqrt(periods_per_year)
            )

    # Fill rate
    fill_rate = (
        executed_quantity / submitted_quantity
        if submitted_quantity > 0
        else 0.0
    )

    return PerformanceMetrics(
        total_pnl=total_pnl,
        total_return=total_return,
        max_drawdown=max_drawdown,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe_ratio,
        total_submitted_quantity=submitted_quantity,
        total_executed_quantity=executed_quantity,
        fill_rate=fill_rate,
        equity_peak=float(np.max(equity)),
        equity_final=final_equity,
    )
