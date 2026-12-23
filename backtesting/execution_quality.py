
from __future__ import annotations

from typing import Any

import pandas as pd


REQUIRED_COLUMNS = {
    "side",
    "price",
    "quantity",
    "mid_price_at_fill",
}

MARKOUT_COLUMNS = ("markout_1", "markout_5", "markout_10")


def _weighted_average(
    values: pd.Series,
    weights: pd.Series,
) -> float | None:
    valid = values.notna() & weights.notna() & (weights > 0)

    if not valid.any():
        return None

    return float(
        (values[valid] * weights[valid]).sum()
        / weights[valid].sum()
    )


def calculate_execution_quality(
    trades: pd.DataFrame,
    submitted_quantity: int | None = None,
) -> dict[str, Any]:
    """
    Calculate execution-quality metrics from maker trade records.

    Markouts are assumed to already be side-adjusted:
    positive = favorable, negative = adverse.
    """

    missing = REQUIRED_COLUMNS - set(trades.columns)
    if missing:
        raise ValueError(
            f"Missing required trade columns: {sorted(missing)}"
        )

    if submitted_quantity is not None and submitted_quantity < 0:
        raise ValueError("submitted_quantity cannot be negative.")

    if trades.empty:
        return {
            "trade_count": 0,
            "executed_quantity": 0,
            "average_fill_price": None,
            "average_trade_size": None,
            "buy_quantity": 0,
            "sell_quantity": 0,
            "average_spread_capture": None,
            "spread_capture_bps": None,
            "fill_rate_pct": None,
            "markouts": {
                "markout_1": None,
                "markout_5": None,
                "markout_10": None,
            },
            "adverse_selection_rate_pct": {
                "markout_1": None,
                "markout_5": None,
                "markout_10": None,
            },
        }

    df = trades.copy()

    df["side"] = df["side"].astype(str).str.upper()
    if not df["side"].isin(["BUY", "SELL"]).all():
        raise ValueError("Trade side must be BUY or SELL.")

    for column in ("price", "quantity", "mid_price_at_fill"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[["price", "quantity", "mid_price_at_fill"]].isna().any().any():
        raise ValueError("Trade prices and quantities must be numeric.")

    if (df["price"] <= 0).any() or (df["mid_price_at_fill"] <= 0).any():
        raise ValueError("Trade prices and mid-prices must be positive.")

    if (df["quantity"] <= 0).any():
        raise ValueError("Trade quantities must be positive.")

    executed_quantity = int(df["quantity"].sum())
    total_notional = float((df["price"] * df["quantity"]).sum())
    average_fill_price = total_notional / executed_quantity

    # Positive capture means the market maker received a favorable price.
    df["spread_capture"] = 0.0
    buy_mask = df["side"] == "BUY"
    sell_mask = df["side"] == "SELL"

    df.loc[buy_mask, "spread_capture"] = (
        df.loc[buy_mask, "mid_price_at_fill"]
        - df.loc[buy_mask, "price"]
    )

    df.loc[sell_mask, "spread_capture"] = (
        df.loc[sell_mask, "price"]
        - df.loc[sell_mask, "mid_price_at_fill"]
    )

    average_spread_capture = _weighted_average(
        df["spread_capture"], df["quantity"]
    )

    average_mid_price = _weighted_average(
        df["mid_price_at_fill"], df["quantity"]
    )

    spread_capture_bps = None
    if average_spread_capture is not None and average_mid_price:
        spread_capture_bps = (
            average_spread_capture / average_mid_price
        ) * 10_000

    markouts = {}
    adverse_rates = {}

    for column in MARKOUT_COLUMNS:
        if column not in df.columns:
            markouts[column] = None
            adverse_rates[column] = None
            continue

        df[column] = pd.to_numeric(df[column], errors="coerce")

        markouts[column] = _weighted_average(
            df[column], df["quantity"]
        )

        valid = df[column].notna()
        valid_quantity = float(df.loc[valid, "quantity"].sum())

        if valid_quantity == 0:
            adverse_rates[column] = None
        else:
            adverse_quantity = float(
                df.loc[valid & (df[column] < 0), "quantity"].sum()
            )
            adverse_rates[column] = (
                adverse_quantity / valid_quantity
            ) * 100

    fill_rate_pct = None
    if submitted_quantity is not None:
        if submitted_quantity == 0:
            fill_rate_pct = 0.0
        else:
            fill_rate_pct = (
                executed_quantity / submitted_quantity
            ) * 100

    return {
        "trade_count": int(len(df)),
        "executed_quantity": executed_quantity,
        "average_fill_price": average_fill_price,
        "average_trade_size": executed_quantity / len(df),
        "buy_quantity": int(df.loc[buy_mask, "quantity"].sum()),
        "sell_quantity": int(df.loc[sell_mask, "quantity"].sum()),
        "average_spread_capture": average_spread_capture,
        "spread_capture_bps": spread_capture_bps,
        "fill_rate_pct": fill_rate_pct,
        "markouts": markouts,
        "adverse_selection_rate_pct": adverse_rates,
    }


def compare_execution_quality(
    trades: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Return execution-quality metrics separately for each strategy."""

    if "strategy" not in trades.columns:
        raise ValueError("Trade data must contain a 'strategy' column.")

    reports = {}

    for strategy, group in trades.groupby("strategy"):
        reports[str(strategy)] = calculate_execution_quality(group)

    return reports
