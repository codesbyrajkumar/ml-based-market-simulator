
from typing import Any


def _calculate_markout(
    side: str,
    mid_price_at_fill: int,
    future_mid_price: int,
) -> int:
    """
    Measure subsequent market movement from the
    market maker's perspective.

    Positive = favorable subsequent movement.
    Negative = adverse subsequent movement.
    """

    if side == "BUY":
        return future_mid_price - mid_price_at_fill

    if side == "SELL":
        return mid_price_at_fill - future_mid_price

    raise ValueError(f"Unsupported fill side: {side}")



def _calculate_spread_capture(
    side: str,
    fill_price: int,
    mid_price: int,
) -> int:
    """Calculate immediate spread capture per unit."""

    if side == "BUY":
        return mid_price - fill_price

    if side == "SELL":
        return fill_price - mid_price

    raise ValueError(f"Unsupported fill side: {side}")



def _aggregate_markouts(
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate markouts without hiding adverse fills."""

    total_quantity = sum(
        item["quantity"] for item in observations
    )

    total_markout_value = sum(
        item["markout_ticks"] * item["quantity"]
        for item in observations
    )

    adverse_loss = sum(
        abs(item["markout_ticks"]) * item["quantity"]
        for item in observations
        if item["markout_ticks"] < 0
    )

    favorable_gain = sum(
        item["markout_ticks"] * item["quantity"]
        for item in observations
        if item["markout_ticks"] > 0
    )

    negative_fills = [
        item for item in observations
        if item["markout_ticks"] < 0
    ]

    def side_summary(items):
        quantity = sum(
            item["quantity"] for item in items
        )

        value = sum(
            item["markout_ticks"] * item["quantity"]
            for item in items
        )

        adverse = sum(
            abs(item["markout_ticks"]) * item["quantity"]
            for item in items
            if item["markout_ticks"] < 0
        )

        negative_count = sum(
            1 for item in items
            if item["markout_ticks"] < 0
        )

        return {
            "fill_count": len(items),
            "quantity": quantity,
            "total_markout_value": value,
            "weighted_average_markout_ticks": (
                value / quantity if quantity else 0.0
            ),
            "adverse_selection_loss": adverse,
            "negative_fill_count": negative_count,
        }

    return {
        "fill_count": len(observations),
        "quantity": total_quantity,
        "total_markout_value": total_markout_value,

        "weighted_average_markout_ticks": (
            total_markout_value / total_quantity
            if total_quantity else 0.0
        ),

        "adverse_selection_loss": adverse_loss,
        "favorable_markout_gain": favorable_gain,

        "negative_fill_count": len(negative_fills),
        "negative_fill_ratio": (
            len(negative_fills) / len(observations)
            if observations else 0.0
        ),

        "buy": side_summary([
            item for item in observations
            if item["side"] == "BUY"
        ]),

        "sell": side_summary([
            item for item in observations
            if item["side"] == "SELL"
        ]),
    }



def analyze_adverse_selection(
    backtest_result: dict[str, Any],
    horizons: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """
    Analyze strategy fills using future mid-price markouts.

    A fill at timestamp t is evaluated against the mid-price
    at timestamp t + horizon.

    Fills without a complete future horizon are excluded from
    that horizon's statistics.
    """

    if not isinstance(backtest_result, dict):
        raise TypeError("backtest_result must be a dictionary")

    if not horizons:
        raise ValueError("At least one horizon is required")

    if any(
        not isinstance(h, int) or isinstance(h, bool) or h <= 0
        for h in horizons
    ):
        raise ValueError("Horizons must be positive integers")

    if len(set(horizons)) != len(horizons):
        raise ValueError("Horizons must be unique")

    records = backtest_result.get("records", [])
    fills = backtest_result.get("strategy_fills", [])

    if not records:
        raise ValueError("Backtest result contains no records")

    # Build timestamp -> mid-price lookup.
    mid_prices = {}

    for record in records:
        timestamp = record["timestamp"]
        mid_price = record["mid_price"]

        if mid_price <= 0:
            raise ValueError("Mid-prices must be positive")

        mid_prices[timestamp] = mid_price

    # ---------------------------------------------------------
    # 1. Calculate immediate spread capture
    # ---------------------------------------------------------

    spread_observations = []

    for fill in fills:
        side = fill["side"]
        price = fill["price"]
        quantity = fill["quantity"]
        mid_at_fill = fill["mid_price_at_fill"]

        if quantity <= 0:
            raise ValueError("Fill quantity must be positive")

        capture_ticks = _calculate_spread_capture(
            side=side,
            fill_price=price,
            mid_price=mid_at_fill,
        )

        spread_observations.append(
            {
                "side": side,
                "quantity": quantity,
                "capture_ticks": capture_ticks,
                "capture_value": capture_ticks * quantity,
            }
        )

    spread_quantity = sum(
        item["quantity"] for item in spread_observations
    )

    spread_capture_value = sum(
        item["capture_value"]
        for item in spread_observations
    )

    spread_capture = {
        "fill_count": len(spread_observations),
        "quantity": spread_quantity,
        "total_capture_value": spread_capture_value,
        "weighted_average_capture_ticks": (
            spread_capture_value / spread_quantity
            if spread_quantity
            else 0.0
        ),
    }

    # ---------------------------------------------------------
    # 2. Calculate future markouts
    # ---------------------------------------------------------

    horizon_results = {}
    fill_markouts = []

    for horizon in horizons:

        observations = []

        for fill in fills:

            timestamp = fill["timestamp"]
            future_timestamp = timestamp + horizon

            # Do not use incomplete future observations.
            if future_timestamp not in mid_prices:
                continue

            future_mid = mid_prices[future_timestamp]

            markout_ticks = _calculate_markout(
                side=fill["side"],
                mid_price_at_fill=fill["mid_price_at_fill"],
                future_mid_price=future_mid,
         )

            observations.append(
                {
                    "timestamp": timestamp,
                    "side": fill["side"],
                    "quantity": fill["quantity"],
                    "markout_ticks": markout_ticks,
                }
            )

        horizon_results[horizon] = _aggregate_markouts(
            observations
        )

    # ---------------------------------------------------------
    # 3. Detailed per-fill markout records
    # ---------------------------------------------------------

    for fill in fills:

        fill_data = {
            "trade_id": fill["trade_id"],
            "timestamp": fill["timestamp"],
            "side": fill["side"],
            "price": fill["price"],
            "quantity": fill["quantity"],
            "mid_price_at_fill": fill["mid_price_at_fill"],
            "markouts": {},
        }

        for horizon in horizons:

            future_timestamp = fill["timestamp"] + horizon

            if future_timestamp not in mid_prices:
                fill_data["markouts"][horizon] = None
                continue

            future_mid = mid_prices[future_timestamp]

            fill_data["markouts"][horizon] = {
                "future_mid_price": future_mid,
                "markout_ticks": _calculate_markout(
            side=fill["side"],
             mid_price_at_fill=fill["mid_price_at_fill"],
            future_mid_price=future_mid,
            ),
            }

        fill_markouts.append(fill_data)

    # ---------------------------------------------------------
    # 4. Return analysis
    # ---------------------------------------------------------

    return {
        "strategy": backtest_result.get("strategy"),
        "scenario": backtest_result.get("scenario"),
        "seed": backtest_result.get("seed"),

        "total_fills": len(fills),

        "spread_capture": spread_capture,

        "markouts": horizon_results,

        "fill_details": fill_markouts,
    }
