
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.matching_engine import MatchingEngine
from market_simulator.event_replay import (
    MarketEventGenerator,
    MarketEventReplay,
)
from market_simulator.market import MarketSimulator


HORIZONS = (1, 5, 10)


def calculate_book_features(
    engine: MatchingEngine,
    reference_price: int,
    price_history: deque,
    levels: int = 5,
) -> dict[str, float]:
    """Extract features using only currently available market state."""

    book = engine.order_book

    depth = book.market_depth(levels=levels)

    bid_levels = depth["bids"]
    ask_levels = depth["asks"]

    if book.best_bid is None or book.best_ask is None:
        return {}

    best_bid = book.best_bid
    best_ask = book.best_ask
    mid_price = book.mid_price
    spread = book.spread

    bid_depth = sum(
        item["quantity"] for item in bid_levels
    )

    ask_depth = sum(
        item["quantity"] for item in ask_levels
    )

    total_depth = bid_depth + ask_depth

    imbalance = (
        (bid_depth - ask_depth) / total_depth
        if total_depth
        else 0.0
    )

    best_bid_quantity = (
        bid_levels[0]["quantity"] if bid_levels else 0
    )

    best_ask_quantity = (
        ask_levels[0]["quantity"] if ask_levels else 0
    )

    top_depth = (
        best_bid_quantity + best_ask_quantity
    )

    microprice = (
        (
            best_ask * best_bid_quantity
            + best_bid * best_ask_quantity
        ) / top_depth
        if top_depth
        else mid_price
    )

    history = list(price_history)

    returns = []

    for i in range(1, len(history)):
        previous = history[i - 1]
        current = history[i]

        if previous > 0:
            returns.append(
                (current - previous) / previous
            )

    momentum_1 = (
        (history[-1] - history[-2]) / history[-2]
        if len(history) >= 2
        else 0.0
    )

    momentum_5 = (
        (history[-1] - history[-6]) / history[-6]
        if len(history) >= 6
        else 0.0
    )

    volatility_5 = (
        float(np.std(returns[-5:]))
        if len(returns) >= 5
        else 0.0
    )

    volatility_10 = (
        float(np.std(returns[-10:]))
        if len(returns) >= 10
        else 0.0
    )

    return {
        "reference_price": float(reference_price),
        "best_bid": float(best_bid),
        "best_ask": float(best_ask),
        "mid_price": float(mid_price),
        "spread": float(spread),
        "relative_spread": float(spread / mid_price),
        "bid_depth_1": float(best_bid_quantity),
        "ask_depth_1": float(best_ask_quantity),
        "bid_depth_5": float(bid_depth),
        "ask_depth_5": float(ask_depth),
        "depth_imbalance": float(imbalance),
        "microprice": float(microprice),
        "microprice_deviation": float(
            (microprice - mid_price) / mid_price
        ),
        "momentum_1": float(momentum_1),
        "momentum_5": float(momentum_5),
        "volatility_5": volatility_5,
        "volatility_10": volatility_10,
    }


def build_ml_dataset(
    scenario: str = "normal",
    seed: int = 42,
    steps: int = 5000,
    initial_price: int = 10000,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """
    Generate market features and future price-direction labels.

    Direction:
        1  = price rises
        0  = price unchanged
       -1  = price falls
    """

    if steps <= max(horizons):
        raise ValueError(
            "steps must exceed the largest horizon"
        )

    if not horizons or any(
        h <= 0 for h in horizons
    ):
        raise ValueError(
            "Horizons must be positive integers"
        )

    if len(set(horizons)) != len(horizons):
        raise ValueError(
            "Horizons must be unique"
        )

    market = MarketSimulator(
        initial_price=initial_price,
        scenario=scenario,
        seed=seed,
    )

    generator = MarketEventGenerator(market)

    events = generator.generate(
        steps=steps
    )

    replay_engine = MatchingEngine()

    replay = MarketEventReplay(
        replay_engine
    )

    price_history = deque(maxlen=11)

    observations: list[dict[str, Any]] = []

    reference_prices: dict[int, int] = {}

    # --------------------------------------------------
    # 1. REPLAY EVENTS AND CAPTURE MARKET FEATURES
    # --------------------------------------------------

    for event in events:

        replay.replay_event(event)

        if event.event_type.value == "PRICE_UPDATE":

            reference_prices[event.timestamp] = (
                event.price
            )

            price_history.append(
                event.price
            )

        if replay.mid_price is None:
            continue

        features = calculate_book_features(
            engine=replay_engine,
            reference_price=replay.mid_price,
            price_history=price_history,
        )

        if not features:
            continue

        observations.append({
            "event_id": event.event_id,
            "timestamp": event.timestamp,
            **features,
        })

    if replay.processed_events != len(events):
        raise RuntimeError(
            "Not all market events were replayed"
        )

    # --------------------------------------------------
    # 2. GENERATE FUTURE PRICE-DIRECTION LABELS
    # --------------------------------------------------

    rows = []

    for observation in observations:

        timestamp = observation["timestamp"]

        current_price = observation["reference_price"]

        for horizon in horizons:

            future_timestamp = (
                timestamp + horizon
            )

            future_price = reference_prices.get(
                future_timestamp
            )

            if future_price is None:
                continue

            price_change = (
                future_price - current_price
            )

            if price_change > 0:
                direction = 1
            elif price_change < 0:
                direction = -1
            else:
                direction = 0

            row = {
                **observation,
                "horizon": horizon,
                "future_mid_price": future_price,
                "price_change_ticks": price_change,
                "future_price_direction": direction,
            }

            rows.append(row)

    dataset = pd.DataFrame(rows)

    if dataset.empty:
        raise RuntimeError(
            "ML dataset is empty"
        )

    dataset = dataset.sort_values(
        ["timestamp", "event_id", "horizon"]
    ).reset_index(drop=True)

    return dataset


def main():

    output_dir = Path("reports")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = build_ml_dataset(
        scenario="normal",
        seed=42,
        steps=5000,
    )

    output_path = (
        output_dir / "ml_direction_dataset.csv"
    )

    dataset.to_csv(
        output_path,
        index=False,
    )

    print("\nDIRECTIONAL ML DATASET GENERATED")
    print("=" * 65)

    print(f"Rows: {len(dataset)}")
    print(f"Columns: {len(dataset.columns)}")
    print(f"Unique timestamps: {dataset['timestamp'].nunique()}")
    print(f"Unique events: {dataset['event_id'].nunique()}")
    print(f"Output: {output_path}")

    print("\nDIRECTION DISTRIBUTION")
    print("=" * 65)

    print(
        dataset.groupby(
            ["horizon", "future_price_direction"]
        ).size().unstack(fill_value=0)
    )

    print("\nDIRECTION PROPORTIONS")
    print("=" * 65)

    print(
        dataset.groupby(
            "horizon"
        )["future_price_direction"].value_counts(
            normalize=True
        ).unstack(fill_value=0)
    )

    print("\nMISSING VALUES")
    print("=" * 65)

    print(
        dataset.isna().sum()
    )

    print("\nDATASET PREVIEW")
    print("=" * 65)

    print(
        dataset.head().to_string(index=False)
    )


if __name__ == "__main__":
    main()
