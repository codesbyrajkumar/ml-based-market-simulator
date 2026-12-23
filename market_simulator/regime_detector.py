
from collections import deque
from statistics import pstdev


class MarketRegimeDetector:
    """
    Lightweight rolling market regime classifier.

    Regimes:
        NORMAL
        TRENDING
        HIGH_VOLATILITY
        ILLIQUID
        WARMUP
    """

    def __init__(
        self,
        window=100,
        min_observations=20,
        volatility_threshold=0.0005,
        trend_return_threshold=0.001,
        trend_efficiency_threshold=0.55,
        relative_spread_threshold=0.001,
        min_depth=10,
    ):
        if window < 2:
            raise ValueError("window must be at least 2")

        if not 2 <= min_observations <= window:
            raise ValueError(
                "min_observations must be between 2 and window"
            )

        self.window = window
        self.min_observations = min_observations

        self.volatility_threshold = volatility_threshold
        self.trend_return_threshold = trend_return_threshold
        self.trend_efficiency_threshold = trend_efficiency_threshold
        self.relative_spread_threshold = relative_spread_threshold
        self.min_depth = min_depth

        self.mid_prices = deque(maxlen=window)
        self.spreads = deque(maxlen=window)
        self.depths = deque(maxlen=window)

    def update(
        self,
        best_bid,
        best_ask,
        bid_depth,
        ask_depth,
    ):
        if best_bid <= 0 or best_ask <= 0:
            raise ValueError("Prices must be positive")

        if best_ask <= best_bid:
            raise ValueError("Order book must have a positive spread")

        if bid_depth < 0 or ask_depth < 0:
            raise ValueError("Depth cannot be negative")

        mid_price = (best_bid + best_ask) / 2
        spread = best_ask - best_bid
        total_depth = bid_depth + ask_depth

        self.mid_prices.append(mid_price)
        self.spreads.append(spread)
        self.depths.append(total_depth)

        return self.snapshot()

    def _calculate_features(self):
        prices = list(self.mid_prices)

        if len(prices) < 2:
            return {
                "realized_volatility": 0.0,
                "trend_return": 0.0,
                "trend_efficiency": 0.0,
                "average_relative_spread": 0.0,
                "average_depth": 0.0,
                "trend_direction": "NEUTRAL",
            }

        returns = [
            (prices[i] - prices[i - 1]) / prices[i - 1]
            for i in range(1, len(prices))
            if prices[i - 1] != 0
        ]

        volatility = (
            pstdev(returns) if len(returns) > 1 else 0.0
        )

        trend_return = (
            (prices[-1] - prices[0]) / prices[0]
        )

        total_movement = sum(
            abs(prices[i] - prices[i - 1])
            for i in range(1, len(prices))
        )

        net_movement = abs(prices[-1] - prices[0])

        trend_efficiency = (
            net_movement / total_movement
            if total_movement > 0
            else 0.0
        )

        relative_spreads = [
            spread / price
            for spread, price in zip(self.spreads, prices)
            if price > 0
        ]

        average_relative_spread = (
            sum(relative_spreads) / len(relative_spreads)
            if relative_spreads
            else 0.0
        )

        average_depth = (
            sum(self.depths) / len(self.depths)
            if self.depths
            else 0.0
        )

        if trend_return > 0:
            direction = "UP"
        elif trend_return < 0:
            direction = "DOWN"
        else:
            direction = "NEUTRAL"

        return {
            "realized_volatility": volatility,
            "trend_return": trend_return,
            "trend_efficiency": trend_efficiency,
            "average_relative_spread": average_relative_spread,
            "average_depth": average_depth,
            "trend_direction": direction,
        }

    def snapshot(self):
        features = self._calculate_features()

        if len(self.mid_prices) < self.min_observations:
            regime = "WARMUP"

        elif (
            features["realized_volatility"]
            >= self.volatility_threshold
        ):
            regime = "HIGH_VOLATILITY"

        elif (
            features["average_relative_spread"]
            >= self.relative_spread_threshold
            or features["average_depth"] < self.min_depth
        ):
            regime = "ILLIQUID"

        elif (
            abs(features["trend_return"])
            >= self.trend_return_threshold
            and features["trend_efficiency"]
            >= self.trend_efficiency_threshold
        ):
            regime = "TRENDING"

        else:
            regime = "NORMAL"

        return {
            "regime": regime,
            "observations": len(self.mid_prices),
            **features,
        }

    def reset(self):
        self.mid_prices.clear()
        self.spreads.clear()
        self.depths.clear()
