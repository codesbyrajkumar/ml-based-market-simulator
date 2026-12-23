
from collections import deque
from statistics import mean, pstdev
from typing import Optional


class MicrostructureAnalytics:
    """
    Rolling market microstructure metrics.

    All prices are expected in the same units (e.g. integer ticks).
    """

    def __init__(self, window: int = 100):
        if window < 2:
            raise ValueError("window must be at least 2")

        self.window = window
        self.spreads = deque(maxlen=window)
        self.mid_prices = deque(maxlen=window)
        self.imbalances = deque(maxlen=window)
        self.microprice_deviations = deque(maxlen=window)
        self.signed_trade_volumes = deque(maxlen=window)
        self.trade_volumes = deque(maxlen=window)

    def update_order_book(
        self,
        best_bid: Optional[float],
        best_ask: Optional[float],
        bid_depth: float,
        ask_depth: float,
    ):
        if best_bid is None or best_ask is None:
            return None

        if best_bid > best_ask:
            raise ValueError("Crossed order book")

        mid = (best_bid + best_ask) / 2
        spread = best_ask - best_bid
        total_depth = bid_depth + ask_depth

        imbalance = (
            (bid_depth - ask_depth) / total_depth
            if total_depth > 0 else 0.0
        )

        microprice = (
            best_ask * bid_depth + best_bid * ask_depth
        ) / total_depth if total_depth > 0 else mid

        deviation = microprice - mid

        self.spreads.append(spread)
        self.mid_prices.append(mid)
        self.imbalances.append(imbalance)
        self.microprice_deviations.append(deviation)

        return {
            "mid_price": mid,
            "spread": spread,
            "bid_depth": bid_depth,
            "ask_depth": ask_depth,
            "depth_imbalance": imbalance,
            "microprice": microprice,
            "microprice_deviation": deviation,
        }

    def update_trade(self, side: str, quantity: float):
        side = side.upper()

        if side not in ("BUY", "SELL"):
            raise ValueError("side must be BUY or SELL")

        if quantity <= 0:
            raise ValueError("quantity must be positive")

        signed_volume = quantity if side == "BUY" else -quantity

        self.signed_trade_volumes.append(signed_volume)
        self.trade_volumes.append(quantity)

    def trade_flow_imbalance(self):
        total = sum(self.trade_volumes)

        if total == 0:
            return 0.0

        return sum(self.signed_trade_volumes) / total

    def realized_volatility(self):
        prices = list(self.mid_prices)

        if len(prices) < 3:
            return 0.0

        returns = [
            (prices[i] / prices[i - 1]) - 1
            for i in range(1, len(prices))
            if prices[i - 1] != 0
        ]

        return pstdev(returns) if len(returns) >= 2 else 0.0

    def snapshot(self):
        return {
            "observations": len(self.spreads),
            "average_spread": (
                mean(self.spreads) if self.spreads else 0.0
            ),
            "latest_spread": (
                self.spreads[-1] if self.spreads else 0.0
            ),
            "average_depth_imbalance": (
                mean(self.imbalances) if self.imbalances else 0.0
            ),
            "latest_depth_imbalance": (
                self.imbalances[-1] if self.imbalances else 0.0
            ),
            "average_microprice_deviation": (
                mean(self.microprice_deviations)
                if self.microprice_deviations else 0.0
            ),
            "trade_flow_imbalance": self.trade_flow_imbalance(),
            "realized_volatility": self.realized_volatility(),
        }
