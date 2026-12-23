
from market_maker.basic_market_maker import BasicMarketMaker


class AdaptiveMarketMaker(BasicMarketMaker):
    """
    Regime-aware market maker.

    Uses the existing BasicMarketMaker execution,
    inventory accounting and trade reconciliation.
    """

    REGIME_PARAMETERS = {
        "WARMUP": {
            "half_spread": 7,
            "inventory_skew": 0.7,
            "quote_quantity": 5,
            "max_position": 60,
        },
        "NORMAL": {
            "half_spread": 5,
            "inventory_skew": 0.5,
            "quote_quantity": 10,
            "max_position": 100,
        },
        "TRENDING": {
            "half_spread": 7,
            "inventory_skew": 0.8,
            "quote_quantity": 5,
            "max_position": 60,
        },
        "HIGH_VOLATILITY": {
            "half_spread": 12,
            "inventory_skew": 1.0,
            "quote_quantity": 3,
            "max_position": 40,
        },
        "ILLIQUID": {
            "half_spread": 15,
            "inventory_skew": 1.2,
            "quote_quantity": 2,
            "max_position": 30,
        },
    }

    def __init__(
        self,
        engine,
        max_position=100,
        half_spread=5,
        inventory_skew=0.5,
        quote_quantity=10,
    ):
        super().__init__(
            engine=engine,
            max_position=max_position,
            half_spread=half_spread,
            inventory_skew=inventory_skew,
            quote_quantity=quote_quantity,
        )

        self.base_max_position = max_position
        self.current_regime = "WARMUP"

        self.all_quote_order_ids = set()
        self.submitted_quantity = 0

    def update_quotes(self, mid_price, regime_snapshot=None):
        if regime_snapshot is None:
            regime = "WARMUP"
        else:
            regime = regime_snapshot.get(
                "regime", "WARMUP"
            )

        if regime not in self.REGIME_PARAMETERS:
            regime = "WARMUP"

        parameters = self.REGIME_PARAMETERS[regime]

        self.current_regime = regime

        # Adapt quoting parameters.
        self.quoter.half_spread = parameters["half_spread"]
        self.quoter.inventory_skew = parameters["inventory_skew"]

        self.quoter.quote_quantity = parameters["quote_quantity"]

        # Never allow the strategy to quote beyond its
        # current inventory limit.
        target_limit = min(
            self.base_max_position,
            parameters["max_position"],
        )

        effective_limit = max(
            target_limit,
            abs(self.inventory.position),
        )

        self.inventory.max_position = effective_limit

        submitted = super().update_quotes(mid_price)

        for order in submitted:
            self.all_quote_order_ids.add(order.order_id)

            self.submitted_quantity += order.quantity

        return submitted

    def snapshot(self, mid_price):
        result = super().snapshot(mid_price)

        result.update({
            "strategy": "ADAPTIVE",
            "regime": self.current_regime,
            "submitted_quantity": self.submitted_quantity,
            "historical_quote_orders": len(
                self.all_quote_order_ids
            ),
            "current_half_spread": self.quoter.half_spread,
            "current_inventory_skew": self.quoter.inventory_skew,
            "current_quote_quantity": self.quoter.quote_quantity,
            "effective_max_position": self.inventory.max_position,
        })

        return result
