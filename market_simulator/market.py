
from engine.matching_engine import MatchingEngine
from engine.order import Side, OrderType, Order

from market_simulator.price_process import PriceProcess
from market_simulator.order_flow import OrderFlowGenerator
from market_simulator.scenarios import SCENARIOS
from market_simulator.event import MarketEvent, MarketEventType
from market_simulator.regime_detector import MarketRegimeDetector

import numpy as np


class MarketSimulator:
    """
    Simulated market with:
    - External order flow
    - Price process
    - Order cancellation
    - Chronological event recording
    - Market regime detection

    Only external orders are eligible for random cancellation.
    """

    def __init__(
        self,
        initial_price: int = 10000,
        scenario: str = "normal",
        seed: int = 42,
    ):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")

        if initial_price <= 0:
            raise ValueError("Initial price must be positive.")

        settings = SCENARIOS[scenario]

        self.engine = MatchingEngine()

        self.price_process = PriceProcess(
            initial_price=initial_price / 100,
            drift=settings["drift"],
            volatility=settings["volatility"],
            seed=seed,
        )

        self.order_flow = OrderFlowGenerator(
            market_order_probability=settings[
                "market_order_probability"
            ],
            seed=seed,
        )

        self.cancellation_rng = np.random.default_rng(seed + 1)

        self.cancellation_probability = settings[
            "cancellation_probability"
        ]

        self.tick = 0
        self.mid_price = initial_price

        self.price_history = [initial_price]
        self.trade_history = []

        self.external_order_ids: dict[str, None] = {}

        # Chronological external-event log.
        self.events: list[MarketEvent] = []
        self.event_counter = 0

        # --------------------------------------------------
        # MARKET REGIME DETECTOR
        # --------------------------------------------------

        self.regime_detector = MarketRegimeDetector(
            window=100,
            min_observations=20,
        )

        self.regime_snapshot = (
            self.regime_detector.snapshot()
        )

    # ------------------------------------------------------
    # EVENT RECORDING
    # ------------------------------------------------------

    def _record_event(
        self,
        event_type: MarketEventType,
        **kwargs,
    ) -> MarketEvent:

        event = MarketEvent(
            event_id=self.event_counter,
            event_type=event_type,
            timestamp=self.tick,
            **kwargs,
        )

        self.event_counter += 1
        self.events.append(event)

        return event

    # ------------------------------------------------------
    # EXTERNAL ORDER MANAGEMENT
    # ------------------------------------------------------

    def _track_external_order(self, order: Order) -> None:

        active_order = self.engine.order_book.get_order(
            order.order_id
        )

        if active_order is not None:
            self.external_order_ids[order.order_id] = None

    def _remove_inactive_external_orders(self) -> None:

        inactive_ids = [
            order_id
            for order_id in self.external_order_ids
            if self.engine.order_book.get_order(order_id) is None
        ]

        for order_id in inactive_ids:
            self.external_order_ids.pop(order_id, None)

    def _submit_external_order(self, order: Order) -> list:
        """Record and submit one external order."""

        self._record_event(
            MarketEventType.NEW_ORDER,
            order_id=order.order_id,
            side=order.side,
            price=(
                order.price
                if order.order_type == OrderType.LIMIT
                else None
            ),
            quantity=order.quantity,
        )

        trades = self.engine.submit_order(order)

        self._track_external_order(order)
        self._remove_inactive_external_orders()

        return trades

    # ------------------------------------------------------
    # INITIAL LIQUIDITY
    # ------------------------------------------------------

    def _seed_liquidity(self) -> None:
        """Record and submit initial external liquidity."""

        for offset in range(1, 6):

            bid_order = Order(
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                price=self.mid_price - offset,
                quantity=100,
            )

            ask_order = Order(
                side=Side.SELL,
                order_type=OrderType.LIMIT,
                price=self.mid_price + offset,
                quantity=100,
            )

            self._submit_external_order(bid_order)
            self._submit_external_order(ask_order)

    # ------------------------------------------------------
    # RANDOM EXTERNAL CANCELLATION
    # ------------------------------------------------------

    def _cancel_random_order(self) -> None:
        """Record and cancel one active external order."""

        self._remove_inactive_external_orders()

        candidates = list(self.external_order_ids)

        if not candidates:
            return

        index = int(
            self.cancellation_rng.integers(
                0,
                len(candidates),
            )
        )

        order_id = candidates[index]

        self._record_event(
            MarketEventType.CANCEL_ORDER,
            order_id=order_id,
        )

        self.engine.order_book.cancel_order(order_id)

        self.external_order_ids.pop(order_id, None)

    # ------------------------------------------------------
    # MARKET REGIME DETECTION
    # ------------------------------------------------------

    def update_regime(self) -> dict:
        """
        Calculate the current market regime using
        best prices and aggregated top-five depth.
        """

        book = self.engine.order_book

        if book.best_bid is None or book.best_ask is None:
            self.regime_snapshot = (
                self.regime_detector.snapshot()
            )

            return self.regime_snapshot

        if book.best_ask <= book.best_bid:
            self.regime_snapshot = (
                self.regime_detector.snapshot()
            )

            return self.regime_snapshot

        depth = book.market_depth(levels=5)

        bid_depth = sum(
            level["quantity"]
            for level in depth["bids"]
        )

        ask_depth = sum(
            level["quantity"]
            for level in depth["asks"]
        )

        self.regime_snapshot = self.regime_detector.update(
            best_bid=book.best_bid,
            best_ask=book.best_ask,
            bid_depth=bid_depth,
            ask_depth=ask_depth,
        )

        return self.regime_snapshot

    # ------------------------------------------------------
    # SIMULATION STEP
    # ------------------------------------------------------

    def step(self) -> dict:
        """Advance the simulation by one market tick."""

        self.tick += 1

        simulated_price = self.price_process.step()

        self.mid_price = max(
            2,
            int(round(simulated_price * 100)),
        )

        self.price_history.append(self.mid_price)

        # Record price update first.
        self._record_event(
            MarketEventType.PRICE_UPDATE,
            price=self.mid_price,
        )

        # External cancellation.
        if (
            self.cancellation_rng.random()
            < self.cancellation_probability
        ):
            self._cancel_random_order()

        # Generate and submit external order.
        order = self.order_flow.generate_order(
            self.mid_price
        )

        trades = self._submit_external_order(order)

        self.trade_history.extend(trades)

        # Update market regime after market activity.
        regime = self.update_regime()

        book = self.engine.order_book

        return {
            "tick": self.tick,
            "mid_price": self.mid_price,
            "order": order,
            "trades": trades,
            "best_bid": book.best_bid,
            "best_ask": book.best_ask,
            "regime": regime,
        }

    # ------------------------------------------------------
    # RUN SIMULATION
    # ------------------------------------------------------

    def run(self, steps: int = 1000) -> list[dict]:
        """Run a specified number of simulation steps."""

        if steps <= 0:
            raise ValueError("Steps must be positive.")

        if self.tick == 0:
            self._seed_liquidity()

        results = []

        for _ in range(steps):
            results.append(self.step())

        return results

    # ------------------------------------------------------
    # SNAPSHOT
    # ------------------------------------------------------

    def snapshot(self) -> dict:
        """Return current market and regime information."""

        book = self.engine.order_book

        return {
            "tick": self.tick,
            "mid_price": self.mid_price,
            "best_bid": book.best_bid,
            "best_ask": book.best_ask,
            "regime": self.regime_snapshot,
        }
