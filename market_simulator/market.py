
from engine.matching_engine import MatchingEngine
from engine.order import Side, OrderType, Order
from market_simulator.price_process import PriceProcess
from market_simulator.order_flow import OrderFlowGenerator
from market_simulator.scenarios import SCENARIOS


class MarketSimulator:
    def __init__(
        self,
        initial_price: int = 10000,
        scenario: str = "normal",
        seed: int = 42,
    ):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")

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

        self.cancellation_probability = settings[
            "cancellation_probability"
        ]

        self.tick = 0
        self.mid_price = initial_price

        self.price_history = [initial_price]
        self.trade_history = []

    def _seed_liquidity(self):
        for offset in range(1, 6):
            self.engine.submit_order(
                Order(
                    side=Side.BUY,
                    order_type=OrderType.LIMIT,
                    price=self.mid_price - offset,
                    quantity=100,
                )
            )

            self.engine.submit_order(
                Order(
                    side=Side.SELL,
                    order_type=OrderType.LIMIT,
                    price=self.mid_price + offset,
                    quantity=100,
                )
            )

    def _cancel_random_order(self):
        orders = list(self.engine.order_book.orders.values())

        if not orders:
            return

        index = int(
            self.order_flow.rng.integers(0, len(orders))
        )

        self.engine.order_book.cancel_order(
            orders[index].order_id
        )

    def step(self):
        self.tick += 1

        simulated_price = self.price_process.step()

        self.mid_price = max(
            2,
            int(round(simulated_price * 100))
        )

        self.price_history.append(self.mid_price)

        if (
            self.order_flow.rng.random()
            < self.cancellation_probability
        ):
            self._cancel_random_order()

        order = self.order_flow.generate_order(
            self.mid_price
        )

        trades = self.engine.submit_order(order)

        self.trade_history.extend(trades)

        return {
            "tick": self.tick,
            "mid_price": self.mid_price,
            "order": order,
            "trades": trades,
            "best_bid": self.engine.order_book.best_bid,
            "best_ask": self.engine.order_book.best_ask,
        }

    def run(self, steps: int = 1000):
        if steps <= 0:
            raise ValueError("Steps must be positive.")

        if self.tick == 0:
            self._seed_liquidity()

        results = []

        for _ in range(steps):
            results.append(self.step())

        return results
