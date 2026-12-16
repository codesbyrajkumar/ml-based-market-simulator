
from engine.order import Order, Side, OrderType
from engine.matching_engine import MatchingEngine

from market_maker.inventory import Inventory
from market_maker.quoting import InventoryAwareQuoter


class BasicMarketMaker:
    def __init__(
        self,
        engine: MatchingEngine,
        max_position: int = 100,
        half_spread: int = 5,
        inventory_skew: float = 0.5,
        quote_quantity: int = 10,
    ):
        self.engine = engine

        self.inventory = Inventory(
            max_position=max_position
        )

        self.quoter = InventoryAwareQuoter(
            half_spread=half_spread,
            inventory_skew=inventory_skew,
            quote_quantity=quote_quantity,
        )

        self.quote_order_ids: set[str] = set()
        self.processed_trades = 0

    def reconcile_trades(self) -> None:
        """Account for executions involving our own quotes."""

        new_trades = self.engine.trades[self.processed_trades:]

        for trade in new_trades:
            if trade.buyer_order_id in self.quote_order_ids:
                self.inventory.execute_buy(
                    trade.price,
                    trade.quantity,
                )

            elif trade.seller_order_id in self.quote_order_ids:
                self.inventory.execute_sell(
                    trade.price,
                    trade.quantity,
                )

        self.processed_trades = len(self.engine.trades)

    def cancel_quotes(self) -> None:
        self.reconcile_trades()

        for order_id in list(self.quote_order_ids):
            self.engine.order_book.cancel_order(order_id)

        self.quote_order_ids.clear()

    def update_quotes(self, mid_price: int):
        self.reconcile_trades()
        self.cancel_quotes()

        book = self.engine.order_book

        quote = self.quoter.calculate_quote(
            mid_price=mid_price,
            inventory=self.inventory.position,
            max_position=self.inventory.max_position,
            best_bid=book.best_bid,
            best_ask=book.best_ask,
        )

        submitted = []

        if quote.bid_price is not None:
            bid_order = Order(
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                price=quote.bid_price,
                quantity=quote.quantity,
            )

            self.engine.submit_order(bid_order)
            self.quote_order_ids.add(bid_order.order_id)
            submitted.append(bid_order)

        if quote.ask_price is not None:
            ask_order = Order(
                side=Side.SELL,
                order_type=OrderType.LIMIT,
                price=quote.ask_price,
                quantity=quote.quantity,
            )

            self.engine.submit_order(ask_order)
            self.quote_order_ids.add(ask_order.order_id)
            submitted.append(ask_order)

        return submitted

    def snapshot(self, mid_price: int) -> dict:
        self.reconcile_trades()

        return {
            "position": self.inventory.position,
            "cash": self.inventory.cash,
            "mid_price": mid_price,
            "mark_to_market": self.inventory.mark_to_market(
                mid_price
            ),
            "quote_count": len(self.quote_order_ids),
        }
