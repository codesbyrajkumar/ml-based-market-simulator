
from engine.order import Order, Side, OrderType
from engine.matching_engine import MatchingEngine

from market_maker.inventory import Inventory
from market_maker.avellaneda_stoikov import AvellanedaStoikovQuoter


class AvellanedaStoikovMarketMaker:
    """
    Inventory-aware market maker using the approximate
    Avellaneda-Stoikov reservation-price and spread model.
    """

    def __init__(
        self,
        engine: MatchingEngine,
        max_position: int = 100,
        gamma: float = 0.1,
        k: float = 1.5,
        quote_quantity: int = 10,
    ):
        self.engine = engine

        self.inventory = Inventory(
            max_position=max_position
        )

        self.quoter = AvellanedaStoikovQuoter(
            gamma=gamma,
            k=k,
            max_position=max_position,
            quote_quantity=quote_quantity,
        )

        self.quote_quantity = quote_quantity
        self.quote_order_ids: set[str] = set()
        self.processed_trades = 0
        self.last_quote = None

    def reconcile_trades(self) -> None:
        """Account for executions involving our own quote orders."""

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
        """Reconcile fills, then cancel all remaining resting quotes."""

        self.reconcile_trades()

        for order_id in list(self.quote_order_ids):
            self.engine.order_book.cancel_order(order_id)

        self.quote_order_ids.clear()

    def update_quotes(
        self,
        mid_price: int,
        volatility: float,
        time_remaining: float,
    ) -> list[Order]:
        """
        Recalculate and submit quotes.

        volatility and time_remaining must use consistent
        units with the model's calibration.
        """

        if mid_price <= 0:
            raise ValueError("mid_price must be positive")

        self.reconcile_trades()
        self.cancel_quotes()

        book = self.engine.order_book

        quote = self.quoter.generate_quotes(
            mid_price=mid_price,
            inventory=self.inventory.position,
            volatility=volatility,
            time_remaining=time_remaining,
            best_bid=book.best_bid,
            best_ask=book.best_ask,
        )

        self.last_quote = quote
        submitted = []

        if quote.bid_price is not None:
            bid_order = Order(
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                price=quote.bid_price,
                quantity=self.quote_quantity,
            )

            self.engine.submit_order(bid_order)
            self.quote_order_ids.add(bid_order.order_id)
            submitted.append(bid_order)

        if quote.ask_price is not None:
            ask_order = Order(
                side=Side.SELL,
                order_type=OrderType.LIMIT,
                price=quote.ask_price,
                quantity=self.quote_quantity,
            )

            self.engine.submit_order(ask_order)
            self.quote_order_ids.add(ask_order.order_id)
            submitted.append(ask_order)

        return submitted

    def snapshot(self, mid_price: int) -> dict:
        """Return current inventory, P&L and quoting information."""

        self.reconcile_trades()

        return {
            "position": self.inventory.position,
            "cash": self.inventory.cash,
            "mid_price": mid_price,
            "mark_to_market": self.inventory.mark_to_market(
                mid_price
            ),
            "quote_count": len(self.quote_order_ids),
            "reservation_price": (
                self.last_quote.reservation_price
                if self.last_quote is not None
                else None
            ),
            "total_spread": (
                self.last_quote.total_spread
                if self.last_quote is not None
                else None
            ),
        }
