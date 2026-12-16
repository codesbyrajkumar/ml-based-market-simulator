
from datetime import datetime, timezone
from uuid import uuid4

from engine.order import Order, Side, OrderType, OrderStatus
from engine.order_book import OrderBook
from engine.trade import Trade


class MatchingEngine:
    """Matches incoming orders using price-time priority."""

    def __init__(self, order_book: OrderBook | None = None):
        self.order_book = order_book or OrderBook()
        self.trades: list[Trade] = []

    def _crosses_book(self, order: Order) -> bool:
        if order.side == Side.BUY:
            best_ask = self.order_book.best_ask
            if best_ask is None:
                return False
            return (
                order.order_type == OrderType.MARKET
                or order.price >= best_ask
            )

        best_bid = self.order_book.best_bid
        if best_bid is None:
            return False

        return (
            order.order_type == OrderType.MARKET
            or order.price <= best_bid
        )

    def _execute_trade(
        self,
        incoming: Order,
        resting: Order,
        quantity: int,
    ) -> Trade:
        incoming.fill(quantity)
        resting.fill(quantity)

        buyer_id = (
            incoming.order_id
            if incoming.side == Side.BUY
            else resting.order_id
        )

        seller_id = (
            incoming.order_id
            if incoming.side == Side.SELL
            else resting.order_id
        )

        trade = Trade(
            trade_id=str(uuid4()),
            buyer_order_id=buyer_id,
            seller_order_id=seller_id,
            price=resting.price,
            quantity=quantity,
            timestamp=datetime.now(timezone.utc),
        )

        self.trades.append(trade)

        if resting.status == OrderStatus.FILLED:
            self.order_book.remove_filled_order(resting)

        return trade

    def submit_order(self, order: Order) -> list[Trade]:
        if order.status != OrderStatus.PENDING:
            raise ValueError("Only pending orders can be submitted.")

        if order.order_type == OrderType.LIMIT:
            if order.price is None or order.price <= 0:
                raise ValueError("Invalid limit price.")

        executed_trades = []

        while (
            order.remaining_quantity > 0
            and self._crosses_book(order)
        ):
            if order.side == Side.BUY:
                best_price = self.order_book.best_ask
                resting = self.order_book.asks[best_price].orders[0]
            else:
                best_price = self.order_book.best_bid
                resting = self.order_book.bids[best_price].orders[0]

            quantity = min(
                order.remaining_quantity,
                resting.remaining_quantity,
            )

            trade = self._execute_trade(
                incoming=order,
                resting=resting,
                quantity=quantity,
            )

            executed_trades.append(trade)

        if order.order_type == OrderType.LIMIT:
            if order.remaining_quantity > 0:
                self.order_book.add_order(order)
        elif order.remaining_quantity > 0:
            # Market orders use immediate-or-cancel behavior:
            # any unfilled remainder is cancelled.
            order.cancel()

        return executed_trades
