
import pytest

from engine.order import Order, Side, OrderType, OrderStatus
from engine.order_book import OrderBook


def make_order(side, price, quantity=10):
    return Order(
        side=side,
        order_type=OrderType.LIMIT,
        price=price,
        quantity=quantity,
    )


def test_add_bid():
    book = OrderBook()
    order = make_order(Side.BUY, 10000)

    book.add_order(order)

    assert book.best_bid == 10000
    assert order.status == OrderStatus.OPEN


def test_best_bid_and_ask():
    book = OrderBook()

    book.add_order(make_order(Side.BUY, 10000))
    book.add_order(make_order(Side.BUY, 10050))
    book.add_order(make_order(Side.SELL, 10100))
    book.add_order(make_order(Side.SELL, 10080))

    assert book.best_bid == 10050
    assert book.best_ask == 10080


def test_spread():
    book = OrderBook()

    book.add_order(make_order(Side.BUY, 10000))
    book.add_order(make_order(Side.SELL, 10100))

    assert book.spread == 100
    assert book.mid_price == 10050


def test_cancel_order():
    book = OrderBook()
    order = make_order(Side.BUY, 10000)

    book.add_order(order)

    assert book.cancel_order(order.order_id)
    assert book.best_bid is None
    assert order.status == OrderStatus.CANCELLED


def test_market_depth():
    book = OrderBook()

    book.add_order(make_order(Side.BUY, 10000, 20))
    book.add_order(make_order(Side.BUY, 9990, 30))
    book.add_order(make_order(Side.SELL, 10100, 15))

    depth = book.market_depth()

    assert len(depth["bids"]) == 2
    assert depth["bids"][0]["quantity"] == 20
    assert depth["asks"][0]["quantity"] == 15


def test_market_order_rejected_from_book():
    book = OrderBook()

    order = Order(
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=10,
    )

    with pytest.raises(ValueError):
        book.add_order(order)
