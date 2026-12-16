
import pytest

from engine.order import (
    Order,
    Side,
    OrderType,
    OrderStatus,
)


def test_create_buy_limit_order():
    order = Order(
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        price=10000,
        quantity=10,
    )

    assert order.side == Side.BUY
    assert order.price == 10000
    assert order.quantity == 10
    assert order.remaining_quantity == 10


def test_partial_fill():
    order = Order(
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        price=10000,
        quantity=10,
    )

    order.fill(4)

    assert order.filled_quantity == 4
    assert order.remaining_quantity == 6
    assert order.status == OrderStatus.PARTIALLY_FILLED


def test_complete_fill():
    order = Order(
        side=Side.SELL,
        order_type=OrderType.LIMIT,
        price=10100,
        quantity=10,
    )

    order.fill(10)

    assert order.remaining_quantity == 0
    assert order.status == OrderStatus.FILLED


def test_invalid_quantity():
    with pytest.raises(ValueError):
        Order(
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            price=10000,
            quantity=0,
        )


def test_market_order():
    order = Order(
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=5,
    )

    assert order.order_type == OrderType.MARKET
    assert order.price is None


def test_fill_cannot_exceed_quantity():
    order = Order(
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        price=10000,
        quantity=5,
    )

    with pytest.raises(ValueError):
        order.fill(6)
