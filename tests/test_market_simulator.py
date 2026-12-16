
import pytest

from market_simulator.price_process import PriceProcess
from market_simulator.order_flow import OrderFlowGenerator
from market_simulator.market import MarketSimulator


def test_price_process():
    process = PriceProcess(seed=42)

    price = process.step()

    assert price > 0


def test_price_process_rejects_invalid_price():
    with pytest.raises(ValueError):
        PriceProcess(initial_price=-100)


def test_order_flow_generates_orders():
    generator = OrderFlowGenerator(seed=42)

    order = generator.generate_order(10000)

    assert order.quantity > 0


def test_invalid_mid_price():
    generator = OrderFlowGenerator()

    with pytest.raises(ValueError):
        generator.generate_order(0)


def test_market_simulator_initialization():
    market = MarketSimulator()

    assert market.mid_price == 10000
    assert market.tick == 0


def test_market_simulator_runs():
    market = MarketSimulator(seed=42)

    results = market.run(steps=100)

    assert len(results) == 100
    assert market.tick == 100
    assert len(market.price_history) == 101


def test_market_simulator_records_prices():
    market = MarketSimulator(seed=42)

    market.run(steps=50)

    assert all(price > 0 for price in market.price_history)


def test_market_simulator_rejects_unknown_scenario():
    with pytest.raises(ValueError):
        MarketSimulator(scenario="unknown")


def test_market_simulator_rejects_invalid_steps():
    market = MarketSimulator()

    with pytest.raises(ValueError):
        market.run(steps=0)
