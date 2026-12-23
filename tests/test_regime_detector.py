
from market_simulator.regime_detector import MarketRegimeDetector


def test_detector_starts_in_warmup():
    detector = MarketRegimeDetector()

    result = detector.snapshot()

    assert result["regime"] == "WARMUP"


def test_detector_identifies_normal_market():
    detector = MarketRegimeDetector(
        window=30,
        min_observations=10,
    )

    for _ in range(15):
        result = detector.update(
            best_bid=9999,
            best_ask=10001,
            bid_depth=100,
            ask_depth=100,
        )

    assert result["regime"] == "NORMAL"


def test_detector_identifies_trending_market():
    detector = MarketRegimeDetector(
        window=30,
        min_observations=10,
        volatility_threshold=1.0,
        trend_return_threshold=0.001,
        trend_efficiency_threshold=0.55,
    )

    for i in range(20):
        price = 10000 + i * 10

        result = detector.update(
            best_bid=price - 1,
            best_ask=price + 1,
            bid_depth=100,
            ask_depth=100,
        )

    assert result["regime"] == "TRENDING"
    assert result["trend_direction"] == "UP"


def test_detector_identifies_illiquid_market():
    detector = MarketRegimeDetector(
        window=30,
        min_observations=10,
        relative_spread_threshold=0.001,
        min_depth=10,
    )

    for _ in range(15):
        result = detector.update(
            best_bid=9900,
            best_ask=10100,
            bid_depth=2,
            ask_depth=2,
        )

    assert result["regime"] == "ILLIQUID"


def test_detector_identifies_high_volatility():
    detector = MarketRegimeDetector(
        window=30,
        min_observations=10,
        volatility_threshold=0.0001,
    )

    prices = [
        10000, 10200, 9800, 10300, 9700,
        10400, 9600, 10500, 9500, 10600,
        9400, 10700, 9300, 10800, 9200,
    ]

    for price in prices:
        result = detector.update(
            best_bid=price - 1,
            best_ask=price + 1,
            bid_depth=100,
            ask_depth=100,
        )

    assert result["regime"] == "HIGH_VOLATILITY"


def test_detector_reset():
    detector = MarketRegimeDetector()

    detector.update(9999, 10001, 100, 100)
    detector.reset()

    assert detector.snapshot()["regime"] == "WARMUP"
    assert detector.snapshot()["observations"] == 0
