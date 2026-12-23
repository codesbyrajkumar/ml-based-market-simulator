
from backtesting.microstructure_history import MicrostructureHistory


def test_record_and_retrieve(tmp_path):
    db_path = tmp_path / "test_microstructure.db"

    history = MicrostructureHistory(db_path)

    metrics = {
        "observations": 10,
        "average_spread": 3.5,
        "latest_spread": 4.0,
        "average_depth_imbalance": 0.15,
        "latest_depth_imbalance": 0.20,
        "average_microprice_deviation": 0.25,
        "trade_flow_imbalance": 0.10,
        "realized_volatility": 0.0005,
    }

    history.record(10, metrics)

    result = history.get_latest()

    assert result is not None
    assert result["tick"] == 10
    assert result["latest_spread"] == 4.0
    assert result["average_depth_imbalance"] == 0.15
    assert history.get_count() == 1


def test_history_order(tmp_path):
    history = MicrostructureHistory(
        tmp_path / "test_history.db"
    )

    history.record(1, {"latest_spread": 2})
    history.record(2, {"latest_spread": 3})
    history.record(3, {"latest_spread": 4})

    records = history.get_history()

    assert len(records) == 3
    assert [r["tick"] for r in records] == [1, 2, 3]


def test_history_limit(tmp_path):
    history = MicrostructureHistory(
        tmp_path / "test_limit.db"
    )

    for tick in range(1, 6):
        history.record(tick, {"latest_spread": tick})

    records = history.get_history(limit=2)

    assert len(records) == 2
    assert [r["tick"] for r in records] == [4, 5]


def test_empty_history(tmp_path):
    history = MicrostructureHistory(
        tmp_path / "empty.db"
    )

    assert history.get_latest() is None
    assert history.get_count() == 0
    assert history.get_history() == []
