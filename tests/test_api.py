
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():

    with TestClient(app) as test_client:
        yield test_client


# ============================================================
# BASIC API TESTS
# ============================================================

def test_root_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert "MarketMaker API is running." == data["message"]


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


# ============================================================
# MARKET TESTS
# ============================================================

def test_market_endpoint(client):

    response = client.get("/market")

    assert response.status_code == 200

    data = response.json()

    assert data["type"] == "market_update"
    assert data["tick"] >= 1
    assert data["best_bid"] is not None
    assert data["best_ask"] is not None
    assert data["spread_ticks"] > 0


def test_market_depth_endpoint(client):

    response = client.get("/market/depth?levels=5")

    assert response.status_code == 200

    data = response.json()

    assert "bids" in data
    assert "asks" in data


def test_market_history_endpoint(client):

    response = client.get("/market/history?limit=10")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] >= 1
    assert data["count"] <= 10
    assert len(data["history"]) == data["count"]


def test_market_history_limit_validation(client):

    response = client.get("/market/history?limit=0")

    assert response.status_code == 422


# ============================================================
# RISK TESTS
# ============================================================

def test_risk_endpoint(client):

    response = client.get("/risk")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] in ["NORMAL", "WARNING"]

    assert "warnings" in data

    assert "bid_depth_top_5" in data

    assert "ask_depth_top_5" in data


# ============================================================
# ORDER TESTS
# ============================================================

def test_submit_limit_order(client):

    response = client.post(
        "/orders",
        json={
            "side": "BUY",
            "order_type": "LIMIT",
            "quantity": 2,
            "price": 1,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["order"]["side"] == "BUY"
    assert data["order"]["order_type"] == "LIMIT"
    assert data["order"]["quantity"] == 2
    assert data["order"]["price"] == 1

    assert data["order"]["order_id"] is not None


def test_limit_order_can_be_retrieved_and_cancelled(client):

    submit_response = client.post(
        "/orders",
        json={
            "side": "BUY",
            "order_type": "LIMIT",
            "quantity": 2,
            "price": 1,
        },
    )

    assert submit_response.status_code == 200

    order_id = submit_response.json()["order"]["order_id"]

    get_response = client.get(
        f"/orders/{order_id}"
    )

    assert get_response.status_code == 200

    assert get_response.json()["order_id"] == order_id

    cancel_response = client.delete(
        f"/orders/{order_id}"
    )

    assert cancel_response.status_code == 200

    assert cancel_response.json()["order_id"] == order_id

    # Cancelled orders should no longer be active.
    missing_response = client.get(
        f"/orders/{order_id}"
    )

    assert missing_response.status_code == 404


def test_limit_order_requires_price(client):

    response = client.post(
        "/orders",
        json={
            "side": "BUY",
            "order_type": "LIMIT",
            "quantity": 2,
        },
    )

    assert response.status_code == 422


def test_market_order_rejects_price(client):

    response = client.post(
        "/orders",
        json={
            "side": "BUY",
            "order_type": "MARKET",
            "quantity": 2,
            "price": 10000,
        },
    )

    assert response.status_code == 422


def test_order_rejects_zero_quantity(client):

    response = client.post(
        "/orders",
        json={
            "side": "BUY",
            "order_type": "LIMIT",
            "quantity": 0,
            "price": 1,
        },
    )

    assert response.status_code == 422


def test_market_order_creates_trade_history(client):

    response = client.post(
        "/orders",
        json={
            "side": "BUY",
            "order_type": "MARKET",
            "quantity": 1,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["trades"]) >= 1

    history_response = client.get("/trades?limit=100")

    assert history_response.status_code == 200

    history = history_response.json()

    assert history["count"] >= 1


# ============================================================
# TRADE HISTORY TESTS
# ============================================================

def test_trade_history_endpoint(client):

    response = client.get("/trades?limit=10")

    assert response.status_code == 200

    data = response.json()

    assert "count" in data
    assert "trades" in data

    assert data["count"] <= 10


def test_trade_history_limit_validation(client):

    response = client.get("/trades?limit=0")

    assert response.status_code == 422


# ============================================================
# WEBSOCKET TEST
# ============================================================

def test_market_websocket(client):

    with client.websocket_connect("/ws/market") as websocket:

        message = websocket.receive_json()

        assert message["type"] == "market_update"

        assert "tick" in message

        assert "best_bid" in message

        assert "best_ask" in message
