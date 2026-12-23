
import asyncio
import threading

from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Literal

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, Field, model_validator

from engine.order import Order, Side, OrderType
from market_simulator.market import MarketSimulator
from portfolio.tracker import PortfolioTracker
from backtesting.microstructure import MicrostructureAnalytics


# ============================================================
# CONFIGURATION
# ============================================================

SIMULATION_INTERVAL = 1.0
MAX_WEBSOCKET_CLIENTS = 100

MAX_MARKET_HISTORY = 1000
MAX_TRADE_HISTORY = 5000

INITIAL_PORTFOLIO_CASH = 1_000_000


# ============================================================
# WEBSOCKET CONNECTION MANAGER
# ============================================================

class ConnectionManager:

    def __init__(self):
        self.active_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):

        if len(self.active_connections) >= MAX_WEBSOCKET_CLIENTS:
            await websocket.close(code=1013)
            return False

        await websocket.accept()
        self.active_connections.add(websocket)

        return True

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    async def broadcast(self, message: dict):

        if not self.active_connections:
            return

        connections = list(self.active_connections)

        results = await asyncio.gather(
            *[
                websocket.send_json(message)
                for websocket in connections
            ],
            return_exceptions=True,
        )

        for websocket, result in zip(connections, results):

            if isinstance(result, Exception):
                self.disconnect(websocket)


manager = ConnectionManager()


# ============================================================
# ORDER REQUEST MODEL
# ============================================================

class OrderRequest(BaseModel):

    side: Literal["BUY", "SELL"]
    order_type: Literal["LIMIT", "MARKET"]

    quantity: int = Field(gt=0)
    price: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_price(self):

        if self.order_type == "LIMIT" and self.price is None:
            raise ValueError("LIMIT orders require a price.")

        if self.order_type == "MARKET" and self.price is not None:
            raise ValueError("MARKET orders must not specify a price.")

        return self


# ============================================================
# SERIALIZATION HELPERS
# ============================================================

def enum_value(value):

    if isinstance(value, Enum):
        return value.value

    return value


def serialize_order(order):

    return {
        "order_id": order.order_id,
        "side": enum_value(order.side),
        "order_type": enum_value(order.order_type),
        "quantity": order.quantity,
        "price": order.price,
        "filled_quantity": order.filled_quantity,
        "remaining_quantity": order.remaining_quantity,
        "status": enum_value(order.status),
    }


def serialize_trade(trade):

    if is_dataclass(trade):
        return asdict(trade)

    if hasattr(trade, "__dict__"):
        return dict(trade.__dict__)

    raise TypeError("Unsupported trade object.")


# ============================================================
# MARKET SNAPSHOT
# ============================================================

def build_market_snapshot(simulator):

    engine = simulator.engine
    book = engine.order_book

    best_bid = book.best_bid
    best_ask = book.best_ask

    spread = None
    book_mid = None

    if best_bid is not None and best_ask is not None:

        spread = best_ask - best_bid
        book_mid = (best_bid + best_ask) / 2

    depth = book.market_depth(levels=5)

    return {
        "type": "market_update",
        "tick": simulator.tick,
        "reference_price_ticks": simulator.mid_price,
        "order_book_mid_price_ticks": book_mid,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_ticks": spread,
        "active_orders": len(book.orders),
        "total_trades": len(engine.trades),
        "depth": depth,
    }


# ============================================================
# MARKET RISK MONITORING
# ============================================================

def calculate_market_risk(simulator):

    book = simulator.engine.order_book

    best_bid = book.best_bid
    best_ask = book.best_ask

    warnings = []

    spread = None
    book_mid = None
    reference_deviation_pct = None

    if best_bid is None:
        warnings.append("No active bid orders.")

    if best_ask is None:
        warnings.append("No active ask orders.")

    if best_bid is not None and best_ask is not None:

        spread = best_ask - best_bid
        book_mid = (best_bid + best_ask) / 2

        if spread <= 0:
            warnings.append("Order book is crossed or locked.")

        if spread > 100:
            warnings.append("Market spread exceeds 100 ticks.")

        if book_mid != 0:

            reference_deviation_pct = (
                abs(simulator.mid_price - book_mid) / book_mid
            ) * 100

            if reference_deviation_pct > 1:
                warnings.append(
                    "Reference price deviates from order book "
                    "midpoint by more than 1%."
                )

    depth = book.market_depth(levels=5)

    bid_depth = sum(
        level["quantity"]
        for level in depth.get("bids", [])
    )

    ask_depth = sum(
        level["quantity"]
        for level in depth.get("asks", [])
    )

    if bid_depth == 0:
        warnings.append("Top-five bid depth is empty.")

    if ask_depth == 0:
        warnings.append("Top-five ask depth is empty.")

    return {
        "status": "WARNING" if warnings else "NORMAL",
        "tick": simulator.tick,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_ticks": spread,
        "order_book_mid_price_ticks": book_mid,
        "reference_price_ticks": simulator.mid_price,
        "reference_deviation_pct": reference_deviation_pct,
        "bid_depth_top_5": bid_depth,
        "ask_depth_top_5": ask_depth,
        "active_orders": len(book.orders),
        "total_trades": len(simulator.engine.trades),
        "warnings": warnings,
    }


# ============================================================
# MICROSTRUCTURE ANALYTICS
# ============================================================

def update_microstructure(simulator, analytics):

    book = simulator.engine.order_book

    best_bid = book.best_bid
    best_ask = book.best_ask

    if best_bid is None or best_ask is None:
        return analytics.snapshot()

    if best_bid > best_ask:
        return analytics.snapshot()

    depth = book.market_depth(levels=5)

    bid_depth = sum(
        level["quantity"]
        for level in depth.get("bids", [])
    )

    ask_depth = sum(
        level["quantity"]
        for level in depth.get("asks", [])
    )

    analytics.update_order_book(
        best_bid=best_bid,
        best_ask=best_ask,
        bid_depth=bid_depth,
        ask_depth=ask_depth,
    )

    return analytics.snapshot()


def get_microstructure_safely(app):

    with app.state.market_lock:

        simulator = app.state.simulator
        analytics = app.state.microstructure

        metrics = update_microstructure(
            simulator,
            analytics,
        )

        return {
            "tick": simulator.tick,
            "metrics": metrics,
        }


# ============================================================
# SYNCHRONIZED MARKET OPERATIONS
# ============================================================

def get_market_snapshot_safely(app):

    with app.state.market_lock:
        return build_market_snapshot(app.state.simulator)


def get_market_depth_safely(app, levels):

    with app.state.market_lock:

        return app.state.simulator.engine.order_book.market_depth(
            levels=levels
        )


def get_risk_safely(app):

    with app.state.market_lock:
        return calculate_market_risk(app.state.simulator)


def get_order_safely(app, order_id):

    with app.state.market_lock:

        return app.state.simulator.engine.order_book.get_order(
            order_id
        )


# ============================================================
# PORTFOLIO-AWARE ORDER SUBMISSION
# ============================================================

def submit_order_safely(app, order):

    with app.state.market_lock:

        simulator = app.state.simulator
        portfolio = app.state.portfolio

        portfolio.register_order(order.order_id)

        trades = simulator.engine.submit_order(order)

        serialized_trades = []

        for trade in trades:

            portfolio.process_trade(trade)

            serialized = serialize_trade(trade)
            serialized_trades.append(serialized)

            app.state.trade_history.append(serialized)

        snapshot = build_market_snapshot(simulator)

        update_microstructure(
            simulator,
            app.state.microstructure,
        )

        return serialized_trades, snapshot


# ============================================================
# ORDER CANCELLATION
# ============================================================

def cancel_order_safely(app, order_id):

    with app.state.market_lock:

        simulator = app.state.simulator

        cancelled = simulator.engine.order_book.cancel_order(
            order_id
        )

        if not cancelled:
            return False, None

        snapshot = build_market_snapshot(simulator)

        update_microstructure(
            simulator,
            app.state.microstructure,
        )

        return True, snapshot


# ============================================================
# SIMULATION STEP
# ============================================================

def simulation_step_safely(app):

    with app.state.market_lock:

        simulator = app.state.simulator
        portfolio = app.state.portfolio

        result = simulator.step()

        # Process fills involving dashboard orders.
        for trade in result["trades"]:
            portfolio.process_trade(trade)

        snapshot = build_market_snapshot(simulator)

        serialized_trades = [
            serialize_trade(trade)
            for trade in result["trades"]
        ]

        app.state.market_history.append(snapshot)

        for trade in serialized_trades:
            app.state.trade_history.append(trade)

        # Record market microstructure on every simulation tick.
        microstructure = update_microstructure(
            simulator,
            app.state.microstructure,
        )

        return snapshot, serialized_trades, microstructure


# ============================================================
# PORTFOLIO SNAPSHOT
# ============================================================

def get_portfolio_safely(app):

    with app.state.market_lock:

        simulator = app.state.simulator
        portfolio = app.state.portfolio

        return portfolio.snapshot(simulator.mid_price)


# ============================================================
# CONTINUOUS MARKET SIMULATION
# ============================================================

async def simulation_loop(app: FastAPI):

    while True:

        try:

            await asyncio.sleep(SIMULATION_INTERVAL)

            snapshot, trades, microstructure = await asyncio.to_thread(
                simulation_step_safely,
                app,
            )

            await manager.broadcast(snapshot)

            for trade in trades:

                await manager.broadcast({
                    "type": "trade",
                    "trade": trade,
                })

            await manager.broadcast({
                "type": "microstructure_update",
                "metrics": microstructure,
            })

        except asyncio.CancelledError:
            raise

        except Exception as error:

            await manager.broadcast({
                "type": "simulation_error",
                "message": str(error),
            })

            await asyncio.sleep(1)


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.market_lock = threading.RLock()

    simulator = MarketSimulator(
        initial_price=10000,
        scenario="normal",
        seed=42,
    )

    # Initialize market liquidity.
    with app.state.market_lock:
        simulator.run(steps=1)

    app.state.simulator = simulator

    # Correctly initialize the analytics object.
    app.state.microstructure = MicrostructureAnalytics(
        window=100
    )

    app.state.portfolio = PortfolioTracker(
        initial_cash=INITIAL_PORTFOLIO_CASH
    )

    app.state.market_history = deque(
        maxlen=MAX_MARKET_HISTORY
    )

    app.state.trade_history = deque(
        maxlen=MAX_TRADE_HISTORY
    )

    # Initial market and analytics snapshots.
    with app.state.market_lock:

        app.state.market_history.append(
            build_market_snapshot(simulator)
        )

        update_microstructure(
            simulator,
            app.state.microstructure,
        )

    simulation_task = asyncio.create_task(
        simulation_loop(app)
    )

    yield

    simulation_task.cancel()

    with suppress(asyncio.CancelledError):
        await simulation_task


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="MarketMaker API",
    description=(
        "Educational simulated electronic exchange, "
        "market-making and portfolio monitoring API."
    ),
    version="1.3.0",
    lifespan=lifespan,
)


# ============================================================
# GENERAL ENDPOINTS
# ============================================================

@app.get("/")
def root():

    return {
        "message": "MarketMaker API is running.",
        "version": "1.3.0",
        "docs": "/docs",
        "health": "/health",
        "market": "/market",
        "portfolio": "/portfolio",
        "microstructure": "/microstructure",
        "websocket": "/ws/market",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "MarketMaker API",
    }


# ============================================================
# MARKET ENDPOINTS
# ============================================================

@app.get("/market")
def get_market(request: Request):

    return get_market_snapshot_safely(request.app)


@app.get("/market/depth")
def get_market_depth(
    request: Request,
    levels: int = Query(default=5, ge=1, le=50),
):

    return get_market_depth_safely(
        request.app,
        levels,
    )


@app.get("/market/history")
def get_market_history(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
):

    with request.app.state.market_lock:

        records = list(
            request.app.state.market_history
        )[-limit:]

        return {
            "count": len(records),
            "history": records,
        }


# ============================================================
# TRADE HISTORY
# ============================================================

@app.get("/trades")
def get_trade_history(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
):

    with request.app.state.market_lock:

        records = list(
            request.app.state.trade_history
        )[-limit:]

        return {
            "count": len(records),
            "trades": records,
        }


# ============================================================
# RISK MONITORING
# ============================================================

@app.get("/risk")
def get_risk_status(request: Request):

    return get_risk_safely(request.app)


# ============================================================
# MICROSTRUCTURE ANALYTICS
# ============================================================

@app.get("/microstructure")
def get_microstructure(request: Request):

    return get_microstructure_safely(request.app)


# ============================================================
# PORTFOLIO MONITORING
# ============================================================

@app.get("/portfolio")
def get_portfolio(request: Request):

    return get_portfolio_safely(request.app)


# ============================================================
# ORDER MANAGEMENT
# ============================================================

@app.post("/orders")
async def submit_order(
    order_request: OrderRequest,
    request: Request,
):

    try:

        order = Order(
            side=Side(order_request.side),
            order_type=OrderType(order_request.order_type),
            quantity=order_request.quantity,
            price=order_request.price,
        )

        trades, snapshot = await asyncio.to_thread(
            submit_order_safely,
            request.app,
            order,
        )

        await manager.broadcast({
            "type": "order_update",
            "order": serialize_order(order),
        })

        for trade in trades:

            await manager.broadcast({
                "type": "trade",
                "trade": trade,
            })

        await manager.broadcast(snapshot)

        return {
            "message": "Order submitted successfully.",
            "order": serialize_order(order),
            "trades": trades,
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


@app.get("/orders/{order_id}")
def get_order(
    order_id: str,
    request: Request,
):

    order = get_order_safely(
        request.app,
        order_id,
    )

    if order is None:

        raise HTTPException(
            status_code=404,
            detail="Order not found or no longer active.",
        )

    return serialize_order(order)


@app.delete("/orders/{order_id}")
async def cancel_order(
    order_id: str,
    request: Request,
):

    cancelled, snapshot = await asyncio.to_thread(
        cancel_order_safely,
        request.app,
        order_id,
    )

    if not cancelled:

        raise HTTPException(
            status_code=404,
            detail="Order not found or could not be cancelled.",
        )

    await manager.broadcast({
        "type": "order_cancelled",
        "order_id": order_id,
    })

    await manager.broadcast(snapshot)

    return {
        "message": "Order cancelled successfully.",
        "order_id": order_id,
    }


# ============================================================
# WEBSOCKET MARKET STREAM
# ============================================================

@app.websocket("/ws/market")
async def market_websocket(websocket: WebSocket):

    connected = await manager.connect(websocket)

    if not connected:
        return

    try:

        snapshot = await asyncio.to_thread(
            get_market_snapshot_safely,
            websocket.app,
        )

        await websocket.send_json(snapshot)

        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:

        manager.disconnect(websocket)

    except Exception:

        manager.disconnect(websocket)
