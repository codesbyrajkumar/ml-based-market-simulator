
import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from order_panel import render_order_panel
from portfolio_panel import render_portfolio_panel
from websocket_client import MarketWebSocketClient
from microstructure_panel import render_microstructure_panel

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MarketMaker Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0e14;
        color: #e6edf3;
    }

    [data-testid="stMetric"] {
        background-color: #151a23;
        border: 1px solid #252d3a;
        padding: 15px;
        border-radius: 8px;
    }

    [data-testid="stMetricLabel"] {
        color: #9da7b3;
    }

    [data-testid="stMetricValue"] {
        color: #e6edf3;
    }

    h1, h2, h3 {
        color: #e6edf3;
    }

    .status-normal {
        color: #00d395;
        font-weight: bold;
    }

    .status-warning {
        color: #ffb020;
        font-weight: bold;
    }

    .connection-online {
        color: #00d395;
        font-weight: bold;
    }

    .connection-offline {
        color: #ffb020;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("MARKETMAKER")

st.sidebar.caption("Simulated Electronic Exchange")

api_url = st.sidebar.text_input(
    "API Base URL",
    value=""https://ml-based-market-simulator.onrender.com"",
).rstrip("/")

refresh_interval = st.sidebar.selectbox(
    "Refresh interval",
    options=[1, 2, 3, 5],
    index=1,
    format_func=lambda x: f"{x} seconds",
)

st.sidebar.divider()

st.sidebar.markdown("### Navigation")

st.sidebar.markdown(
    """
    - Live Market
    - Order Book
    - Trade History
    - Risk Monitor
    - Portfolio & P&L
    """
)

st.sidebar.divider()

st.sidebar.caption(
    "Educational market simulation. "
    "Not connected to a real exchange."
)


# ============================================================
# WEBSOCKET CONNECTION
# ============================================================

ws_url = (
    api_url.replace("https://", "wss://")
    .replace("http://", "ws://")
    + "/ws/market"
)

if (
    "ws_client" not in st.session_state
    or st.session_state.ws_client.url != ws_url
):

    old_client = st.session_state.get("ws_client")

    if old_client is not None:
        old_client.stop()

    st.session_state.ws_client = MarketWebSocketClient(
        ws_url
    )

    st.session_state.ws_client.start()

    st.session_state.latest_market = None


# ============================================================
# API HELPERS
# ============================================================

def fetch_api(endpoint):

    response = httpx.get(
        f"{api_url}{endpoint}",
        timeout=5.0,
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# PRICE CHART
# ============================================================

def build_price_chart(history):

    if not history:
        return None

    df = pd.DataFrame(history)

    if df.empty:
        return None

    fig = go.Figure()

    if "reference_price_ticks" in df:

        fig.add_trace(
            go.Scatter(
                x=df["tick"],
                y=df["reference_price_ticks"],
                name="Reference Price",
                mode="lines",
                line=dict(width=2),
            )
        )

    if "order_book_mid_price_ticks" in df:

        fig.add_trace(
            go.Scatter(
                x=df["tick"],
                y=df["order_book_mid_price_ticks"],
                name="Order Book Mid",
                mode="lines",
                line=dict(width=2, dash="dot"),
            )
        )

    fig.update_layout(
        title="Market Price History",
        template="plotly_dark",
        paper_bgcolor="#0b0e14",
        plot_bgcolor="#151a23",
        height=380,
        xaxis_title="Simulation Tick",
        yaxis_title="Price (ticks)",
        legend=dict(orientation="h"),
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return fig


# ============================================================
# ORDER BOOK DEPTH CHART
# ============================================================

def build_depth_chart(depth):

    bids = depth.get("bids", [])
    asks = depth.get("asks", [])

    fig = go.Figure()

    if bids:

        fig.add_trace(
            go.Bar(
                x=[item["price"] for item in bids],
                y=[item["quantity"] for item in bids],
                name="Bids",
                hovertemplate=(
                    "Price: %{x}<br>"
                    "Quantity: %{y}<extra></extra>"
                ),
            )
        )

    if asks:

        fig.add_trace(
            go.Bar(
                x=[item["price"] for item in asks],
                y=[item["quantity"] for item in asks],
                name="Asks",
                hovertemplate=(
                    "Price: %{x}<br>"
                    "Quantity: %{y}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Order Book Depth",
        template="plotly_dark",
        paper_bgcolor="#0b0e14",
        plot_bgcolor="#151a23",
        height=380,
        xaxis_title="Price (ticks)",
        yaxis_title="Quantity",
        barmode="overlay",
        legend=dict(orientation="h"),
        margin=dict(l=20, r=20, t=50, b=20),
    )

    return fig


# ============================================================
# TRADE TABLE
# ============================================================

def build_trade_dataframe(trades):

    if not trades:
        return pd.DataFrame()

    df = pd.DataFrame(trades)

    preferred_columns = [
        "trade_id",
        "timestamp",
        "side",
        "price",
        "quantity",
        "notional",
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in df.columns
    ]

    if available_columns:
        df = df[available_columns]

    return df.iloc[::-1].reset_index(drop=True)


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title("MARKETMAKER TERMINAL")

st.caption(
    "Real-time simulated exchange | "
    "Market data | Order book | Risk monitoring | Portfolio"
)

st.divider()


# ============================================================
# LIVE DASHBOARD
# ============================================================

@st.fragment(run_every=refresh_interval)
def live_dashboard():

    ws_client = st.session_state.ws_client

    # --------------------------------------------------------
    # RECEIVE WEBSOCKET MESSAGES
    # --------------------------------------------------------

    for message in ws_client.get_messages():

        message_type = message.get("type")

        if message_type == "market_update":

            st.session_state.latest_market = message

    market = st.session_state.get("latest_market")

    # --------------------------------------------------------
    # FETCH REST DATA
    # --------------------------------------------------------

    try:

        depth = fetch_api(
            "/market/depth?levels=5"
        )

        history_data = fetch_api(
            "/market/history?limit=200"
        )

        trade_data = fetch_api(
            "/trades?limit=50"
        )

        risk = fetch_api("/risk")

        portfolio = fetch_api("/portfolio")

        if market is None:
            market = fetch_api("/market")

    except httpx.HTTPError as error:

        st.error(
            f"Cannot connect to MarketMaker API: {error}"
        )

        st.info(
            f"Check that FastAPI is running at {api_url}"
        )

        return

    except Exception as error:

        st.error(f"Dashboard error: {error}")

        return

    # --------------------------------------------------------
    # CONNECTION STATUS
    # --------------------------------------------------------

    if ws_client.is_connected():

        st.markdown(
            '<p class="connection-online">'
            '● WEBSOCKET CONNECTED — LIVE MARKET STREAM'
            '</p>',
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            '<p class="connection-offline">'
            '● WEBSOCKET DISCONNECTED — RECONNECTING'
            '</p>',
            unsafe_allow_html=True,
        )

        if ws_client.last_error:

            st.caption(
                f"Connection detail: {ws_client.last_error}"
            )

    # --------------------------------------------------------
    # MARKET STATUS
    # --------------------------------------------------------

    if risk["status"] == "NORMAL":

        st.markdown(
            '<p class="status-normal">'
            '● MARKET STATUS: NORMAL'
            '</p>',
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            '<p class="status-warning">'
            '● MARKET STATUS: WARNING'
            '</p>',
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------
    # MARKET OVERVIEW
    # --------------------------------------------------------

    st.subheader("Market Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Reference Price",
        f"{market['reference_price_ticks']:,}",
    )

    col2.metric(
        "Best Bid",
        (
            f"{market['best_bid']:,}"
            if market["best_bid"] is not None
            else "N/A"
        ),
    )

    col3.metric(
        "Best Ask",
        (
            f"{market['best_ask']:,}"
            if market["best_ask"] is not None
            else "N/A"
        ),
    )

    col4.metric(
        "Spread",
        (
            f"{market['spread_ticks']} ticks"
            if market["spread_ticks"] is not None
            else "N/A"
        ),
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Simulation Tick",
        f"{market['tick']:,}",
    )

    col6.metric(
        "Active Orders",
        f"{market['active_orders']:,}",
    )

    col7.metric(
        "Total Trades",
        f"{market['total_trades']:,}",
    )

    col8.metric(
        "Reference Deviation",
        (
            f"{risk['reference_deviation_pct']:.3f}%"
            if risk["reference_deviation_pct"] is not None
            else "N/A"
        ),
    )

    st.divider()

    # --------------------------------------------------------
    # MARKET ANALYTICS
    # --------------------------------------------------------

    st.subheader("Market Analytics")

    chart_col, depth_col = st.columns(2)

    history = history_data.get("history", [])

    with chart_col:

        price_fig = build_price_chart(history)

        if price_fig is not None:

            st.plotly_chart(
                price_fig,
                use_container_width=True,
            )

        else:

            st.info("Waiting for market history.")

    with depth_col:

        depth_fig = build_depth_chart(depth)

        st.plotly_chart(
            depth_fig,
            use_container_width=True,
        )

    st.divider()

    # --------------------------------------------------------
    # ORDER MANAGEMENT
    # --------------------------------------------------------

    render_order_panel(api_url)

    st.divider()

    # --------------------------------------------------------
    # ORDER BOOK
    # --------------------------------------------------------

    st.subheader("Order Book")

    bid_col, ask_col = st.columns(2)

    bids = depth.get("bids", [])
    asks = depth.get("asks", [])

    with bid_col:

        st.markdown("### Bids")

        if bids:

            st.dataframe(
                pd.DataFrame(bids),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No active bids.")

    with ask_col:

        st.markdown("### Asks")

        if asks:

            st.dataframe(
                pd.DataFrame(asks),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No active asks.")

    st.divider()

    # --------------------------------------------------------
    # TRADE HISTORY
    # --------------------------------------------------------

    st.subheader("Recent Trades")

    trades = trade_data.get("trades", [])

    trade_df = build_trade_dataframe(trades)

    if not trade_df.empty:

        st.dataframe(
            trade_df.head(20),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info("No trades recorded yet.")

    st.divider()

    # --------------------------------------------------------
    # RISK MONITOR
    # --------------------------------------------------------

    st.subheader("Risk Monitor")

    risk_col1, risk_col2, risk_col3 = st.columns(3)

    risk_col1.metric(
        "Bid Depth (Top 5)",
        f"{risk['bid_depth_top_5']:,}",
    )

    risk_col2.metric(
        "Ask Depth (Top 5)",
        f"{risk['ask_depth_top_5']:,}",
    )

    risk_col3.metric(
        "Active Orders",
        f"{risk['active_orders']:,}",
    )

    if risk["warnings"]:

        for warning in risk["warnings"]:
            st.warning(warning)

    else:

        st.success(
            "No market structure warnings detected."
        )

    st.divider()

    # --------------------------------------------------------
    # PORTFOLIO & P&L
    # --------------------------------------------------------

    render_portfolio_panel(api_url)
    render_microstructure_panel(api_url)

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    st.divider()

    st.caption(
        f"Latest WebSocket market tick: {market['tick']} "
        f"| Automatic refresh: {refresh_interval}s"
    )
    


# ============================================================
# RENDER DASHBOARD
# ============================================================

live_dashboard()
