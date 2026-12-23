
import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_microstructure_panel(api_url: str):

    st.header("Market Microstructure Analytics")

    try:
        response = httpx.get(
            f"{api_url}/microstructure",
            timeout=5.0,
        )
        response.raise_for_status()
        result = response.json()

    except httpx.HTTPError as error:
        st.error(f"Microstructure API error: {error}")
        return

    metrics = result.get("metrics", {})

    spread = metrics.get("latest_spread", 0)
    avg_spread = metrics.get("average_spread", 0)

    imbalance = metrics.get("latest_depth_imbalance", 0)
    avg_imbalance = metrics.get("average_depth_imbalance", 0)

    microprice = metrics.get(
        "average_microprice_deviation", 0
    )

    volatility = metrics.get("realized_volatility", 0)
    flow = metrics.get("trade_flow_imbalance", 0)

    st.caption(
        f"Simulation tick: {result.get('tick', 0)}"
    )

    # --------------------------------------------------------
    # KPI METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest Spread",
        f"{spread:.2f} ticks",
        f"{spread - avg_spread:+.2f} vs average",
    )

    col2.metric(
        "Depth Imbalance",
        f"{imbalance:.3f}",
        f"{imbalance - avg_imbalance:+.3f} vs average",
    )

    col3.metric(
        "Microprice Deviation",
        f"{microprice:.3f} ticks",
    )

    col4.metric(
        "Realized Volatility",
        f"{volatility:.8f}",
    )

    st.divider()

    # --------------------------------------------------------
    # MARKET PRESSURE
    # --------------------------------------------------------

    st.subheader("Order Book Pressure")

    if imbalance > 0.10:
        st.success(
            "Bid-side depth dominates the measured order book."
        )
    elif imbalance < -0.10:
        st.warning(
            "Ask-side depth dominates the measured order book."
        )
    else:
        st.info(
            "Order-book depth is relatively balanced."
        )

    # --------------------------------------------------------
    # DEPTH IMBALANCE GAUGE
    # --------------------------------------------------------

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=imbalance,
            title={"text": "Depth Imbalance"},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar": {"color": "#00d4aa"},
                "steps": [
                    {
                        "range": [-1, -0.2],
                        "color": "#522b32",
                    },
                    {
                        "range": [-0.2, 0.2],
                        "color": "#303b48",
                    },
                    {
                        "range": [0.2, 1],
                        "color": "#1e5147",
                    },
                ],
            },
        )
    )

    gauge.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_dark",
    )

    st.plotly_chart(
        gauge,
        width="stretch",
    )

    st.divider()

    # --------------------------------------------------------
    # TRADE FLOW
    # --------------------------------------------------------

    st.subheader("Trade Flow Imbalance")

    st.metric(
        "Trade Flow Imbalance",
        f"{flow:.3f}",
    )

    st.caption(
        "This metric currently remains neutral until "
        "aggressor-side trade identification is integrated."
    )

    # --------------------------------------------------------
    # COMPLETE METRICS
    # --------------------------------------------------------

    with st.expander("Raw Microstructure Data"):
        st.json(result)
