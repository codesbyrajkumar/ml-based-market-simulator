import httpx
import streamlit as st


def format_number(value, decimals=2):
    """Format numeric values with thousands separators."""
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def render_portfolio_panel(api_url):
    """
    Fetch and render portfolio metrics from the MarketMaker API.

    Endpoint:
        GET /portfolio
    """

    st.subheader("Portfolio & P&L Monitoring")

    try:
        response = httpx.get(
            f"{api_url}/portfolio",
            timeout=5.0,
        )

        response.raise_for_status()
        portfolio = response.json()

    except httpx.HTTPError as error:
        st.error(f"Unable to fetch portfolio data: {error}")
        return

    except Exception as error:
        st.error(f"Portfolio panel error: {error}")
        return

    # --------------------------------------------------------
    # EXTRACT PORTFOLIO DATA
    # --------------------------------------------------------

    initial_cash = portfolio.get("initial_cash", 0)
    cash = portfolio.get("cash", 0)
    position = portfolio.get("position", 0)

    average_entry = portfolio.get(
        "average_entry_price", 0
    )

    mark_price = portfolio.get("mark_price", 0)

    realized_pnl = portfolio.get("realized_pnl", 0)
    unrealized_pnl = portfolio.get("unrealized_pnl", 0)
    total_pnl = portfolio.get("total_pnl", 0)

    equity = portfolio.get("equity", 0)

    trade_count = portfolio.get("trade_count", 0)
    total_volume = portfolio.get("total_volume", 0)

    # --------------------------------------------------------
    # POSITION STATUS
    # --------------------------------------------------------

    if position > 0:
        position_status = "LONG"

    elif position < 0:
        position_status = "SHORT"

    else:
        position_status = "FLAT"

    st.caption(
        f"Portfolio status: {position_status}"
    )

    # --------------------------------------------------------
    # PRIMARY PORTFOLIO METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Portfolio Equity",
        format_number(equity),
        delta=format_number(total_pnl),
        help="Current cash plus marked-to-market position value.",
    )

    col2.metric(
        "Available Cash",
        format_number(cash),
    )

    col3.metric(
        "Net Position",
        f"{position:,}",
    )

    col4.metric(
        "Total P&L",
        format_number(total_pnl),
        delta=format_number(total_pnl),
    )

    st.divider()

    # --------------------------------------------------------
    # P&L BREAKDOWN
    # --------------------------------------------------------

    st.markdown("### P&L Breakdown")

    pnl1, pnl2, pnl3 = st.columns(3)

    pnl1.metric(
        "Realized P&L",
        format_number(realized_pnl),
    )

    pnl2.metric(
        "Unrealized P&L",
        format_number(unrealized_pnl),
    )

    pnl3.metric(
        "Average Entry Price",
        format_number(average_entry),
    )

    st.divider()

    # --------------------------------------------------------
    # POSITION AND MARKET INFORMATION
    # --------------------------------------------------------

    st.markdown("### Position Details")

    detail1, detail2, detail3 = st.columns(3)

    detail1.metric(
        "Mark Price",
        format_number(mark_price),
    )

    detail2.metric(
        "Initial Capital",
        format_number(initial_cash),
    )

    detail3.metric(
        "Trade Count",
        f"{trade_count:,}",
    )

    # --------------------------------------------------------
    # EXECUTION STATISTICS
    # --------------------------------------------------------

    st.markdown("### Execution Statistics")

    execution1, execution2 = st.columns(2)

    execution1.metric(
        "Total Executed Volume",
        f"{total_volume:,}",
    )

    execution2.metric(
        "Average Position Cost",
        format_number(average_entry),
    )

    # --------------------------------------------------------
    # PORTFOLIO ACCOUNTING DETAILS
    # --------------------------------------------------------

    with st.expander("View portfolio accounting details"):

        st.json(portfolio)