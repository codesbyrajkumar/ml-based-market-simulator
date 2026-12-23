
import httpx
import streamlit as st


def render_order_panel(api_url: str):
    st.subheader("Order Management")

    submit_tab, status_tab, cancel_tab = st.tabs(
        ["Submit Order", "Order Status", "Cancel Order"]
    )

    # -------------------------
    # SUBMIT ORDER
    # -------------------------
    with submit_tab:
        with st.form("order_submission_form"):
            col1, col2 = st.columns(2)

            with col1:
                side = st.selectbox("Side", ["BUY", "SELL"])

            with col2:
                order_type = st.selectbox(
                    "Order Type", ["LIMIT", "MARKET"]
                )

            quantity = st.number_input(
                "Quantity", min_value=1, value=10, step=1
            )

            price = None

            if order_type == "LIMIT":
                price = st.number_input(
                    "Limit Price (ticks)",
                    min_value=1,
                    value=10000,
                    step=1,
                )

            submitted = st.form_submit_button(
                "Submit Order", use_container_width=True
            )

        if submitted:
            payload = {
                "side": side,
                "order_type": order_type,
                "quantity": int(quantity),
                "price": int(price) if price is not None else None,
            }

            try:
                response = httpx.post(
                    f"{api_url}/orders",
                    json=payload,
                    timeout=10,
                )

                if response.is_success:
                    result = response.json()
                    st.success("Order submitted successfully.")
                    st.json(result)

                    order_id = result.get("order_id")
                    if order_id:
                        st.code(str(order_id), language=None)
                        st.caption("Save this Order ID for lookup or cancellation.")

                else:
                    st.error(f"Order rejected: HTTP {response.status_code}")
                    st.code(response.text)

            except httpx.RequestError as error:
                st.error(f"API connection failed: {error}")

    # -------------------------
    # ORDER STATUS
    # -------------------------
    with status_tab:
        order_id = st.text_input(
            "Order ID",
            key="status_order_id",
            placeholder="Enter an order ID",
        )

        if st.button("Check Order Status", key="check_order"):
            if not order_id.strip():
                st.warning("Enter an order ID.")
            else:
                try:
                    response = httpx.get(
                        f"{api_url}/orders/{order_id.strip()}",
                        timeout=10,
                    )

                    if response.is_success:
                        st.success("Order found.")
                        st.json(response.json())
                    elif response.status_code == 404:
                        st.error("Order not found.")
                    else:
                        st.error(f"Request failed: HTTP {response.status_code}")
                        st.code(response.text)

                except httpx.RequestError as error:
                    st.error(f"API connection failed: {error}")

    # -------------------------
    # CANCEL ORDER
    # -------------------------
    with cancel_tab:
        cancel_id = st.text_input(
            "Order ID to cancel",
            key="cancel_order_id",
            placeholder="Enter an order ID",
        )

        confirm_cancel = st.checkbox(
            "I confirm this is the correct simulated order."
        )

        if st.button(
            "Cancel Order",
            key="cancel_order_button",
            disabled=not confirm_cancel,
        ):
            if not cancel_id.strip():
                st.warning("Enter an order ID.")
            else:
                try:
                    response = httpx.delete(
                        f"{api_url}/orders/{cancel_id.strip()}",
                        timeout=10,
                    )

                    if response.is_success:
                        st.success("Cancellation request completed.")
                        if response.content:
                            st.json(response.json())
                    elif response.status_code == 404:
                        st.error("Order not found.")
                    else:
                        st.error(
                            f"Cancellation failed: HTTP {response.status_code}"
                        )
                        st.code(response.text)

                except httpx.RequestError as error:
                    st.error(f"API connection failed: {error}")
