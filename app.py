import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from data_loader import fetch_stock_data
from feature_engineering import add_technical_indicators
from train import train_model

# Streamlit Page Configuration
st.set_page_config(
    page_title="Stock Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Price Prediction & Technical Dashboard")
st.markdown(
    "Analyze stock market trends, view technical indicators, and evaluate predictive model output."
)

# Sidebar Inputs
st.sidebar.header("User Options")
ticker = st.sidebar.text_input(
    "Stock Ticker Symbol",
    value="AAPL",
    help="Enter ticker symbols like AAPL, TSLA, NVDA, or Indian stocks like RELIANCE.NS, TATAMOTORS.NS",
)

start_date = st.sidebar.date_input(
    "Start Date", value=pd.to_datetime("2018-01-01")
)
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("2026-01-01"))

run_button = st.sidebar.button("Run Prediction & Analysis")

if run_button:
    try:
        with st.spinner(
            f"Fetching market data and training model for {ticker.upper()}..."
        ):
            model, results_df, metrics = train_model(
                ticker=ticker.upper(),
                start=str(start_date),
                end=str(end_date),
            )

        st.subheader(f"Results Summary for `{ticker.upper()}`")

        # Display Performance Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Root Mean Squared Error (RMSE)", f"{metrics['RMSE']:.2f}")
        col2.metric("Mean Absolute Error (MAE)", f"{metrics['MAE']:.2f}")
        col3.metric("R² Score", f"{metrics['R2']:.4f}")

        st.markdown("---")

        # Plot 1: Actual vs Predicted Prices
        st.subheader("Actual vs. Predicted Next Day Close Price")
        fig_pred = go.Figure()
        fig_pred.add_trace(
            go.Scatter(
                x=results_df["Date"],
                y=results_df["Target"],
                mode="lines",
                name="Actual Next Day Price",
                line=dict(color="#00CC96"),
            )
        )
        fig_pred.add_trace(
            go.Scatter(
                x=results_df["Date"],
                y=results_df["Predicted_Target"],
                mode="lines",
                name="Predicted Next Day Price",
                line=dict(color="#EF553B", dash="dash"),
            )
        )
        fig_pred.update_layout(
            xaxis_title="Date",
            yaxis_title="Price ($)",
            template="plotly_dark",
            legend=dict(x=0, y=1),
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        # Plot 2: Technical Indicators
        st.subheader("Technical Indicators (SMA & EMA)")
        fig_tech = go.Figure()
        fig_tech.add_trace(
            go.Scatter(
                x=results_df["Date"],
                y=results_df["Close"],
                mode="lines",
                name="Close Price",
                line=dict(color="#636EFA"),
            )
        )
        fig_tech.add_trace(
            go.Scatter(
                x=results_df["Date"],
                y=results_df["SMA_10"],
                mode="lines",
                name="SMA 10",
                line=dict(color="#AB63FA"),
            )
        )
        fig_tech.add_trace(
            go.Scatter(
                x=results_df["Date"],
                y=results_df["SMA_50"],
                mode="lines",
                name="SMA 50",
                line=dict(color="#FFA15A"),
            )
        )
        fig_tech.update_layout(
            xaxis_title="Date",
            yaxis_title="Price ($)",
            template="plotly_dark",
        )
        st.plotly_chart(fig_tech, use_container_width=True)

        # Recent Data Table
        st.subheader("Recent Predictions & Features Data")
        st.dataframe(
            results_df[
                [
                    "Date",
                    "Close",
                    "Target",
                    "Predicted_Target",
                    "RSI",
                    "MACD",
                ]
            ].tail(15)
        )

    except Exception as e:
        st.error(f"Error processing request: {e}")
else:
    st.info("Configure options on the sidebar and click 'Run Prediction & Analysis' to start.")