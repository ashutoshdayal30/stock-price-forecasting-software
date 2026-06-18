"""Plotly chart builders for the Streamlit dashboard."""

import pandas as pd
import plotly.graph_objects as go


def create_price_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    """Create an interactive candlestick price chart."""
    figure = go.Figure(
        data=[
            go.Candlestick(
                x=data["Date"],
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name=ticker,
            )
        ]
    )
    figure.update_layout(
        title=f"{ticker} Price History",
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        template="plotly_white",
    )
    return figure


def create_volume_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    """Create a bar chart of trading volume."""
    figure = go.Figure(
        data=[
            go.Bar(
                x=data["Date"],
                y=data["Volume"],
                name="Volume",
                marker_color="#2E86AB",
            )
        ]
    )
    figure.update_layout(
        title=f"{ticker} Trading Volume",
        xaxis_title="Date",
        yaxis_title="Volume",
        template="plotly_white",
    )
    return figure


def create_forecast_chart(
    historical_data: pd.DataFrame,
    forecast_data: pd.DataFrame,
    ticker: str,
) -> go.Figure:
    """Create a line chart that combines historical and forecast prices."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=historical_data["Date"],
            y=historical_data["Close"],
            mode="lines",
            name="Historical Close",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=forecast_data["Date"],
            y=forecast_data["Forecast"],
            mode="lines+markers",
            name="Forecast",
            line={"dash": "dash", "color": "#F18F01"},
        )
    )
    figure.update_layout(
        title=f"{ticker} Forecast",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
    )
    return figure
