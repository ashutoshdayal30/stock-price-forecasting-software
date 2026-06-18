"""Streamlit dashboard for stock analysis and forecasting."""

from datetime import date

import streamlit as st

from src.data_loader import load_stock_data
from src.features import prepare_model_data
from src.forecasting import forecast_future_prices
from src.models import train_regression_models
from src.utils import format_currency, validate_ticker
from src.visualization import (
    create_forecast_chart,
    create_price_chart,
    create_volume_chart,
)


st.set_page_config(
    page_title="Stock Price Forecasting Software",
    layout="wide",
)

st.markdown(
    """
    <style>
    button[kind="header"][data-testid="stBaseButton-header"] {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_cached_stock_data(ticker: str, start_date: date, end_date: date):
    """Download stock data once per ticker/date range."""
    return load_stock_data(ticker, start_date, end_date)


@st.cache_resource(show_spinner=False)
def get_cached_model_results(features, target):
    """Train models once per feature/target set."""
    return train_regression_models({"features": features, "target": target})


def main() -> None:
    """Run the Streamlit dashboard."""
    st.title("Stock Price Forecasting Software")
    st.caption(
        "Analyze historical prices, train beginner-friendly regression models, "
        "and forecast future closing prices."
    )

    with st.sidebar:
        st.header("Dashboard Settings")
        ticker = st.text_input("Stock ticker", value="AAPL").upper().strip()
        start_date = st.date_input("Start date", value=date(2020, 1, 1))
        end_date = st.date_input("End date", value=date.today())
        forecast_days = st.slider("Forecast days", min_value=7, max_value=90, value=30)
        model_name = st.selectbox(
            "Forecasting model",
            options=[
                "Best Model (Lowest RMSE)",
                "Random Forest",
                "Gradient Boosting",
                "Linear Regression",
            ],
            index=0,
        )
        run_button = st.button("Run Forecast", type="primary", width="stretch")

    if not run_button:
        st.info("Choose a stock ticker and click **Run Forecast** to begin.")
        return

    if not validate_ticker(ticker):
        st.error("Please enter a valid ticker symbol, such as AAPL, MSFT, or TSLA.")
        return

    if start_date >= end_date:
        st.error("Start date must be earlier than end date.")
        return

    with st.spinner(f"Downloading {ticker} data and training models..."):
        try:
            stock_data = get_cached_stock_data(ticker, start_date, end_date)
            model_data = prepare_model_data(stock_data)
            results = get_cached_model_results(
                model_data["features"],
                model_data["target"],
            )
            selected_model_name = (
                results["best_model_name"]
                if model_name == "Best Model (Lowest RMSE)"
                else model_name
            )
            forecast = forecast_future_prices(
                historical_data=stock_data,
                trained_model=results["models"][selected_model_name],
                forecast_days=forecast_days,
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            return

    latest_close = stock_data["Close"].iloc[-1]
    forecast_close = forecast["Forecast"].iloc[-1]
    change = forecast_close - latest_close
    percent_change = (change / latest_close) * 100

    metric_cols = st.columns(4)
    metric_cols[0].metric("Latest close", format_currency(latest_close))
    metric_cols[1].metric("Forecast close", format_currency(forecast_close))
    metric_cols[2].metric("Forecast change", format_currency(change), f"{percent_change:.2f}%")
    metric_cols[3].metric("Rows analyzed", f"{len(stock_data):,}")

    st.subheader(f"{ticker} Historical Price")
    st.plotly_chart(create_price_chart(stock_data, ticker), width="stretch")

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.subheader("Trading Volume")
        st.plotly_chart(create_volume_chart(stock_data, ticker), width="stretch")

    with chart_cols[1]:
        st.subheader("Model Performance")
        st.caption(f"Best model by RMSE: {results['best_model_name']}")
        performance_table = results["metrics_table"].copy()
        performance_table[["MAE", "RMSE"]] = performance_table[["MAE", "RMSE"]].round(2)
        performance_table["R2"] = performance_table["R2"].round(3)
        st.dataframe(performance_table, width="stretch", hide_index=True)

    st.subheader(f"{forecast_days}-Day Forecast")
    st.plotly_chart(
        create_forecast_chart(stock_data, forecast, ticker),
        width="stretch",
    )

    with st.expander("View forecast data"):
        st.dataframe(forecast, width="stretch", hide_index=True)

    st.warning(
        "This project is for education only. Stock prices are difficult to predict, "
        "and this dashboard should not be used as financial advice."
    )


if __name__ == "__main__":
    main()
