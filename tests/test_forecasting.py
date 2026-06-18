"""Tests for future price forecasting."""

import pandas as pd

from src.features import prepare_features
from src.forecasting import forecast_future
from src.models import train_models


def make_sample_stock_data(rows: int = 90) -> pd.DataFrame:
    """Create sample business-day stock data for forecasting tests."""
    dates = pd.bdate_range("2024-01-01", periods=rows)
    close_prices = [100 + (index * 0.3) for index in range(rows)]

    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [price - 0.15 for price in close_prices],
            "High": [price + 0.90 for price in close_prices],
            "Low": [price - 0.90 for price in close_prices],
            "Close": close_prices,
            "Volume": [1_000_000 + (index * 900) for index in range(rows)],
        }
    )


def test_forecast_future_returns_business_days_and_prices():
    """forecast_future should return future weekdays and forecasted close prices."""
    historical_data = make_sample_stock_data()
    model_data = prepare_features(historical_data)
    model_results = train_models(model_data)

    forecast = forecast_future(
        historical_data=historical_data,
        trained_model=model_results["best_model"],
        forecast_days=5,
    )

    assert list(forecast.columns) == ["Date", "Forecast"]
    assert len(forecast) == 5
    assert forecast["Date"].dt.weekday.max() < 5
    assert forecast["Date"].min() > historical_data["Date"].max()
    assert forecast["Forecast"].notna().all()
