"""Forecast future stock prices from a trained regression model."""

import pandas as pd

from src.features import add_technical_features


def _next_business_day(last_date: pd.Timestamp) -> pd.Timestamp:
    """Return the next weekday after the given date."""
    next_day = last_date + pd.Timedelta(days=1)
    while next_day.weekday() >= 5:
        next_day += pd.Timedelta(days=1)
    return next_day


def forecast_future_prices(
    historical_data: pd.DataFrame,
    trained_model,
    forecast_days: int,
) -> pd.DataFrame:
    """Predict future closing prices one business day at a time."""
    future_data = historical_data.copy()
    forecasts = []

    for _ in range(forecast_days):
        featured = add_technical_features(future_data, include_target=False)
        latest_features = featured[
            [
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "Daily_Return",
                "MA_5",
                "MA_10",
                "MA_20",
                "Volatility_10",
                "High_Low_Range",
                "Open_Close_Range",
            ]
        ].tail(1)

        predicted_close = float(trained_model.predict(latest_features)[0])
        last_row = future_data.iloc[-1]
        next_date = _next_business_day(pd.to_datetime(last_row["Date"]))

        forecasts.append({"Date": next_date, "Forecast": predicted_close})

        synthetic_row = {
            "Date": next_date,
            "Open": last_row["Close"],
            "High": max(last_row["Close"], predicted_close),
            "Low": min(last_row["Close"], predicted_close),
            "Close": predicted_close,
            "Volume": future_data["Volume"].tail(20).mean(),
        }
        future_data = pd.concat(
            [future_data, pd.DataFrame([synthetic_row])],
            ignore_index=True,
        )

    return pd.DataFrame(forecasts)


def forecast_future(
    historical_data: pd.DataFrame,
    trained_model,
    forecast_days: int,
) -> pd.DataFrame:
    """Beginner-friendly wrapper for future stock price forecasts."""
    return forecast_future_prices(historical_data, trained_model, forecast_days)
