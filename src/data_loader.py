"""Download and validate stock price data."""

from datetime import date

import pandas as pd
import yfinance as yf


def load_stock_data(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    """Fetch historical stock data from Yahoo Finance."""
    try:
        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
        )
    except Exception as exc:
        raise ValueError(f"Could not download data for {ticker}: {exc}") from exc

    if data.empty:
        raise ValueError(
            f"No data was found for ticker '{ticker}'. Check the ticker and date range."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = {"Open", "High", "Low", "Close", "Volume"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Downloaded data is missing columns: {sorted(missing_columns)}")

    data = data.reset_index()
    data["Date"] = pd.to_datetime(data["Date"])
    return data.dropna().copy()
