"""Feature engineering helpers for stock forecasting."""

import pandas as pd


def add_technical_features(data: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Create simple technical indicators from historical price data."""
    featured = data.copy()

    featured["Daily_Return"] = featured["Close"].pct_change()
    featured["MA_5"] = featured["Close"].rolling(window=5).mean()
    featured["MA_10"] = featured["Close"].rolling(window=10).mean()
    featured["MA_20"] = featured["Close"].rolling(window=20).mean()
    featured["Volatility_10"] = featured["Daily_Return"].rolling(window=10).std()
    featured["High_Low_Range"] = featured["High"] - featured["Low"]
    featured["Open_Close_Range"] = featured["Open"] - featured["Close"]

    if include_target:
        featured["Target"] = featured["Close"].shift(-1)

    return featured.dropna().copy()


def prepare_features(data: pd.DataFrame) -> dict:
    """Return X, y, processed data, and feature names for model training."""
    featured = add_technical_features(data, include_target=True)
    feature_columns = [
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

    if len(featured) < 50:
        raise ValueError(
            "Not enough historical data after feature engineering. "
            "Try a wider date range."
        )

    return {
        "X": featured[feature_columns],
        "y": featured["Target"],
        "feature_columns": feature_columns,
        "processed_df": featured,
    }


def prepare_model_data(data: pd.DataFrame) -> dict:
    """Return features, target, and feature names for model training."""
    prepared = prepare_features(data)
    return {
        "features": prepared["X"],
        "target": prepared["y"],
        "feature_columns": prepared["feature_columns"],
        "featured_data": prepared["processed_df"],
    }
