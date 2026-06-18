"""Tests for feature engineering."""

import pandas as pd

from src.features import prepare_features


def make_sample_stock_data(rows: int = 80) -> pd.DataFrame:
    """Create simple stock-like data for tests without using the internet."""
    dates = pd.bdate_range("2024-01-01", periods=rows)
    close_prices = [100 + (index * 0.5) for index in range(rows)]

    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [price - 0.25 for price in close_prices],
            "High": [price + 1.00 for price in close_prices],
            "Low": [price - 1.00 for price in close_prices],
            "Close": close_prices,
            "Volume": [1_000_000 + (index * 1_000) for index in range(rows)],
        }
    )


def test_prepare_features_returns_expected_outputs():
    """prepare_features should return X, y, processed_df, and feature columns."""
    result = prepare_features(make_sample_stock_data())

    assert set(result.keys()) == {"X", "y", "processed_df", "feature_columns"}
    assert list(result["X"].columns) == result["feature_columns"]
    assert len(result["X"]) == len(result["y"]) == len(result["processed_df"])
    assert "Target" in result["processed_df"].columns
    assert result["X"].isna().sum().sum() == 0
    assert result["y"].isna().sum() == 0
