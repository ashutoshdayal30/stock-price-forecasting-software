"""Tests for model training."""

import pandas as pd

from src.features import prepare_features
from src.models import train_models


def make_sample_stock_data(rows: int = 90) -> pd.DataFrame:
    """Create simple stock-like data for model tests."""
    dates = pd.bdate_range("2024-01-01", periods=rows)
    close_prices = [100 + (index * 0.4) for index in range(rows)]

    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [price - 0.20 for price in close_prices],
            "High": [price + 1.10 for price in close_prices],
            "Low": [price - 1.10 for price in close_prices],
            "Close": close_prices,
            "Volume": [1_000_000 + (index * 1_200) for index in range(rows)],
        }
    )


def test_train_models_trains_all_models_and_returns_metrics():
    """train_models should train three regressors and compare them with metrics."""
    model_data = prepare_features(make_sample_stock_data())
    result = train_models(model_data)

    expected_models = {"Linear Regression", "Random Forest", "Gradient Boosting"}
    metrics_table = result["metrics_table"]

    assert set(result["models"].keys()) == expected_models
    assert result["best_model_name"] in expected_models
    assert result["best_model"] is result["models"][result["best_model_name"]]
    assert set(metrics_table["Model"]) == expected_models
    assert {"MAE", "RMSE", "R2"}.issubset(metrics_table.columns)
    assert len(metrics_table) == 3
    assert metrics_table[["MAE", "RMSE", "R2"]].isna().sum().sum() == 0
