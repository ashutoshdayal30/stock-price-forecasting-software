"""Train and evaluate scikit-learn regression models."""

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_models(model_data: dict) -> dict:
    """Train regression models and return fitted models with comparison metrics."""
    X = model_data.get("X", model_data.get("features"))
    y = model_data.get("y", model_data.get("target"))

    if X is None or y is None:
        raise ValueError("model_data must include X/y or features/target values.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=False,
    )

    models = {
        "Linear Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }

    trained_models = {}
    metric_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mse = mean_squared_error(y_test, predictions)
        trained_models[name] = model
        metric_rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": mse**0.5,
                "R2": r2_score(y_test, predictions),
            }
        )

    metrics_table = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    best_model_name = metrics_table.loc[0, "Model"]

    return {
        "models": trained_models,
        "metrics_table": metrics_table,
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
    }


def train_regression_models(model_data: dict) -> dict:
    """Backward-compatible wrapper for the Streamlit dashboard."""
    return train_models(model_data)
