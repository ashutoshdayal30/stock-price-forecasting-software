# Stock Price Forecasting Software

This is a Streamlit dashboard for looking up stock history, training a few
basic regression models, and making a simple forward price forecast. It is meant
to be easy to run locally and easy to read if you are learning how a small
machine learning app is put together.

The app pulls historical prices with `yfinance`, builds a set of Pandas-based
features, trains three scikit-learn models, and displays the results with
Plotly charts.

## Features

- Download historical stock data from Yahoo Finance
- Build simple price, volume, return, moving average, and volatility features
- Train Linear Regression, Random Forest, and Gradient Boosting models
- Compare models with MAE, RMSE, and R2
- Pick the lowest-RMSE model by default
- Forecast future business-day closing prices
- View price history, volume, model metrics, and forecasts in an interactive dashboard

## Tech Stack

- Python
- Pandas
- NumPy
- scikit-learn
- Plotly
- Streamlit
- yfinance

## Folder Structure

```text
stock-price-forecasting-software/
  app.py
  requirements.txt
  README.md
  LICENSE
  .gitignore
  .streamlit/
    config.toml
  src/
    __init__.py
    data_loader.py
    features.py
    models.py
    forecasting.py
    visualization.py
    utils.py
  tests/
    test_features.py
    test_forecasting.py
    test_models.py
  data/
    .gitkeep
```

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Run the tests:

```bash
python3 -m pytest
```

## Example Tickers

You can try tickers like:

```text
AAPL, MSFT, TSLA, NVDA, AMZN, GOOGL, META
```

## How It Works

1. `yfinance` downloads historical open, high, low, close, and volume data.
2. Pandas creates features such as daily return, moving averages, volatility,
   and price ranges.
3. The next business-day closing price becomes the prediction target.
4. The app trains Linear Regression, Random Forest, and Gradient Boosting models.
5. Each model is scored with MAE, RMSE, and R2.
6. The model with the lowest RMSE is selected when you choose the default option.
7. The selected model forecasts the next set of business-day closing prices.
8. Streamlit and Plotly show the charts and model comparison table.

## Limitations

Stock prices are noisy and hard to predict. This project only uses historical
price data and a few simple technical features, so the forecasts should be
treated as learning examples, not trading signals.

## Disclaimer

This project is for educational purposes only and should not be used as
financial advice.

## Future Improvements

- Add an LSTM or another deep learning model
- Add sentiment analysis from financial news
- Add portfolio comparison
- Add model saving and loading
- Deploy on Streamlit Cloud
