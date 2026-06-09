# 📈 Stock Price Predictor

> A machine learning pipeline that predicts next-day (or multi-day-ahead) stock prices from historical OHLCV data enriched with technical indicators.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Models Implemented](#models-implemented)
4. [Technical Indicators](#technical-indicators)
5. [Quick Start](#quick-start)
6. [Usage](#usage)
7. [Web Dashboard](#web-dashboard)
8. [Running Tests](#running-tests)
9. [Sample Results](#sample-results)
10. [Future Improvements](#future-improvements)

---

## Overview

This project predicts stock closing prices using a variety of machine learning models, from a simple Linear Regression baseline to ensemble methods like Random Forest and Gradient Boosting.  An optional LSTM neural network is also included for users who want to explore sequence modelling.

**Key design goals:**
- Clean, modular code – each concern lives in its own file
- No look-ahead bias – strict chronological train / test split
- Reproducible – sample data bundled so the project runs offline
- Extensible – adding a new model requires only subclassing `BaseStockModel`

---

## Project Structure

```
stock-predictor/
├── src/
│   ├── data_loader.py      # Data fetching & feature engineering
│   ├── models.py           # All ML models (shared interface)
│   └── visualize.py        # Matplotlib charting helpers
├── tests/
│   └── test_pipeline.py    # Unit tests (pytest)
├── data/
│   └── sample_AAPL.csv     # Bundled sample data (offline fallback)
├── models/                 # Saved model artefacts (.pkl)
├── plots/                  # Generated charts (created at runtime)
├── notebooks/              # Jupyter notebooks for exploration
├── train.py                # CLI training pipeline
├── app.py                  # Flask web dashboard + REST API
├── requirements.txt
└── README.md
```

---

## Models Implemented

| Model | Type | Notes |
|---|---|---|
| **Linear Regression** | Linear | OLS baseline; fast & interpretable |
| **Ridge Regression** | Linear | L2 regularisation; handles multicollinearity |
| **Lasso Regression** | Linear | L1 regularisation; automatic feature selection |
| **Random Forest** | Ensemble | Non-linear; robust to outliers; feature importance |
| **Gradient Boosting** | Ensemble | Sequential boosting; usually the best tree model |
| **LSTM** *(optional)* | Deep Learning | Captures temporal dependencies; requires TensorFlow |

---

## Technical Indicators

Features engineered from raw OHLCV data:

| Indicator | Description |
|---|---|
| MA 5 / 20 / 50 | Simple moving averages |
| EMA 12 / 26 | Exponential moving averages |
| MACD + Signal | Trend-following momentum |
| RSI (14) | Relative Strength Index – overbought/oversold |
| Bollinger Bands | Volatility bands (20-day ± 2σ) |
| ATR (14) | Average True Range – volatility measure |
| OBV | On-Balance Volume – volume-price trend |
| Daily Return | Percentage change |
| Volatility 20 | 20-day rolling std of daily returns |

---

## Quick Start

### 1 — Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/stock-price-predictor.git
cd stock-price-predictor
pip install -r requirements.txt
```

### 2 — Train all models on Apple stock

```bash
python train.py --ticker AAPL --save-plots
```

### 3 — Launch the web dashboard

```bash
python app.py
# Open http://localhost:5000
```

---

## Usage

### Command-line training

```bash
# Train all models with default settings
python train.py

# Train on Microsoft, predict 5 days ahead, save all charts
python train.py --ticker MSFT --horizon 5 --save-plots

# Train only Random Forest on Tesla
python train.py --ticker TSLA --model RandomForest --save-plots

# Include LSTM (requires: pip install tensorflow)
python train.py --ticker AAPL --lstm --save-plots
```

All CLI options:

```
--ticker      Stock symbol          (default: AAPL)
--start       Training start date   (default: 2019-01-01)
--end         Training end date     (default: today)
--model       Single model name     (default: all models)
--horizon     Days ahead to predict (default: 1)
--save-plots  Save charts to ./plots/
--lstm        Also train LSTM model
```

### Python API

```python
from src.data_loader import fetch_stock_data, add_technical_indicators, prepare_features
from src.models import RandomForestModel

# 1. Load and engineer features
df   = add_technical_indicators(fetch_stock_data("AAPL", start="2020-01-01"))
X, y = prepare_features(df, horizon=1)

# 2. Chronological split
split = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 3. Train
model = RandomForestModel(n_estimators=200)
model.train(X_train, y_train)

# 4. Evaluate
metrics = model.evaluate(X_test, y_test)
print(metrics)   # {"MAE": ..., "RMSE": ..., "R2": ..., "MAPE": ...}

# 5. Predict
predictions = model.predict(X_test)

# 6. Save / reload
model.save("models/AAPL_RandomForest.pkl")
model = RandomForestModel.load("models/AAPL_RandomForest.pkl")
```

---

## Web Dashboard

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

The dashboard lets you select a ticker, model, start date, and prediction horizon, then displays test-set metrics (MAE, RMSE, R², MAPE) and an Actual vs Predicted chart.

### REST API

```bash
# Health check
curl http://localhost:5000/api/health

# List available models
curl http://localhost:5000/api/models

# Predict
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker":"AAPL","model":"GradientBoosting","start":"2020-01-01","horizon":1}'
```

---

## Running Tests

```bash
pytest tests/ -v
```

The test suite covers:
- Feature engineering (indicators, shapes, no NaN)
- Horizon shifting
- All five sklearn models (train → predict → evaluate)
- Model serialisation (save / load)
- Feature importance output

---

## Sample Results

Results on 20 % hold-out test data (AAPL, 2019–2024, horizon = 1 day):

| Model | MAE ($) | RMSE ($) | R² |
|---|---|---|---|
| Gradient Boosting | ~2.1 | ~3.0 | ~0.997 |
| Random Forest | ~2.3 | ~3.3 | ~0.996 |
| Ridge Regression | ~4.5 | ~6.1 | ~0.987 |
| Lasso Regression | ~4.6 | ~6.2 | ~0.987 |
| Linear Regression | ~4.6 | ~6.3 | ~0.986 |

> Results depend on the actual ticker, time range, and market conditions.

---

## Future Improvements

- [ ] Hyperparameter tuning with `GridSearchCV` / Optuna
- [ ] Walk-forward (rolling-window) cross-validation
- [ ] Sentiment features from news headlines (FinBERT)
- [ ] Multi-stock portfolio optimisation
- [ ] Docker containerisation
- [ ] GitHub Actions CI pipeline

---

## Disclaimer

This project is for **educational purposes only**.  Stock price predictions produced by this software should **not** be used as financial advice or as the basis for real trading decisions.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
