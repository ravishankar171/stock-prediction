"""
data_loader.py
--------------
Handles stock data fetching (via yfinance) and feature engineering.
Falls back to local CSV if the network is unavailable.
"""

import os
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Data fetching
# ──────────────────────────────────────────────────────────────────────────────

def fetch_stock_data(
    ticker: str,
    start: str = "2019-01-01",
    end: str | None = None,
    cache_dir: str = "data",
) -> pd.DataFrame:
    """
    Download OHLCV data for *ticker* between *start* and *end* (today if None).

    Saves the result to  <cache_dir>/<ticker>.csv  so subsequent calls are fast
    even without internet access.

    Parameters
    ----------
    ticker    : Stock symbol, e.g. "AAPL"
    start     : ISO date string  "YYYY-MM-DD"
    end       : ISO date string  "YYYY-MM-DD" (defaults to today)
    cache_dir : Directory to cache/load CSV files

    Returns
    -------
    pd.DataFrame with columns [Open, High, Low, Close, Volume]
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{ticker}.csv")

    # ── Try yfinance first ────────────────────────────────────────────────────
    try:
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

        if df.empty:
            raise ValueError("Empty response from yfinance")

        # Flatten multi-level columns that newer yfinance versions produce
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index.name = "Date"
        df.to_csv(cache_path)
        print(f"[data_loader] Downloaded {len(df)} rows for {ticker}")
        return df

    except Exception as exc:
        print(f"[data_loader] yfinance failed ({exc}). Trying local cache …")

    # ── Fall back to cached CSV ───────────────────────────────────────────────
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
        print(f"[data_loader] Loaded {len(df)} rows from cache: {cache_path}")
        return df

    # ── Last resort: sample data shipped with the repo ───────────────────────
    sample_path = os.path.join(cache_dir, "sample_AAPL.csv")
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path, index_col="Date", parse_dates=True)
        print(f"[data_loader] Using bundled sample data ({sample_path})")
        return df

    raise FileNotFoundError(
        f"No data available for '{ticker}'. "
        "Ensure yfinance is reachable or place a CSV at "
        f"'{cache_path}'."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────────────────────────────────────

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Augment a raw OHLCV DataFrame with technical indicators commonly used
    as ML features for stock-price prediction.

    Added columns
    -------------
    MA_5, MA_20, MA_50       – Simple moving averages (5 / 20 / 50 days)
    EMA_12, EMA_26           – Exponential moving averages
    MACD, MACD_Signal        – MACD line and its 9-day EMA
    RSI                      – 14-day Relative Strength Index
    BB_Upper, BB_Lower       – Bollinger Bands (20-day, ±2 σ)
    ATR                      – Average True Range (14-day)
    OBV                      – On-Balance Volume
    Daily_Return             – Percentage daily return
    Volatility_20            – 20-day rolling std of daily returns
    """
    df = df.copy()

    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    # ── Moving averages ───────────────────────────────────────────────────────
    for window in (5, 20, 50):
        df[f"MA_{window}"] = close.rolling(window).mean()

    df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    # ── MACD ──────────────────────────────────────────────────────────────────
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # ── RSI ───────────────────────────────────────────────────────────────────
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    ma20        = close.rolling(20).mean()
    std20       = close.rolling(20).std()
    df["BB_Upper"] = ma20 + 2 * std20
    df["BB_Lower"] = ma20 - 2 * std20

    # ── Average True Range ────────────────────────────────────────────────────
    prev_close   = close.shift(1)
    true_range   = pd.concat(
        [high - low,
         (high - prev_close).abs(),
         (low  - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR"] = true_range.rolling(14).mean()

    # ── On-Balance Volume ─────────────────────────────────────────────────────
    direction    = np.sign(close.diff()).fillna(0)
    df["OBV"]    = (direction * vol).cumsum()

    # ── Return & volatility ───────────────────────────────────────────────────
    df["Daily_Return"]  = close.pct_change()
    df["Volatility_20"] = df["Daily_Return"].rolling(20).std()

    df.dropna(inplace=True)
    return df


def prepare_features(
    df: pd.DataFrame,
    target_col: str = "Close",
    horizon: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the feature matrix X and target vector y.

    The target is the *next-day* (or next *horizon*-day) closing price.

    Parameters
    ----------
    df         : DataFrame produced by add_technical_indicators()
    target_col : Column to predict
    horizon    : Number of trading days ahead to predict

    Returns
    -------
    X : pd.DataFrame – feature matrix (all rows for which features are valid)
    y : pd.Series    – target prices shifted by *horizon* days
    """
    feature_cols = [
        "Open", "High", "Low", "Close", "Volume",
        "MA_5", "MA_20", "MA_50",
        "EMA_12", "EMA_26",
        "MACD", "MACD_Signal",
        "RSI",
        "BB_Upper", "BB_Lower",
        "ATR", "OBV",
        "Daily_Return", "Volatility_20",
    ]

    y = df[target_col].shift(-horizon)
    X = df[feature_cols]

    # Drop rows where target is NaN (last *horizon* rows)
    mask = y.notna()
    return X[mask], y[mask]
