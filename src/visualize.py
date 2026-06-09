"""
visualize.py
------------
All plotting helpers for the Stock Price Predictor project.
Every function returns a matplotlib Figure so callers can either show it
(plt.show()) or save it (fig.savefig(...)).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f1117",
    "axes.facecolor":    "#1a1d2e",
    "axes.edgecolor":    "#3a3d5c",
    "axes.labelcolor":   "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "text.color":        "#c9d1d9",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
})

ACCENT   = "#58a6ff"
POSITIVE = "#3fb950"
NEGATIVE = "#f85149"
PALETTE  = [ACCENT, POSITIVE, "#d2a8ff", "#ffa657", "#ff7b72", "#79c0ff"]


# ──────────────────────────────────────────────────────────────────────────────

def plot_price_history(df: pd.DataFrame, ticker: str = "Stock") -> plt.Figure:
    """Closing price + 20-day & 50-day moving averages."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(df.index, df["Close"], color=ACCENT,    lw=1.4, label="Close")
    if "MA_20" in df.columns:
        ax.plot(df.index, df["MA_20"], color=POSITIVE, lw=1,   label="MA 20", alpha=0.8)
    if "MA_50" in df.columns:
        ax.plot(df.index, df["MA_50"], color="#ffa657", lw=1,   label="MA 50", alpha=0.8)

    ax.set_title(f"{ticker} – Price History", pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(framealpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    fig.tight_layout()
    return fig


def plot_predictions(
    dates: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    ticker: str = "Stock",
) -> plt.Figure:
    """Overlay actual vs. predicted prices on a single axis."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(dates, y_true, color=ACCENT,    lw=1.4, label="Actual")
    ax.plot(dates, y_pred, color=POSITIVE,  lw=1.2, label=f"Predicted ({model_name})",
            linestyle="--", alpha=0.9)

    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    ax.set_title(
        f"{ticker} – Actual vs Predicted  |  MAE ${mae:.2f}  R² {r2:.4f}",
        pad=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(framealpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30)
    fig.tight_layout()
    return fig


def plot_model_comparison(results: dict[str, dict[str, float]]) -> plt.Figure:
    """Bar chart comparing MAE / RMSE / R² across models."""
    models   = list(results.keys())
    metrics  = ["MAE", "RMSE", "R2", "MAPE"]
    n_models = len(models)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    for ax, metric in zip(axes, metrics):
        values = [results[m].get(metric, 0) for m in models]
        bars   = ax.bar(models, values,
                        color=PALETTE[:n_models],
                        edgecolor="#0f1117", linewidth=0.5)
        # Annotate bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8, color="#c9d1d9",
            )
        ax.set_title(metric, pad=8)
        ax.set_xlabel("")
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.4)

    fig.suptitle("Model Comparison", fontsize=15, y=1.02, color="#c9d1d9")
    fig.tight_layout()
    return fig


def plot_feature_importance(
    importance_series: pd.Series,
    top_n: int = 15,
    model_name: str = "Model",
) -> plt.Figure:
    """Horizontal bar chart for the top-N most important features."""
    data = importance_series.nlargest(top_n)

    fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.4)))

    colors = [ACCENT if v >= data.median() else "#3a3d5c" for v in data.values]
    ax.barh(data.index[::-1], data.values[::-1],
            color=colors[::-1], edgecolor="#0f1117", linewidth=0.4)
    ax.set_title(f"{model_name} – Top {top_n} Feature Importances", pad=10)
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> plt.Figure:
    """Residual distribution and scatter."""
    residuals = y_true - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter: predicted vs. actual
    ax1.scatter(y_pred, y_true, alpha=0.4, s=12, color=ACCENT, edgecolors="none")
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    ax1.plot([mn, mx], [mn, mx], color=POSITIVE, lw=1.5, linestyle="--", label="Perfect fit")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")
    ax1.set_title("Predicted vs Actual")
    ax1.legend(framealpha=0.2)

    # Histogram of residuals
    ax2.hist(residuals, bins=50, color=ACCENT, edgecolor="#0f1117", alpha=0.8)
    ax2.axvline(0, color=POSITIVE, lw=1.5, linestyle="--")
    ax2.set_xlabel("Residual (Actual – Predicted)")
    ax2.set_ylabel("Frequency")
    ax2.set_title(f"Residual Distribution  (σ={residuals.std():.2f})")

    fig.suptitle(f"{model_name} – Residual Analysis", fontsize=14, y=1.02, color="#c9d1d9")
    fig.tight_layout()
    return fig


def plot_technical_indicators(df: pd.DataFrame, ticker: str = "Stock") -> plt.Figure:
    """Four-panel overview: price+BBands, volume, RSI, MACD."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    ax1, ax2, ax3, ax4 = axes

    # ── Price + Bollinger Bands ───────────────────────────────────────────────
    ax1.plot(df.index, df["Close"],    color=ACCENT,    lw=1.4, label="Close")
    if "BB_Upper" in df.columns:
        ax1.plot(df.index, df["BB_Upper"], color="#8b949e", lw=0.8, label="BB Upper", alpha=0.7)
        ax1.plot(df.index, df["BB_Lower"], color="#8b949e", lw=0.8, label="BB Lower", alpha=0.7)
        ax1.fill_between(df.index, df["BB_Lower"], df["BB_Upper"],
                         alpha=0.08, color=ACCENT)
    ax1.set_title(f"{ticker} – Technical Overview", pad=10)
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left", framealpha=0.2, fontsize=8)

    # ── Volume ────────────────────────────────────────────────────────────────
    colors_v = [POSITIVE if c >= o else NEGATIVE
                for c, o in zip(df["Close"], df["Open"])]
    ax2.bar(df.index, df["Volume"], color=colors_v, alpha=0.7, width=0.8)
    ax2.set_ylabel("Volume")

    # ── RSI ───────────────────────────────────────────────────────────────────
    if "RSI" in df.columns:
        ax3.plot(df.index, df["RSI"], color="#d2a8ff", lw=1)
        ax3.axhline(70, color=NEGATIVE, lw=0.8, linestyle="--", alpha=0.7, label="OB 70")
        ax3.axhline(30, color=POSITIVE, lw=0.8, linestyle="--", alpha=0.7, label="OS 30")
        ax3.fill_between(df.index, 70, df["RSI"].clip(lower=70),
                         alpha=0.15, color=NEGATIVE)
        ax3.fill_between(df.index, df["RSI"].clip(upper=30), 30,
                         alpha=0.15, color=POSITIVE)
        ax3.set_ylim(0, 100)
        ax3.set_ylabel("RSI")
        ax3.legend(loc="upper left", framealpha=0.2, fontsize=8)

    # ── MACD ──────────────────────────────────────────────────────────────────
    if "MACD" in df.columns and "MACD_Signal" in df.columns:
        hist   = df["MACD"] - df["MACD_Signal"]
        colors_m = [POSITIVE if v >= 0 else NEGATIVE for v in hist]
        ax4.bar(df.index, hist, color=colors_m, alpha=0.6, width=0.8)
        ax4.plot(df.index, df["MACD"],        color=ACCENT,    lw=1.1, label="MACD")
        ax4.plot(df.index, df["MACD_Signal"], color=POSITIVE,  lw=1.0, label="Signal", alpha=0.9)
        ax4.axhline(0, color="#3a3d5c", lw=0.8)
        ax4.set_ylabel("MACD")
        ax4.legend(loc="upper left", framealpha=0.2, fontsize=8)

    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Correlation matrix of all numeric columns."""
    num_df = df.select_dtypes(include=[np.number]).dropna()

    fig, ax = plt.subplots(figsize=(14, 11))
    corr = num_df.corr()

    mask  = np.triu(np.ones_like(corr, dtype=bool))
    cmap  = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap,
        vmax=1, vmin=-1, center=0,
        square=True, linewidths=0.3,
        annot=True, fmt=".1f", annot_kws={"size": 7},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", pad=12)
    fig.tight_layout()
    return fig
