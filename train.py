"""
train.py
--------
End-to-end training pipeline.

Usage
-----
# Train all models on AAPL from 2019 to today
python train.py --ticker AAPL --start 2019-01-01

# Train only Random Forest, predict 5 days ahead, save charts
python train.py --ticker MSFT --model RandomForest --horizon 5 --save-plots
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

# ── Make sure src/ is importable when running from the repo root ──────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import fetch_stock_data, add_technical_indicators, prepare_features
from models import get_all_models, LSTMModel
from visualize import (
    plot_price_history,
    plot_predictions,
    plot_model_comparison,
    plot_feature_importance,
    plot_residuals,
    plot_technical_indicators,
    plot_correlation_heatmap,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def time_series_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Chronological train/test split – no shuffling, to avoid look-ahead bias.
    """
    split_idx = int(len(X) * (1 - test_ratio))
    return (
        X.iloc[:split_idx],
        X.iloc[split_idx:],
        y.iloc[:split_idx],
        y.iloc[split_idx:],
    )


def print_metrics_table(results: dict[str, dict[str, float]]) -> None:
    header = f"{'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'MAPE':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for model_name, m in sorted(results.items(), key=lambda kv: kv[1]["MAE"]):
        print(
            f"{model_name:<25} "
            f"{m['MAE']:>8.3f} "
            f"{m['RMSE']:>8.3f} "
            f"{m['R2']:>8.4f} "
            f"{m['MAPE']:>7.2f}%"
        )
    print("=" * len(header) + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run(
    ticker: str,
    start: str,
    end: str | None,
    model_filter: str | None,
    horizon: int,
    save_plots: bool,
    use_lstm: bool,
) -> dict[str, dict[str, float]]:

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Stock Price Predictor  |  {ticker}  |  horizon={horizon}d")
    print(f"{'='*60}")

    df_raw  = fetch_stock_data(ticker, start=start, end=end)
    df      = add_technical_indicators(df_raw)
    X, y    = prepare_features(df, horizon=horizon)

    print(f"[pipeline] Dataset: {len(X)} samples × {X.shape[1]} features")

    X_train, X_test, y_train, y_test = time_series_split(X, y)
    print(f"[pipeline] Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── 2. Select models ──────────────────────────────────────────────────────
    all_models = get_all_models()
    if use_lstm:
        all_models["LSTM"] = LSTMModel()

    if model_filter:
        if model_filter not in all_models:
            print(f"[pipeline] Unknown model '{model_filter}'. "
                  f"Available: {list(all_models.keys())}")
            sys.exit(1)
        all_models = {model_filter: all_models[model_filter]}

    # ── 3. Train + evaluate ───────────────────────────────────────────────────
    results:      dict[str, dict[str, float]] = {}
    predictions:  dict[str, np.ndarray]       = {}
    trained_models = {}

    for name, model in all_models.items():
        print(f"\n[{name}] Training …")
        try:
            model.train(X_train, y_train)
            metrics = model.evaluate(X_test, y_test)
            results[name]     = metrics
            predictions[name] = model.predict(X_test)
            trained_models[name] = model

            print(
                f"[{name}] "
                f"MAE={metrics['MAE']:.3f}  "
                f"RMSE={metrics['RMSE']:.3f}  "
                f"R²={metrics['R2']:.4f}  "
                f"MAPE={metrics['MAPE']:.2f}%"
            )

            # Save model
            model.save(os.path.join("models", f"{ticker}_{name}.pkl"))

        except Exception as exc:
            print(f"[{name}] FAILED: {exc}")

    print_metrics_table(results)

    # ── 4. Best model summary ─────────────────────────────────────────────────
    if results:
        best = min(results, key=lambda k: results[k]["MAE"])
        print(f"🏆  Best model by MAE: {best}  (MAE={results[best]['MAE']:.3f})\n")

    # ── 5. Plots ──────────────────────────────────────────────────────────────
    if save_plots:
        os.makedirs("plots", exist_ok=True)
        test_dates = X_test.index
        y_test_arr = np.array(y_test)

        # Price history
        fig = plot_price_history(df, ticker)
        fig.savefig(f"plots/{ticker}_price_history.png", dpi=150, bbox_inches="tight")
        print("[plots] Saved price_history")

        # Technical indicator overview
        fig = plot_technical_indicators(df, ticker)
        fig.savefig(f"plots/{ticker}_technical.png", dpi=150, bbox_inches="tight")
        print("[plots] Saved technical indicators")

        # Correlation heatmap
        fig = plot_correlation_heatmap(df)
        fig.savefig(f"plots/{ticker}_correlation.png", dpi=150, bbox_inches="tight")
        print("[plots] Saved correlation heatmap")

        # Per-model predictions + residuals
        for name, preds in predictions.items():
            fig = plot_predictions(test_dates, y_test_arr, preds, name, ticker)
            fig.savefig(f"plots/{ticker}_{name}_predictions.png", dpi=150, bbox_inches="tight")

            fig = plot_residuals(y_test_arr, preds, name)
            fig.savefig(f"plots/{ticker}_{name}_residuals.png", dpi=150, bbox_inches="tight")

        # Feature importance (tree models)
        for name, model in trained_models.items():
            if hasattr(model, "feature_importance"):
                fi  = model.feature_importance(X_train.columns.tolist())
                fig = plot_feature_importance(fi, model_name=name)
                fig.savefig(f"plots/{ticker}_{name}_feature_importance.png",
                            dpi=150, bbox_inches="tight")

        # Model comparison
        if len(results) > 1:
            fig = plot_model_comparison(results)
            fig.savefig(f"plots/{ticker}_model_comparison.png", dpi=150, bbox_inches="tight")
            print("[plots] Saved model comparison")

        print(f"[plots] All charts saved to ./plots/")

    return results


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stock Price Predictor – training pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ticker",     default="AAPL",        help="Stock ticker symbol")
    p.add_argument("--start",      default="2019-01-01",  help="Start date (YYYY-MM-DD)")
    p.add_argument("--end",        default=None,          help="End date   (YYYY-MM-DD)")
    p.add_argument("--model",      default=None,          help="Train a single model by name")
    p.add_argument("--horizon",    default=1, type=int,   help="Days-ahead to predict")
    p.add_argument("--save-plots", action="store_true",   help="Save charts to ./plots/")
    p.add_argument("--lstm",       action="store_true",   help="Also train LSTM (needs TF)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        ticker      = args.ticker,
        start       = args.start,
        end         = args.end,
        model_filter= args.model,
        horizon     = args.horizon,
        save_plots  = args.save_plots,
        use_lstm    = args.lstm,
    )
