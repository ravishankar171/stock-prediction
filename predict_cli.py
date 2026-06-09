#!/usr/bin/env python3
"""CLI wrapper to run predictions using the existing Python code.

Reads a JSON payload from stdin (same shape as the original Flask app expects)
and writes a JSON response to stdout. Also supports `--list-models` to return
available model names.
"""
import sys
import os
import json
import base64
import traceback
import contextlib
import io


@contextlib.contextmanager
def _suppress_output():
    """Temporarily suppress stdout/stderr (useful for noisy libraries)."""
    new_stdout, new_stderr = io.StringIO(), io.StringIO()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    try:
        sys.stdout, sys.stderr = new_stdout, new_stderr
        yield
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr

if __name__ == '__main__':
    try:
        # Allow calling with --list-models
        if '--list-models' in sys.argv:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
            from models import get_all_models
            names = list(get_all_models().keys())
            print(json.dumps({'models': names}))
            sys.exit(0)

        raw = sys.stdin.read()
        body = json.loads(raw) if raw.strip() else {}

        ticker = body.get('ticker', 'AAPL').upper()
        model_name = body.get('model', 'GradientBoosting')
        start = body.get('start', '2019-01-01')
        horizon = int(body.get('horizon', 1))

        # Suppress noisy output during imports and model training
        with _suppress_output():
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
            from data_loader import fetch_stock_data, add_technical_indicators, prepare_features
            from models import get_all_models
            from visualize import plot_predictions
            import numpy as np

            df_raw = fetch_stock_data(ticker, start=start)
            df = add_technical_indicators(df_raw)
            X, y = prepare_features(df, horizon=horizon)

            split = int(len(X) * 0.8)
            X_train, X_test = X.iloc[:split], X.iloc[split:]
            y_train, y_test = y.iloc[:split], y.iloc[split:]

            all_models = get_all_models()
            if model_name not in all_models:
                print(json.dumps({'error': f"Unknown model '{model_name}'"}))
                sys.exit(1)

            model = all_models[model_name]
            model.train(X_train, y_train)

            metrics = model.evaluate(X_test, y_test)
            preds = model.predict(X_test)

            fig = plot_predictions(X_test.index, np.array(y_test), preds, model_name, ticker)
            # convert fig to base64
            import io
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor=fig.get_facecolor())
            buf.seek(0)
            chart_b64 = base64.b64encode(buf.read()).decode('utf-8')

        # Ensure metrics are JSON serializable
        def sanitize(o):
            if isinstance(o, (float, int, str)):
                return o
            try:
                return float(o)
            except Exception:
                return str(o)

        metrics = {k: sanitize(v) for k, v in (metrics or {}).items()} if metrics else {}

        out = {
            'ticker': ticker,
            'model': model_name,
            'metrics': metrics,
            'chart': chart_b64,
        }
        print(json.dumps(out))
    except Exception:
        traceback.print_exc()
        print(json.dumps({'error': 'internal error', 'trace': traceback.format_exc()}))
        sys.exit(1)
