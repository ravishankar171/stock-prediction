"""
tests/test_pipeline.py
-----------------------
Unit tests for the Stock Price Predictor pipeline.

Run with:  pytest tests/ -v
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import add_technical_indicators, prepare_features
from models import (
    LinearRegressionModel,
    RidgeRegressionModel,
    LassoRegressionModel,
    RandomForestModel,
    GradientBoostingModel,
    get_all_models,
)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

def _make_dummy_ohlcv(n: int = 300) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(0)
    dates  = pd.date_range("2020-01-01", periods=n, freq="B")
    close  = 100 + np.cumsum(np.random.randn(n))
    df = pd.DataFrame(
        {
            "Open":   close * (1 + np.random.uniform(-0.005, 0.005, n)),
            "High":   close * (1 + np.random.uniform(0,     0.02,  n)),
            "Low":    close * (1 - np.random.uniform(0,     0.02,  n)),
            "Close":  close,
            "Volume": np.random.randint(1_000_000, 5_000_000, n),
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Tests: Data Loader
# ──────────────────────────────────────────────────────────────────────────────

class TestDataLoader(unittest.TestCase):

    def setUp(self):
        self.raw_df = _make_dummy_ohlcv()

    def test_add_technical_indicators_returns_dataframe(self):
        df = add_technical_indicators(self.raw_df)
        self.assertIsInstance(df, pd.DataFrame)

    def test_expected_columns_present(self):
        df = add_technical_indicators(self.raw_df)
        expected = {"MA_20", "RSI", "MACD", "BB_Upper", "BB_Lower", "ATR", "OBV"}
        self.assertTrue(expected.issubset(df.columns),
                        f"Missing columns: {expected - set(df.columns)}")

    def test_no_nans_after_indicators(self):
        df = add_technical_indicators(self.raw_df)
        self.assertFalse(df.isnull().any().any(),
                         "NaN values found after add_technical_indicators()")

    def test_prepare_features_shape(self):
        df = add_technical_indicators(self.raw_df)
        X, y = prepare_features(df)
        self.assertEqual(len(X), len(y))
        self.assertGreater(len(X), 0)

    def test_prepare_features_no_nans(self):
        df = add_technical_indicators(self.raw_df)
        X, y = prepare_features(df)
        self.assertFalse(X.isnull().any().any())
        self.assertFalse(y.isnull().any())

    def test_horizon_shifts_target(self):
        df  = add_technical_indicators(self.raw_df)
        _, y1 = prepare_features(df, horizon=1)
        _, y5 = prepare_features(df, horizon=5)
        # With a larger horizon, fewer rows are available (last 5 are dropped)
        self.assertLess(len(y5), len(y1))


# ──────────────────────────────────────────────────────────────────────────────
# Tests: Models
# ──────────────────────────────────────────────────────────────────────────────

def _get_train_test():
    df = add_technical_indicators(_make_dummy_ohlcv(500))
    X, y = prepare_features(df)
    split = int(len(X) * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


class TestModelInterface(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = _get_train_test()

    def _check_model(self, model):
        model.train(self.X_train, self.y_train)

        preds = model.predict(self.X_test)
        self.assertEqual(len(preds), len(self.X_test))
        self.assertFalse(np.any(np.isnan(preds)), f"{model.name}: NaN in predictions")

        metrics = model.evaluate(self.X_test, self.y_test)
        for key in ("MAE", "RMSE", "R2", "MAPE"):
            self.assertIn(key, metrics)
            self.assertFalse(np.isnan(metrics[key]), f"{model.name}: NaN in {key}")

        self.assertGreater(metrics["R2"], -10.0,
                           f"{model.name}: R² too low ({metrics['R2']:.4f})")

    def test_linear_regression(self):
        self._check_model(LinearRegressionModel())

    def test_ridge_regression(self):
        self._check_model(RidgeRegressionModel())

    def test_lasso_regression(self):
        self._check_model(LassoRegressionModel())

    def test_random_forest(self):
        self._check_model(RandomForestModel(n_estimators=50))

    def test_gradient_boosting(self):
        self._check_model(GradientBoostingModel(n_estimators=50))

    def test_get_all_models_returns_dict(self):
        models = get_all_models()
        self.assertIsInstance(models, dict)
        self.assertGreater(len(models), 0)

    def test_model_save_and_load(self):
        import tempfile
        model = LinearRegressionModel()
        model.train(self.X_train, self.y_train)
        preds_before = model.predict(self.X_test)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name

        try:
            model.save(path)
            loaded = LinearRegressionModel.load(path)
            preds_after = loaded.predict(self.X_test)
            np.testing.assert_array_almost_equal(preds_before, preds_after)
        finally:
            os.remove(path)


# ──────────────────────────────────────────────────────────────────────────────
# Tests: Feature importance (tree models)
# ──────────────────────────────────────────────────────────────────────────────

class TestFeatureImportance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = _get_train_test()

    def test_random_forest_feature_importance(self):
        model = RandomForestModel(n_estimators=50)
        model.train(self.X_train, self.y_train)
        fi = model.feature_importance(self.X_train.columns.tolist())
        self.assertIsInstance(fi, pd.Series)
        self.assertAlmostEqual(fi.sum(), 1.0, places=5)
        self.assertFalse(fi.isnull().any())


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main()
