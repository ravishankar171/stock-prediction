"""
models.py
---------
Houses every prediction model in one place.
All models share the same interface:

    model = SomeModel()
    model.train(X_train, y_train)
    preds = model.predict(X_test)
    metrics = model.evaluate(X_test, y_test)
    model.save("models/some_model.pkl")
    model.load("models/some_model.pkl")
"""

from __future__ import annotations

import os
import pickle
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Shared utilities
# ──────────────────────────────────────────────────────────────────────────────

def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-8, y_true))) * 100
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


# ──────────────────────────────────────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────────────────────────────────────

class BaseStockModel(ABC):
    """Minimal interface every model in this project must satisfy."""

    name: str = "BaseModel"

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]:
        preds = self.predict(X_test)
        return _regression_metrics(np.array(y_test), preds)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[{self.name}] Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "BaseStockModel":
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"[{model.name}] Loaded ← {path}")
        return model


# ──────────────────────────────────────────────────────────────────────────────
# 1. Linear Regression
# ──────────────────────────────────────────────────────────────────────────────

class LinearRegressionModel(BaseStockModel):
    """
    Ordinary Least Squares baseline.
    Fast, interpretable, and a solid starting point for comparison.
    """

    name = "LinearRegression"

    def __init__(self) -> None:
        self.scaler = MinMaxScaler()
        self.model  = LinearRegression()

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        print(f"[{self.name}] Training complete.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))


# ──────────────────────────────────────────────────────────────────────────────
# 2. Ridge Regression
# ──────────────────────────────────────────────────────────────────────────────

class RidgeRegressionModel(BaseStockModel):
    """
    L2-regularised linear regression.
    Handles multicollinearity better than plain OLS.
    """

    name = "RidgeRegression"

    def __init__(self, alpha: float = 1.0) -> None:
        self.scaler = MinMaxScaler()
        self.model  = Ridge(alpha=alpha)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.model.fit(self.scaler.fit_transform(X_train), y_train)
        print(f"[{self.name}] Training complete.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))


# ──────────────────────────────────────────────────────────────────────────────
# 3. Lasso Regression
# ──────────────────────────────────────────────────────────────────────────────

class LassoRegressionModel(BaseStockModel):
    """
    L1-regularised linear regression – automatically zeroes out
    weak features, giving built-in feature selection.
    """

    name = "LassoRegression"

    def __init__(self, alpha: float = 0.01) -> None:
        self.scaler = MinMaxScaler()
        self.model  = Lasso(alpha=alpha, max_iter=10_000)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.model.fit(self.scaler.fit_transform(X_train), y_train)
        print(f"[{self.name}] Training complete.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))


# ──────────────────────────────────────────────────────────────────────────────
# 4. Random Forest
# ──────────────────────────────────────────────────────────────────────────────

class RandomForestModel(BaseStockModel):
    """
    Ensemble of decision trees.
    Robust to outliers and captures nonlinear patterns without scaling.
    """

    name = "RandomForest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        random_state: int = 42,
    ) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=random_state,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.model.fit(X_train, y_train)
        print(f"[{self.name}] Training complete.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self, feature_names: list[str]) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)


# ──────────────────────────────────────────────────────────────────────────────
# 5. Gradient Boosting (XGBoost-style via sklearn)
# ──────────────────────────────────────────────────────────────────────────────

class GradientBoostingModel(BaseStockModel):
    """
    Sequential boosted trees.
    Often the best-performing tree model on tabular financial data.
    """

    name = "GradientBoosting"

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        random_state: int = 42,
    ) -> None:
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.model.fit(X_train, y_train)
        print(f"[{self.name}] Training complete.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)


# ──────────────────────────────────────────────────────────────────────────────
# 6. LSTM  (optional – only loaded if TensorFlow / Keras is present)
# ──────────────────────────────────────────────────────────────────────────────

class LSTMModel(BaseStockModel):
    """
    Long Short-Term Memory recurrent network.
    Captures sequential dependencies in time series.

    Requires:  pip install tensorflow
    """

    name = "LSTM"

    def __init__(
        self,
        lookback: int = 60,
        units: int = 64,
        epochs: int = 30,
        batch_size: int = 32,
    ) -> None:
        self.lookback   = lookback
        self.units      = units
        self.epochs     = epochs
        self.batch_size = batch_size
        self.scaler     = MinMaxScaler()
        self.model: Any = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_model(self, n_features: int) -> None:
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.callbacks import EarlyStopping  # noqa: F401
        except ImportError:
            raise ImportError(
                "TensorFlow is required for LSTMModel.\n"
                "Install it with:  pip install tensorflow"
            )

        mdl = Sequential([
            LSTM(self.units, return_sequences=True,
                 input_shape=(self.lookback, n_features)),
            Dropout(0.2),
            LSTM(self.units // 2, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1),
        ])
        mdl.compile(optimizer="adam", loss="mse")
        self.model = mdl

    def _make_sequences(
        self, X: np.ndarray, y: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        xs = []
        ys = [] if y is not None else None
        for i in range(self.lookback, len(X)):
            xs.append(X[i - self.lookback : i])
            if y is not None:
                ys.append(y[i])
        return np.array(xs), (np.array(ys) if ys is not None else None)

    # ── Public API ────────────────────────────────────────────────────────────

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        from tensorflow.keras.callbacks import EarlyStopping

        X_scaled = self.scaler.fit_transform(X_train)
        y_arr    = np.array(y_train)
        X_seq, y_seq = self._make_sequences(X_scaled, y_arr)

        self._build_model(X_scaled.shape[1])
        es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        self.model.fit(
            X_seq, y_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            callbacks=[es],
            verbose=0,
        )
        print(f"[{self.name}] Training complete.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        X_seq, _ = self._make_sequences(X_scaled)
        preds    = self.model.predict(X_seq, verbose=0).flatten()
        # Pad front with NaN so the output length matches the input
        pad  = np.full(self.lookback, np.nan)
        return np.concatenate([pad, preds])


# ──────────────────────────────────────────────────────────────────────────────
# Model registry
# ──────────────────────────────────────────────────────────────────────────────

def get_all_models() -> dict[str, BaseStockModel]:
    """Return all sklearn-based models (no TF dependency)."""
    return {
        "LinearRegression":  LinearRegressionModel(),
        "RidgeRegression":   RidgeRegressionModel(),
        "LassoRegression":   LassoRegressionModel(),
        "RandomForest":      RandomForestModel(),
        "GradientBoosting":  GradientBoostingModel(),
    }
