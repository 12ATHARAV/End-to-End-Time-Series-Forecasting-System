from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .data import add_time_features, mape

# Optional imports: the pipeline continues even if a heavy dependency is missing.
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except Exception:
    SARIMAX = None

try:
    from prophet import Prophet
except Exception:
    Prophet = None

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, LSTM
except Exception:
    Sequential = None
    Dense = None
    LSTM = None

FEATURE_COLS = [
    "lag_1",
    "lag_7",
    "lag_30",
    "roll_mean_4",
    "roll_std_4",
    "month",
    "day_of_week",
    "is_holiday",
]


@dataclass
class ModelResult:
    name: str
    model: Any
    score: float
    meta: dict[str, Any]


def train_sarima(train: pd.DataFrame, valid: pd.DataFrame) -> ModelResult | None:
    if SARIMAX is None:
        return None

    model = SARIMAX(
        train["Total"],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    pred = model.get_forecast(steps=len(valid)).predicted_mean.values
    score = mape(valid["Total"].values, pred)
    return ModelResult("sarima", model, score, {"uses_features": False})


def train_prophet(train: pd.DataFrame, valid: pd.DataFrame) -> ModelResult | None:
    if Prophet is None:
        return None

    ptrain = train[["Date", "Total"]].rename(columns={"Date": "ds", "Total": "y"})
    pvalid = valid[["Date", "Total"]].rename(columns={"Date": "ds", "Total": "y"})

    model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    model.fit(ptrain)
    forecast = model.predict(pvalid[["ds"]])
    pred = forecast["yhat"].values
    score = mape(pvalid["y"].values, pred)
    return ModelResult("prophet", model, score, {"uses_features": False})


def train_xgboost(train: pd.DataFrame, valid: pd.DataFrame) -> ModelResult | None:
    if XGBRegressor is None:
        return None

    train_f = add_time_features(train)
    valid_full = pd.concat([train.tail(35), valid], ignore_index=True)
    valid_f = add_time_features(valid_full)
    valid_f = valid_f[valid_f["Date"].isin(valid["Date"])].copy()

    xtr, ytr = train_f[FEATURE_COLS], train_f["Total"]
    xva, yva = valid_f[FEATURE_COLS], valid_f["Total"]

    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(xtr, ytr)
    pred = model.predict(xva)
    score = mape(yva.values, pred)
    return ModelResult("xgboost", model, score, {"uses_features": True})


def _to_sequences(values: np.ndarray, seq_len: int = 12):
    x, y = [], []
    for i in range(seq_len, len(values)):
        x.append(values[i - seq_len : i])
        y.append(values[i])
    return np.array(x), np.array(y)


def train_lstm(train: pd.DataFrame, valid: pd.DataFrame) -> ModelResult | None:
    if Sequential is None:
        return None

    full = pd.concat([train, valid], ignore_index=True)
    scaler = MinMaxScaler()
    vals = scaler.fit_transform(full[["Total"]]).flatten()

    seq_len = 12
    x, y = _to_sequences(vals, seq_len=seq_len)
    train_cut = len(train) - seq_len
    if train_cut <= 8:
        return None

    xtr, ytr = x[:train_cut], y[:train_cut]
    xva, yva = x[train_cut:], y[train_cut:]

    xtr = xtr.reshape((xtr.shape[0], xtr.shape[1], 1))
    xva = xva.reshape((xva.shape[0], xva.shape[1], 1))

    model = Sequential(
        [
            LSTM(32, input_shape=(seq_len, 1)),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(xtr, ytr, epochs=30, batch_size=8, verbose=0)

    pred_scaled = model.predict(xva, verbose=0).flatten()
    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler.inverse_transform(yva.reshape(-1, 1)).flatten()

    score = mape(y_true, pred)
    meta = {"scaler": scaler, "seq_len": seq_len, "uses_features": False}
    return ModelResult("lstm", model, score, meta)


def persist_model(path: str, result: ModelResult) -> None:
    if result.name == "lstm":
        result.model.save(path + ".keras", overwrite=True)
        joblib.dump({"name": result.name, "meta": result.meta}, path + ".meta.pkl")
    else:
        joblib.dump({"name": result.name, "model": result.model, "meta": result.meta}, path)
