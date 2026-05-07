from __future__ import annotations

import numpy as np
import pandas as pd
import holidays


def load_dataset(path: str | bytes) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "State", "Total"]).copy()
    df["State"] = df["State"].astype(str).str.strip()
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce")
    df = df.dropna(subset=["Total"]).sort_values(["State", "Date"])
    return df


def weekly_reindex(state_df: pd.DataFrame) -> pd.DataFrame:
    start = state_df["Date"].min()
    end = state_df["Date"].max()
    idx = pd.date_range(start, end, freq="W-SUN")

    out = (
        state_df.set_index("Date")[["Total"]]
        .reindex(idx)
        .rename_axis("Date")
        .reset_index()
    )
    out["State"] = state_df["State"].iloc[0]
    out["Total"] = out["Total"].interpolate(method="linear").ffill().bfill()
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    us_holidays = holidays.US()
    df = df.copy()

    # Core lag features required by assignment.
    df["lag_1"] = df["Total"].shift(1)
    df["lag_7"] = df["Total"].shift(7)
    df["lag_30"] = df["Total"].shift(30)

    # Rolling stats capture local trend/volatility.
    df["roll_mean_4"] = df["Total"].shift(1).rolling(4).mean()
    df["roll_std_4"] = df["Total"].shift(1).rolling(4).std()

    df["month"] = df["Date"].dt.month
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["is_holiday"] = df["Date"].dt.date.map(lambda d: int(d in us_holidays))

    df = df.dropna().reset_index(drop=True)
    return df


def train_valid_split(df: pd.DataFrame, valid_size: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Time-ordered split avoids leakage.
    if len(df) <= valid_size + 10:
        valid_size = max(2, len(df) // 5)
    return df.iloc[:-valid_size].copy(), df.iloc[-valid_size:].copy()


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) < 1e-8, 1.0, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)
