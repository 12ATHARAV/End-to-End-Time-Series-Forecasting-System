from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import ARTIFACT_DIR, DATA_PATH, FORECAST_HORIZON, GEMINI_MODEL
from .data import add_time_features, load_dataset, mape, train_valid_split, weekly_reindex
from .models import FEATURE_COLS, ModelResult, persist_model, train_lstm, train_prophet, train_sarima, train_xgboost

app = FastAPI(title="End-to-End Time Series Forecasting API", version="1.0.0")


class TrainResponse(BaseModel):
    states_trained: int
    leaderboard: dict[str, dict[str, float]]
    selected_model_by_state: dict[str, str]


class ForecastRequest(BaseModel):
    state: str
    horizon_weeks: int = FORECAST_HORIZON


def _state_artifact_path(state: str) -> Path:
    safe = state.lower().replace(" ", "_")
    return ARTIFACT_DIR / f"{safe}_best.pkl"


def _build_future_df(last_date: pd.Timestamp, horizon: int) -> pd.DataFrame:
    dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=horizon, freq="W-SUN")
    return pd.DataFrame({"Date": dates})


def _iterative_feature_forecast(history: pd.DataFrame, model: Any, horizon: int) -> list[float]:
    work = history[["Date", "Total"]].copy().sort_values("Date").reset_index(drop=True)
    preds: list[float] = []

    for _ in range(horizon):
        nxt_date = work["Date"].iloc[-1] + pd.Timedelta(days=7)
        temp = pd.concat([work, pd.DataFrame({"Date": [nxt_date], "Total": [float("nan")]})], ignore_index=True)
        feat = add_time_features(temp.fillna(method="ffill"))
        x = feat[FEATURE_COLS].tail(1)
        yhat = float(model.predict(x)[0])
        preds.append(yhat)
        work = pd.concat([work, pd.DataFrame({"Date": [nxt_date], "Total": [yhat]})], ignore_index=True)

    return preds


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_hint": GEMINI_MODEL}


@app.post("/train", response_model=TrainResponse)
def train_all_states() -> TrainResponse:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset(DATA_PATH)

    leaderboard: dict[str, dict[str, float]] = {}
    selected: dict[str, str] = {}

    for state, sdf in df.groupby("State"):
        sdf = weekly_reindex(sdf)
        train, valid = train_valid_split(sdf, valid_size=8)

        candidates: list[ModelResult] = []
        for fn in (train_sarima, train_prophet, train_xgboost, train_lstm):
            try:
                out = fn(train, valid)
                if out is not None and out.score == out.score:
                    candidates.append(out)
            except Exception:
                continue

        if not candidates:
            continue

        candidates.sort(key=lambda x: x.score)
        best = candidates[0]
        leaderboard[state] = {c.name: round(c.score, 4) for c in candidates}
        selected[state] = best.name

        artifact_path = _state_artifact_path(state)
        persist_model(str(artifact_path), best)

    summary_path = ARTIFACT_DIR / "training_summary.json"
    summary_path.write_text(json.dumps({"leaderboard": leaderboard, "selected": selected}, indent=2), encoding="utf-8")

    return TrainResponse(
        states_trained=len(selected),
        leaderboard=leaderboard,
        selected_model_by_state=selected,
    )


@app.post("/forecast")
def forecast(req: ForecastRequest) -> dict[str, Any]:
    state = req.state.strip()
    df = load_dataset(DATA_PATH)
    raw_state_df = df[df["State"] == state].copy()
    if raw_state_df.empty:
        raise HTTPException(status_code=404, detail=f"State not found: {state}")
    sdf = weekly_reindex(raw_state_df)

    artifact_path = _state_artifact_path(state)
    if not artifact_path.exists() and not (Path(str(artifact_path) + ".keras")).exists():
        raise HTTPException(status_code=400, detail="Model not trained for this state. Run /train first.")

    # LSTM artifacts are stored separately as .keras + .meta.pkl.
    if Path(str(artifact_path) + ".keras").exists():
        from tensorflow.keras.models import load_model

        model = load_model(str(artifact_path) + ".keras")
        meta = joblib.load(str(artifact_path) + ".meta.pkl")
        scaler = meta["meta"]["scaler"]
        seq_len = meta["meta"]["seq_len"]

        vals = scaler.transform(sdf[["Total"]]).flatten().tolist()
        preds = []
        for _ in range(req.horizon_weeks):
            seq = pd.Series(vals[-seq_len:]).values.reshape(1, seq_len, 1)
            yhat_scaled = float(model.predict(seq, verbose=0).flatten()[0])
            vals.append(yhat_scaled)
            yhat = float(scaler.inverse_transform([[yhat_scaled]])[0][0])
            preds.append(yhat)
        chosen = "lstm"
    else:
        payload = joblib.load(artifact_path)
        chosen = payload["name"]
        model = payload["model"]

        if chosen == "sarima":
            preds = model.get_forecast(steps=req.horizon_weeks).predicted_mean.values.tolist()
        elif chosen == "prophet":
            future = _build_future_df(sdf["Date"].max(), req.horizon_weeks).rename(columns={"Date": "ds"})
            preds = model.predict(future)["yhat"].values.tolist()
        else:
            preds = _iterative_feature_forecast(sdf, model, req.horizon_weeks)

    future_dates = _build_future_df(sdf["Date"].max(), req.horizon_weeks)["Date"].dt.strftime("%Y-%m-%d").tolist()
    return {
        "state": state,
        "model": chosen,
        "horizon_weeks": req.horizon_weeks,
        "forecast": [{"date": d, "pred_total": round(float(v), 2)} for d, v in zip(future_dates, preds)],
    }


@app.get("/models/summary")
def model_summary() -> dict[str, Any]:
    p = ARTIFACT_DIR / "training_summary.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="No training summary found. Run /train first.")
    return json.loads(p.read_text(encoding="utf-8"))
