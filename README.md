# End-to-End Time Series Forecasting System

Production-style forecasting backend for weekly state-level sales forecasting.

## Problem Solved
Forecast the next **8 weeks** of sales for each state using historical weekly data.

## What This System Includes
- Multi-model training pipeline:
  - SARIMA (ARIMA family)
  - Facebook Prophet
  - XGBoost (lag + time features)
  - LSTM (deep learning)
- Automatic best-model selection **per state** based on validation MAPE
- Leakage-safe time split for validation
- Missing date handling via weekly reindexing + interpolation
- REST API to train models and serve forecasts

## Project Structure
```text
backend/
  app/
    config.py
    data.py
    models.py
    main.py
  artifacts/
  requirements.txt
  run.py
.env
.gitignore
Forecasting Case- Study.xlsx
Case - Study - Forecasting.docx
README.md
```

## Feature Engineering
For ML models, the pipeline creates:
- Lag features: `t-1`, `t-7`, `t-30`
- Rolling stats: rolling mean/std
- Calendar features: day of week, month
- Holiday feature: US holiday flag

## API Endpoints
### 1) Health
`GET /health`

### 2) Train All States
`POST /train`
- Trains all candidate models per state
- Selects best model by validation MAPE
- Stores artifacts in `backend/artifacts/`

### 3) Forecast for One State
`POST /forecast`
```json
{
  "state": "California",
  "horizon_weeks": 8
}
```

### 4) Model Summary
`GET /models/summary`
- Returns leaderboard and selected model per state

## Local Run
1. Create and activate virtual environment
2. Install dependencies
```bash
pip install -r backend/requirements.txt
```
3. Run API
```bash
cd backend
python run.py
```

The API starts at `http://127.0.0.1:8000`.

## Notes
- `.env` is ignored by Git to protect secrets.
- Heavy packages (Prophet, TensorFlow) can require extra setup depending on OS.
- This implementation is designed to be extensible for production (logging, model registry, CI/CD, Docker can be added next).
