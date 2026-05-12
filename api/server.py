"""
FinSight FastAPI Backend
-------------------------
Exposes REST endpoints for real-time predictions and anomaly detection.
Loads trained XGBoost model + scaler at startup; stateless per-request design.
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from datetime import datetime


warnings.filterwarnings("ignore")

# Fix for Windows — ensure project root is on the path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from etl.pipeline import FinSightETL
from features.indicators import build_features, FEATURE_COLS, TARGET_COL

ROOT      = os.path.join(os.path.dirname(__file__), "..")
DB_PATH   = os.path.join(ROOT, "data", "finsight.db")
MODEL_DIR = os.path.join(ROOT, "models")

app = FastAPI(
    title="FinSight API",
    description="Real-time financial forecasting and anomaly detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model registry (loaded at startup) ───────────────────────────────────────
_models  = {}
_scalers = {}
_etl     = None

@app.on_event("startup")
def load_models():
    global _etl
    _etl = FinSightETL(db_url=f"sqlite:///{DB_PATH}")
    for ticker in ["AAPL", "MSFT", "GOOGL"]:
        model_path  = os.path.join(MODEL_DIR, f"xgb_{ticker}.json")
        scaler_path = os.path.join(MODEL_DIR, f"scaler_{ticker}.pkl")
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            m = xgb.XGBRegressor()
            m.load_model(model_path)
            _models[ticker]  = m
            _scalers[ticker] = joblib.load(scaler_path)


# ── Schemas ───────────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    ticker:            str
    predicted_return:  float
    predicted_direction: str          # "UP" | "DOWN"
    confidence:        float          # absolute predicted return magnitude
    model:             str
    timestamp:         str

class AnomalyPoint(BaseModel):
    date:    str
    close:   float
    z_score: float

class AnomalyResponse(BaseModel):
    ticker:   str
    anomalies: list[AnomalyPoint]
    count:    int

class HealthResponse(BaseModel):
    status:         str
    loaded_tickers: list[str]
    db_connected:   bool


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    """Service health check — verify DB connection and loaded models."""
    try:
        _etl.get_ohlcv("AAPL", limit=1)
        db_ok = True
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok",
        loaded_tickers=list(_models.keys()),
        db_connected=db_ok,
    )


@app.get("/predict/{ticker}", response_model=PredictionResponse)
def predict(ticker: str):
    """
    Return next-day return prediction for a given ticker.
    Uses the latest window of features from the DB.
    """
    ticker = ticker.upper()
    if ticker not in _models:
        raise HTTPException(
            status_code=404,
            detail=f"Model not found for {ticker}. Available: {list(_models.keys())}"
        )

    df = _etl.get_ohlcv(ticker, limit=200)
    if df.empty or len(df) < 60:
        raise HTTPException(status_code=422, detail="Insufficient data for prediction")

    feat = build_features(df)
    if feat.empty:
        raise HTTPException(status_code=422, detail="Feature engineering failed")

    latest = feat[FEATURE_COLS].iloc[[-1]]
    scaled = _scalers[ticker].transform(latest)
    pred   = float(_models[ticker].predict(scaled)[0])

    return PredictionResponse(
        ticker=ticker,
        predicted_return=round(pred, 6),
        predicted_direction="UP" if pred > 0 else "DOWN",
        confidence=round(abs(pred), 6),
        model="XGBoost",
        timestamp=datetime.utcnow().isoformat(),
    )


@app.get("/anomalies/{ticker}", response_model=AnomalyResponse)
def anomalies(
    ticker: str,
    z_threshold: float = Query(default=2.5, ge=1.0, le=5.0),
):
    """
    Detect anomalous trading days using rolling z-score on daily returns.
    z_threshold controls sensitivity (default 2.5σ).
    """
    ticker = ticker.upper()
    df = _etl.get_ohlcv(ticker, limit=500)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data for {ticker}")

    anom_df = detect_anomalies_api(df, z_threshold)

    points = [
        AnomalyPoint(
            date=str(idx.date()),
            close=round(float(row["close"]), 2),
            z_score=round(float(row["z_score"]), 4),
        )
        for idx, row in anom_df.iterrows()
    ]

    return AnomalyResponse(ticker=ticker, anomalies=points, count=len(points))


@app.get("/metrics/{ticker}")
def metrics(ticker: str):
    """Return benchmark comparison (ARIMA vs XGBoost) for a ticker."""
    ticker = ticker.upper()
    path   = os.path.join(MODEL_DIR, f"results_{ticker}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"No results file for {ticker}")
    with open(path) as f:
        return json.load(f)


@app.get("/tickers")
def list_tickers():
    """List all tickers with data in the DB."""
    return {"tickers": list(_models.keys())}
