# FinSight — Financial Analytics & Forecasting Platform

> End-to-end ML pipeline for market data ingestion, feature engineering, model training, and real-time serving.

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌───────────────┐     ┌──────────────┐
│  yfinance    │────▶│  ETL Pipeline    │────▶│  Feature Eng. │────▶│  XGBoost /   │
│  API         │     │  (SQLite + ORM)  │     │  (21 features)│     │  ARIMA       │
└──────────────┘     └──────────────────┘     └───────────────┘     └──────┬───────┘
                             │                                              │
                     Schema Validation                               MLflow Tracking
                     Error Quarantine                                       │
                     Ingestion Audit Log                             ┌──────▼───────┐
                                                                     │  FastAPI     │
                                                                     │  /predict    │
                                                                     │  /anomalies  │
                                                                     └──────┬───────┘
                                                                            │
                                                                     ┌──────▼───────┐
                                                                     │  Streamlit   │
                                                                     │  Dashboard   │
                                                                     └──────────────┘
```

## Layers

| Layer | Description | Tech |
|-------|-------------|------|
| **ETL** | Fetches OHLCV from yfinance, validates schema, quarantines failed records, logs every run | `yfinance`, `SQLAlchemy`, `SQLite` |
| **Features** | 21 financial indicators across trend, momentum, volatility, volume categories | `pandas`, `numpy` |
| **Models** | XGBoost (primary) benchmarked against ARIMA baseline using RMSE & MAE | `xgboost`, `statsmodels`, `mlflow` |
| **API** | REST endpoints for prediction, anomaly detection, metrics | `FastAPI`, `uvicorn` |
| **Dashboard** | Interactive charts, indicator overlays, anomaly visualisation | `Streamlit`, `Plotly` |

## Features Engineered (21)

**Trend:** SMA_20, SMA_50, EMA_20, MACD, MACD_Signal, MACD_Hist  
**Momentum:** RSI_14, Stoch_K, Stoch_D, ROC_10, Williams_%R  
**Volatility:** BB_Upper, BB_Middle, BB_Lower, BB_Width, BB_Position, ATR_14  
**Volume:** OBV, VWAP_20, Volume_SMA_20, Volume_Ratio  

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ingest data (uses yfinance)
python etl/pipeline.py

# 3. Train models (ARIMA baseline + XGBoost, tracked via MLflow)
python models/train.py

# 4. Start API
uvicorn api.server:app --reload --port 8000

# 5. Launch dashboard
streamlit run dashboard/app.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/predict/{ticker}` | Next-day return prediction |
| GET | `/anomalies/{ticker}` | Anomalous trading days |
| GET | `/metrics/{ticker}` | ARIMA vs XGBoost benchmark |
| GET | `/health` | Service health check |
| GET | `/tickers` | Available tickers |

## MLflow Tracking

Each training run logs: hyperparameters, RMSE, MAE, MAPE, and feature importance.

```bash
mlflow ui --backend-store-uri ./mlruns
```

## ETL Schema Validation Rules

- All OHLCV fields present and non-null
- Prices strictly positive
- Volume non-negative  
- High ≥ Low
- Close within [Low, High] range
- Failed records quarantined to `failed_records` table with reason logged
