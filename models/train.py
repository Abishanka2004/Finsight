"""
FinSight Model Training
------------------------
Benchmarks XGBoost against an ARIMA baseline.
All experiments tracked via MLflow (params, metrics, artifacts).
Outputs: trained model saved to disk + MLflow run IDs for comparison.
"""

import os, sys, warnings, json
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
import joblib

import joblib

warnings.filterwarnings("ignore")

# Fix for Windows — ensure project root is on the path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from etl.pipeline import FinSightETL
from features.indicators import build_features, FEATURE_COLS, TARGET_COL

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = os.path.join(os.path.dirname(__file__), "..")
DB_PATH    = os.path.join(ROOT, "data", "finsight.db")
MODEL_DIR  = os.path.join(ROOT, "models")
MLFLOW_URI = os.path.join(ROOT, "mlruns")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MLFLOW_URI, exist_ok=True)

# Windows fix — MLflow needs forward slashes with triple slash for local paths
_mlflow_path = os.path.abspath(MLFLOW_URI).replace("\\", "/")
mlflow.set_tracking_uri(f"file:///{_mlflow_path}")
mlflow.set_experiment("FinSight_Forecasting")


# ── Helpers ───────────────────────────────────────────────────────────────────

def train_test_split_temporal(df: pd.DataFrame, test_ratio=0.2):
    """Time-series safe split — no shuffling."""
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_idx], df.iloc[split_idx:]

def compute_metrics(y_true, y_pred, label=""):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-10))) * 100
    print(f"  [{label}]  RMSE={rmse:.6f}  MAE={mae:.6f}  MAPE={mape:.2f}%")
    return {"rmse": rmse, "mae": mae, "mape": mape}


# ── ARIMA Baseline ────────────────────────────────────────────────────────────

def train_arima(train_series: pd.Series, test_series: pd.Series,
                order=(2, 1, 2)) -> dict:
    """
    Walk-forward ARIMA prediction on the close price series.
    Converts to log-return space for metric parity with XGBoost.
    """
    print("\n── ARIMA Baseline ──")
    history = list(train_series.values)
    preds   = []

    for t in range(len(test_series)):
        try:
            model  = ARIMA(history, order=order)
            fitted = model.fit()
            fc     = fitted.forecast(steps=1)[0]
        except Exception:
            fc = history[-1]                  # fallback: last observed value

        preds.append(fc)
        history.append(test_series.iloc[t])

    preds = np.array(preds)
    # Convert price predictions → 1-day log returns for metric comparison
    pred_returns  = np.log(preds[1:] / preds[:-1] + 1e-10)
    actual_returns = np.log(
        test_series.values[1:] / test_series.values[:-1] + 1e-10
    )

    metrics = compute_metrics(actual_returns, pred_returns, "ARIMA")

    with mlflow.start_run(run_name="ARIMA_baseline"):
        mlflow.log_params({"model": "ARIMA", "order_p": order[0],
                           "order_d": order[1], "order_q": order[2]})
        mlflow.log_metrics(metrics)
        arima_run_id = mlflow.active_run().info.run_id

    return {**metrics, "run_id": arima_run_id, "predictions": preds.tolist()}


# ── XGBoost ───────────────────────────────────────────────────────────────────

XGB_PARAMS = {
    "n_estimators":    300,
    "max_depth":       5,
    "learning_rate":   0.05,
    "subsample":       0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha":       0.1,
    "reg_lambda":      1.0,
    "random_state":    42,
    "tree_method":     "hist",
}

def train_xgboost(train_df: pd.DataFrame, test_df: pd.DataFrame,
                  ticker: str) -> dict:
    print("\n── XGBoost ──")
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test  = test_df[FEATURE_COLS]
    y_test  = test_df[TARGET_COL]

    # Feature scaling (improves regularisation effectiveness)
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(
        X_train_sc, y_train,
        eval_set=[(X_test_sc, y_test)],
        verbose=False,
    )

    preds   = model.predict(X_test_sc)
    metrics = compute_metrics(y_test.values, preds, "XGBoost")

    # Feature importance (top 10)
    importance = dict(sorted(
        zip(FEATURE_COLS, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )[:10])

    # Persist model + scaler
    model_path  = os.path.join(MODEL_DIR, f"xgb_{ticker}.json")
    scaler_path = os.path.join(MODEL_DIR, f"scaler_{ticker}.pkl")
    model.save_model(model_path)
    joblib.dump(scaler, scaler_path)

    with mlflow.start_run(run_name=f"XGBoost_{ticker}"):
        mlflow.log_params({**XGB_PARAMS, "ticker": ticker,
                           "n_features": len(FEATURE_COLS),
                           "train_size": len(train_df),
                           "test_size":  len(test_df)})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(importance, "feature_importance.json")
        mlflow.xgboost.log_model(model, artifact_path="model")
        xgb_run_id = mlflow.active_run().info.run_id

    print(f"  Top features: {list(importance.keys())[:5]}")
    return {**metrics, "run_id": xgb_run_id,
            "predictions": preds.tolist(), "importance": importance}


# ── Anomaly Detection (Z-score on returns) ────────────────────────────────────

def detect_anomalies(df: pd.DataFrame, z_threshold=2.5) -> pd.DataFrame:
    """
    Flags days where the return magnitude exceeds z_threshold standard deviations.
    Simple, interpretable, and fast — appropriate for a v1 system.
    """
    returns    = df["close"].pct_change().dropna()
    rolling_mu = returns.rolling(20).mean()
    rolling_sd = returns.rolling(20).std()
    z_scores   = (returns - rolling_mu) / (rolling_sd + 1e-10)
    mask       = z_scores.abs() > z_threshold
    anomalies  = df.loc[mask.index[mask]].copy()
    anomalies["z_score"] = z_scores[mask]
    return anomalies


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_training(ticker: str = "AAPL") -> dict:
    print(f"\n{'='*50}")
    print(f"  FinSight Training Pipeline — {ticker}")
    print(f"{'='*50}")

    etl  = FinSightETL(db_url=f"sqlite:///{DB_PATH}")
    df   = etl.get_ohlcv(ticker)
    feat = build_features(df)

    train_df, test_df = train_test_split_temporal(feat)
    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

    # ARIMA on raw close prices
    train_close = df.loc[train_df.index, "close"]
    test_close  = df.loc[test_df.index,  "close"]
    arima_res   = train_arima(train_close, test_close)

    # XGBoost on engineered features
    xgb_res = train_xgboost(train_df, test_df, ticker)

    # Summary comparison
    print("\n── Benchmark Comparison ──")
    print(f"  ARIMA   RMSE={arima_res['rmse']:.6f}  MAE={arima_res['mae']:.6f}")
    print(f"  XGBoost RMSE={xgb_res['rmse']:.6f}  MAE={xgb_res['mae']:.6f}")

    improvement = {
        "rmse_delta": arima_res["rmse"] - xgb_res["rmse"],
        "mae_delta":  arima_res["mae"]  - xgb_res["mae"],
    }
    print(f"  XGBoost RMSE improvement over ARIMA: {improvement['rmse_delta']:.6f}")

    # Anomaly detection
    anomalies = detect_anomalies(df)
    print(f"\n  Anomalies detected: {len(anomalies)} days")

    # Save results summary
    results = {
        "ticker": ticker,
        "arima":  {k: v for k, v in arima_res.items() if k != "predictions"},
        "xgb":    {k: v for k, v in xgb_res.items()   if k not in ("predictions", "importance")},
        "improvement": improvement,
        "anomaly_count": len(anomalies),
    }
    summary_path = os.path.join(MODEL_DIR, f"results_{ticker}.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {summary_path}")
    return results


if __name__ == "__main__":
    results = run_training("AAPL")
