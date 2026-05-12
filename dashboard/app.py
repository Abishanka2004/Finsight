"""
FinSight — Streamlit Dashboard
--------------------------------
Calls the FastAPI backend for predictions and anomalies.
Displays: price chart, indicators, model comparison, anomaly overlay.
Run with: streamlit run dashboard/app.py
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import streamlit as st
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# Fix for Windows — ensure project root is on the path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)


from etl.pipeline import FinSightETL
from features.indicators import build_features, FEATURE_COLS, TARGET_COL

ROOT    = os.path.join(os.path.dirname(__file__), "..")
DB_PATH = os.path.join(ROOT, "data", "finsight.db")
API_URL = os.getenv("FINSIGHT_API", "http://localhost:8000")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSight",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #0e1117;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .up   { color: #3fb950; }
    .down { color: #f85149; }
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -1px;
        margin-bottom: 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ FinSight Controls")
    ticker       = st.selectbox("Ticker", ["AAPL", "MSFT", "GOOGL"])
    lookback     = st.slider("Lookback (days)", 60, 504, 252)
    z_thresh     = st.slider("Anomaly Z-threshold", 1.5, 4.0, 2.5, 0.1)
    show_bb      = st.checkbox("Bollinger Bands", value=True)
    show_volume  = st.checkbox("Volume", value=True)
    st.divider()
    st.caption("FinSight v1.0 | XGBoost + ARIMA")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data(ticker, limit):
    etl = FinSightETL(db_url=f"sqlite:///{DB_PATH}")
    df  = etl.get_ohlcv(ticker, limit=limit)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    feat = build_features(df)
    return df, feat

df, feat = load_data(ticker, lookback)

# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_price = st.columns([3, 1])
with col_title:
    st.markdown(f'<p class="main-header">📈 FinSight — {ticker}</p>', unsafe_allow_html=True)
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

# ── Prediction card (calls FastAPI) ───────────────────────────────────────────
def get_prediction(ticker):
    try:
        r = requests.get(f"{API_URL}/predict/{ticker}", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def get_metrics(ticker):
    try:
        r = requests.get(f"{API_URL}/metrics/{ticker}", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

prediction = get_prediction(ticker)
metrics    = get_metrics(ticker)

# ── KPI Row ───────────────────────────────────────────────────────────────────
if not df.empty:
    latest  = df.iloc[-1]
    prev    = df.iloc[-2]
    day_ret = (latest["close"] - prev["close"]) / prev["close"] * 100

    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.metric("Close Price", f"${latest['close']:.2f}",
                  delta=f"{day_ret:+.2f}%")
    with k2:
        if not feat.empty:
            rsi_val = feat["RSI_14"].iloc[-1]
            label   = "Overbought" if rsi_val > 70 else ("Oversold" if rsi_val < 30 else "Neutral")
            st.metric("RSI (14)", f"{rsi_val:.1f}", delta=label)
    with k3:
        if not feat.empty:
            st.metric("MACD", f"{feat['MACD'].iloc[-1]:.4f}",
                      delta=f"Signal: {feat['MACD_Signal'].iloc[-1]:.4f}")
    with k4:
        if prediction:
            direction = prediction["predicted_direction"]
            color     = "normal" if direction == "UP" else "inverse"
            st.metric("Prediction", direction,
                      delta=f"Return: {prediction['predicted_return']:.4f}")
        else:
            st.metric("Prediction", "API offline", delta="Start FastAPI server")
    with k5:
        if not feat.empty:
            bb_pos = feat["BB_Position"].iloc[-1]
            st.metric("BB Position", f"{bb_pos:.2f}",
                      delta="Above mid" if bb_pos > 0.5 else "Below mid")

st.divider()

# ── Price Chart ───────────────────────────────────────────────────────────────
if not df.empty and not feat.empty:
    rows   = 3 if show_volume else 2
    specs  = [[{"secondary_y": False}]] * rows
    heights = [0.55, 0.25, 0.20] if show_volume else [0.65, 0.35]

    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=heights,
        specs=specs,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name="OHLCV",
        increasing_line_color="#3fb950",
        decreasing_line_color="#f85149",
    ), row=1, col=1)

    # SMA lines
    fig.add_trace(go.Scatter(
        x=feat.index, y=feat["SMA_20"], name="SMA 20",
        line=dict(color="#58a6ff", width=1.2), opacity=0.85
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=feat.index, y=feat["SMA_50"], name="SMA 50",
        line=dict(color="#f0883e", width=1.2, dash="dot"), opacity=0.85
    ), row=1, col=1)

    # Bollinger Bands
    if show_bb:
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["BB_Upper"], name="BB Upper",
            line=dict(color="rgba(139,233,253,0.4)", width=1),
            showlegend=True,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["BB_Lower"], name="BB Lower",
            fill="tonexty", fillcolor="rgba(139,233,253,0.05)",
            line=dict(color="rgba(139,233,253,0.4)", width=1),
        ), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(
        x=feat.index, y=feat["RSI_14"], name="RSI",
        line=dict(color="#bc8cff", width=1.5)
    ), row=2, col=1)
    for level, color in [(70, "rgba(248,81,73,0.3)"), (30, "rgba(63,185,80,0.3)")]:
        fig.add_hline(y=level, line_dash="dash",
                      line_color=color, row=2, col=1)

    # Volume
    if show_volume:
        colors = ["#3fb950" if df["close"].iloc[i] >= df["open"].iloc[i]
                  else "#f85149" for i in range(len(df))]
        fig.add_trace(go.Bar(
            x=df.index, y=df["volume"], name="Volume",
            marker_color=colors, opacity=0.7,
        ), row=3, col=1)

    fig.update_layout(
        height=620,
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        legend=dict(orientation="h", y=1.02, x=0),
        xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#21262d")
    fig.update_xaxes(showgrid=False)

    st.plotly_chart(fig, use_container_width=True)

# ── Model Benchmark ───────────────────────────────────────────────────────────
st.subheader("📊 Model Benchmark — XGBoost vs ARIMA")

if metrics:
    col_a, col_x, col_delta = st.columns(3)
    with col_a:
        st.markdown("**ARIMA Baseline**")
        st.metric("RMSE", f"{metrics['arima']['rmse']:.6f}")
        st.metric("MAE",  f"{metrics['arima']['mae']:.6f}")
    with col_x:
        st.markdown("**XGBoost**")
        st.metric("RMSE", f"{metrics['xgb']['rmse']:.6f}")
        st.metric("MAE",  f"{metrics['xgb']['mae']:.6f}")
    with col_delta:
        st.markdown("**Improvement**")
        rdelta = metrics["improvement"]["rmse_delta"]
        mdelta = metrics["improvement"]["mae_delta"]
        st.metric("RMSE Δ", f"{rdelta:.6f}", delta="XGBoost wins" if rdelta > 0 else "ARIMA wins")
        st.metric("MAE Δ",  f"{mdelta:.6f}", delta="XGBoost wins" if mdelta > 0 else "ARIMA wins")
else:
    st.info("📡 Model metrics unavailable — ensure FastAPI server is running or run training first.")

# ── Anomaly Detection ─────────────────────────────────────────────────────────
st.subheader("⚠️ Anomaly Detection")

if not df.empty:
    returns    = df["close"].pct_change().dropna()
    rolling_mu = returns.rolling(20).mean()
    rolling_sd = returns.rolling(20).std()
    z_scores   = (returns - rolling_mu) / (rolling_sd + 1e-10)
    mask       = z_scores.abs() > z_thresh
    anom_dates = z_scores.index[mask]

    anom_df = pd.DataFrame({
        "Date":    anom_dates,
        "Close":   df.loc[anom_dates, "close"].round(2).values,
        "Z-Score": z_scores[mask].round(3).values,
        "Type":    ["Spike ↑" if z > 0 else "Drop ↓" for z in z_scores[mask]],
    })

    col_anom1, col_anom2 = st.columns([1, 2])
    with col_anom1:
        st.metric("Anomalies Detected", len(anom_df), delta=f"Z > {z_thresh}σ")
        if not anom_df.empty:
            st.dataframe(anom_df, use_container_width=True, hide_index=True)

    with col_anom2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df.index, y=df["close"], name="Close",
            line=dict(color="#58a6ff", width=1.5),
        ))
        if not anom_df.empty:
            anom_closes = df.loc[anom_dates, "close"]
            fig2.add_trace(go.Scatter(
                x=anom_dates, y=anom_closes,
                mode="markers", name="Anomaly",
                marker=dict(color="#f85149", size=10, symbol="x"),
            ))
        fig2.update_layout(
            height=280, template="plotly_dark",
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=True,
        )
        st.plotly_chart(fig2, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("FinSight | ETL → Features → XGBoost + ARIMA → FastAPI → Streamlit")
