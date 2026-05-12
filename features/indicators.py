"""
FinSight Feature Engineering
-----------------------------
Computes 15+ financial indicators from validated OHLCV data.
All features are returned as a DataFrame — ready for model training or API serving.

Indicators implemented:
  Trend  : SMA_20, SMA_50, EMA_20, MACD, MACD_Signal, MACD_Hist
  Momentum: RSI_14, Stochastic_%K, Stochastic_%D, ROC_10, Williams_%R
  Volatility: Bollinger_Upper/Middle/Lower, ATR_14, BB_Width, BB_Position
  Volume : OBV, VWAP_approx, Volume_SMA_20, Volume_Ratio
  Target : Return_1d (next-day log return for supervised learning)
"""

import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from etl.pipeline import FinSightETL


# ── Individual indicator functions ───────────────────────────────────────────

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta   = close.diff()
    gain    = delta.clip(lower=0).rolling(period).mean()
    loss    = (-delta.clip(upper=0)).rolling(period).mean()
    rs      = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = ema(close, fast)
    ema_slow   = ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram

def bollinger_bands(close: pd.Series, period=20, std_dev=2):
    mid   = sma(close, period)
    std   = close.rolling(period).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    width = (upper - lower) / mid
    pos   = (close - lower) / (upper - lower + 1e-10)
    return upper, mid, lower, width, pos

def atr(high: pd.Series, low: pd.Series, close: pd.Series, period=14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k_period=14, d_period=3):
    lowest_low   = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)
    d = k.rolling(d_period).mean()
    return k, d

def roc(close: pd.Series, period=10) -> pd.Series:
    return ((close - close.shift(period)) / close.shift(period)) * 100

def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period=14) -> pd.Series:
    highest_high = high.rolling(period).max()
    lowest_low   = low.rolling(period).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low + 1e-10)

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff())
    direction.iloc[0] = 0
    return (direction * volume).cumsum()

def vwap_approx(high: pd.Series, low: pd.Series, close: pd.Series,
                volume: pd.Series, period=20) -> pd.Series:
    """Rolling VWAP approximation using period window."""
    typical_price = (high + low + close) / 3
    return (typical_price * volume).rolling(period).sum() / volume.rolling(period).sum()


# ── Main feature builder ──────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input : OHLCV DataFrame with columns [open, high, low, close, volume]
            indexed by datetime.
    Output: DataFrame with all 15+ features + target column, NaN rows dropped.
    """
    feat = df.copy()
    close  = feat["close"]
    high   = feat["high"]
    low    = feat["low"]
    volume = feat["volume"]

    # ── Trend ─────────────────────────────────────────────────────────────────
    feat["SMA_20"]         = sma(close, 20)
    feat["SMA_50"]         = sma(close, 50)
    feat["EMA_20"]         = ema(close, 20)
    macd_l, macd_s, macd_h = macd(close)
    feat["MACD"]           = macd_l
    feat["MACD_Signal"]    = macd_s
    feat["MACD_Hist"]      = macd_h

    # ── Momentum ─────────────────────────────────────────────────────────────
    feat["RSI_14"]         = rsi(close)
    stoch_k, stoch_d       = stochastic(high, low, close)
    feat["Stoch_K"]        = stoch_k
    feat["Stoch_D"]        = stoch_d
    feat["ROC_10"]         = roc(close)
    feat["Williams_R"]     = williams_r(high, low, close)

    # ── Volatility ────────────────────────────────────────────────────────────
    bb_u, bb_m, bb_l, bb_w, bb_p = bollinger_bands(close)
    feat["BB_Upper"]       = bb_u
    feat["BB_Middle"]      = bb_m
    feat["BB_Lower"]       = bb_l
    feat["BB_Width"]       = bb_w
    feat["BB_Position"]    = bb_p
    feat["ATR_14"]         = atr(high, low, close)

    # ── Volume ────────────────────────────────────────────────────────────────
    feat["OBV"]            = obv(close, volume)
    feat["VWAP_20"]        = vwap_approx(high, low, close, volume)
    feat["Volume_SMA_20"]  = sma(volume, 20)
    feat["Volume_Ratio"]   = volume / feat["Volume_SMA_20"]

    # ── Target: next-day log return ───────────────────────────────────────────
    feat["Return_1d"]      = np.log(close.shift(-1) / close)

    # Drop rows with NaN (warm-up period for rolling windows + last row)
    feat.dropna(inplace=True)

    return feat


def detect_anomalies_api(df: pd.DataFrame, z_threshold=2.5) -> pd.DataFrame:
    """Public version of anomaly detection for API use."""
    returns    = df["close"].pct_change().dropna()
    rolling_mu = returns.rolling(20).mean()
    rolling_sd = returns.rolling(20).std()
    z_scores   = (returns - rolling_mu) / (rolling_sd + 1e-10)
    mask       = z_scores.abs() > z_threshold
    anomalies  = df.loc[mask.index[mask]].copy()
    anomalies["z_score"] = z_scores[mask]
    return anomalies


FEATURE_COLS = [
    "SMA_20", "SMA_50", "EMA_20",
    "MACD", "MACD_Signal", "MACD_Hist",
    "RSI_14", "Stoch_K", "Stoch_D", "ROC_10", "Williams_R",
    "BB_Upper", "BB_Middle", "BB_Lower", "BB_Width", "BB_Position",
    "ATR_14", "OBV", "VWAP_20", "Volume_SMA_20", "Volume_Ratio",
]
TARGET_COL = "Return_1d"


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "finsight.db")
    etl     = FinSightETL(db_url=f"sqlite:///{DB_PATH}")

    df   = etl.get_ohlcv("AAPL")
    feat = build_features(df)

    print(f"Features shape : {feat.shape}")
    print(f"Feature columns: {FEATURE_COLS}")
    print(f"\nSample (last 3 rows):\n{feat[FEATURE_COLS[:6]].tail(3).round(4)}")
    print(f"\nTarget stats:\n{feat[TARGET_COL].describe().round(6)}")
