"""
Seed realistic synthetic OHLCV data into SQLite.
Run once before feature engineering / model training.
"""

import os, sys
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from etl.pipeline import FinSightETL, OHLCVRecord
from sqlalchemy.orm import Session

TICKERS = ["AAPL", "MSFT", "GOOGL"]
DAYS    = 504
SEED    = 42

def generate_ohlcv(ticker: str, start_price: float, n: int = DAYS) -> pd.DataFrame:
    np.random.seed(SEED)
    returns = np.random.normal(0.0004, 0.018, n)
    close   = start_price * np.cumprod(1 + returns)
    noise   = np.abs(np.random.normal(0, 0.008, n))
    high    = close * (1 + noise)
    low     = close * (1 - noise)
    open_   = low + np.random.uniform(0, 1, n) * (high - low)
    volume  = np.random.randint(30_000_000, 120_000_000, n).astype(float)
    dates   = pd.bdate_range(end=datetime.today(), periods=n)
    return pd.DataFrame({
        "ticker": ticker, "date": dates,
        "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })

if __name__ == "__main__":
    DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "finsight.db")
    DB_PATH = DB_PATH.replace("\\", "/")   # Windows fix
    etl     = FinSightETL(db_url=f"sqlite:///{DB_PATH}")

    start_prices = {"AAPL": 165.0, "MSFT": 310.0, "GOOGL": 140.0}

    with Session(etl.engine) as session:
        session.query(OHLCVRecord).delete()
        session.commit()
        total = 0
        for ticker, sp in start_prices.items():
            df = generate_ohlcv(ticker, sp)
            for _, row in df.iterrows():
                session.add(OHLCVRecord(
                    ticker = row["ticker"],
                    date   = row["date"].to_pydatetime(),
                    open   = round(row["open"],  4),
                    high   = round(row["high"],  4),
                    low    = round(row["low"],   4),
                    close  = round(row["close"], 4),
                    volume = row["volume"],
                ))
                total += 1
        session.commit()
        print(f"Seeded {total} records across {len(start_prices)} tickers.")

    for ticker in TICKERS:
        df = etl.get_ohlcv(ticker, limit=3)
        print(f"\n{ticker} sample:\n{df.round(2)}")