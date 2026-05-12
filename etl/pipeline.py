"""
FinSight ETL Pipeline
---------------------
Ingests real-time market data via yfinance API into a structured SQLite database.
Includes schema validation, error handling for failed records, and ingestion logging.
"""

import os
import logging
import sqlite3
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import yfinance as yf
from sqlalchemy import (
    create_engine, Column, String, Float, Integer,
    DateTime, Boolean, Text, inspect
)
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.exc import IntegrityError

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "etl.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ── ORM Models ───────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


class OHLCVRecord(Base):
    """Validated OHLCV price record."""
    __tablename__ = "ohlcv"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    ticker    = Column(String(10), nullable=False, index=True)
    date      = Column(DateTime, nullable=False, index=True)
    open      = Column(Float, nullable=False)
    high      = Column(Float, nullable=False)
    low       = Column(Float, nullable=False)
    close     = Column(Float, nullable=False)
    volume    = Column(Float, nullable=False)
    ingested_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<OHLCV {self.ticker} {self.date.date()} close={self.close}>"


class FailedRecord(Base):
    """Quarantine table — stores records that failed validation."""
    __tablename__ = "failed_records"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    ticker      = Column(String(10))
    date        = Column(String(30))
    raw_data    = Column(Text)
    reason      = Column(Text, nullable=False)
    failed_at   = Column(DateTime, default=datetime.utcnow)


class IngestionLog(Base):
    """Audit log for each ingestion run."""
    __tablename__ = "ingestion_log"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    run_id          = Column(String(50), nullable=False)
    ticker          = Column(String(10), nullable=False)
    records_fetched = Column(Integer, default=0)
    records_saved   = Column(Integer, default=0)
    records_failed  = Column(Integer, default=0)
    status          = Column(String(20), default="pending")   # success | partial | failed
    error_msg       = Column(Text)
    started_at      = Column(DateTime, default=datetime.utcnow)
    finished_at     = Column(DateTime)


# ── Schema Validator ──────────────────────────────────────────────────────────
@dataclass
class ValidationResult:
    valid: bool
    reason: str = ""


REQUIRED_COLUMNS = {"Open", "High", "Low", "Close", "Volume"}
PRICE_FLOOR      = 0.0
VOLUME_FLOOR     = 0


def validate_record(row: pd.Series, ticker: str) -> ValidationResult:
    """
    Apply schema + business-rule validation to a single OHLCV row.
    Returns ValidationResult(valid=False, reason=...) on first failure.
    """
    # 1. Required fields present
    for col in REQUIRED_COLUMNS:
        if col not in row or pd.isna(row[col]):
            return ValidationResult(False, f"Missing or null field: {col}")

    # 2. Prices must be positive
    for price_col in ("Open", "High", "Low", "Close"):
        if row[price_col] <= PRICE_FLOOR:
            return ValidationResult(False, f"{price_col} must be > 0, got {row[price_col]}")

    # 3. Volume must be non-negative
    if row["Volume"] < VOLUME_FLOOR:
        return ValidationResult(False, f"Negative volume: {row['Volume']}")

    # 4. High >= Low
    if row["High"] < row["Low"]:
        return ValidationResult(False, f"High ({row['High']}) < Low ({row['Low']})")

    # 5. Close within [Low, High] range
    if not (row["Low"] <= row["Close"] <= row["High"]):
        return ValidationResult(
            False,
            f"Close ({row['Close']}) outside [Low={row['Low']}, High={row['High']}]"
        )

    return ValidationResult(True)


# ── ETL Pipeline ──────────────────────────────────────────────────────────────
class FinSightETL:
    """
    Orchestrates: Fetch → Validate → Load → Log
    Failed records are quarantined, not dropped silently.
    """

    def __init__(self, db_url: str = "sqlite:///data/finsight.db"):
        self.engine = create_engine(db_url, echo=False)
        Base.metadata.create_all(self.engine)
        logger.info("Database initialised at %s", db_url)

    # ── Public API ────────────────────────────────────────────────────────────
    def ingest(
        self,
        tickers: list[str],
        period: str = "1y",
        interval: str = "1d",
    ) -> dict:
        """
        Main entry point. Ingests one or more tickers.
        Returns summary dict with counts per ticker.
        """
        run_id  = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
        summary = {}

        for ticker in tickers:
            ticker = ticker.upper()
            logger.info("── Ingesting %s (run=%s) ──", ticker, run_id)
            result = self._ingest_ticker(ticker, period, interval, run_id)
            summary[ticker] = result

        logger.info("Ingestion complete. Summary: %s", summary)
        return summary

    # ── Internal ──────────────────────────────────────────────────────────────
    def _ingest_ticker(
        self, ticker: str, period: str, interval: str, run_id: str
    ) -> dict:
        started_at = datetime.utcnow()
        log_entry  = IngestionLog(
            run_id=run_id, ticker=ticker, started_at=started_at
        )

        with Session(self.engine) as session:
            session.add(log_entry)
            session.commit()
            log_id = log_entry.id

        fetched = failed = saved = 0
        error_msg = None

        try:
            df = self._fetch(ticker, period, interval)
            fetched = len(df)
            logger.info("%s: fetched %d rows", ticker, fetched)

            saved, failed = self._validate_and_load(df, ticker, session_factory=Session)

            status = "success" if failed == 0 else "partial"

        except Exception as exc:
            logger.error("%s: ingestion failed — %s", ticker, exc)
            error_msg = str(exc)
            status    = "failed"

        finally:
            finished_at = datetime.utcnow()
            with Session(self.engine) as session:
                log_entry = session.get(IngestionLog, log_id)
                if log_entry:
                    log_entry.records_fetched = fetched
                    log_entry.records_saved   = saved
                    log_entry.records_failed  = failed
                    log_entry.status          = status
                    log_entry.error_msg       = error_msg
                    log_entry.finished_at     = finished_at
                    session.commit()

        return {"fetched": fetched, "saved": saved, "failed": failed, "status": status}

    def _fetch(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        """Download OHLCV data via yfinance. Raises on empty response."""
        data = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        if data.empty:
            raise ValueError(f"yfinance returned empty DataFrame for {ticker}")
        # Flatten MultiIndex columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data

    def _validate_and_load(
        self, df: pd.DataFrame, ticker: str, session_factory
    ) -> tuple[int, int]:
        """Validate each row; persist valid rows, quarantine failures."""
        saved = failed = 0

        with session_factory(self.engine) as session:
            for date, row in df.iterrows():
                vr = validate_record(row, ticker)

                if not vr.valid:
                    failed += 1
                    logger.warning(
                        "%s | %s | FAILED VALIDATION: %s", ticker, date, vr.reason
                    )
                    session.add(FailedRecord(
                        ticker   = ticker,
                        date     = str(date),
                        raw_data = row.to_json(),
                        reason   = vr.reason,
                    ))
                    continue

                try:
                    session.add(OHLCVRecord(
                        ticker = ticker,
                        date   = date.to_pydatetime() if hasattr(date, "to_pydatetime") else date,
                        open   = float(row["Open"]),
                        high   = float(row["High"]),
                        low    = float(row["Low"]),
                        close  = float(row["Close"]),
                        volume = float(row["Volume"]),
                    ))
                    saved += 1

                except IntegrityError:
                    session.rollback()
                    logger.debug("Duplicate skipped: %s %s", ticker, date)

            session.commit()

        logger.info("%s: saved=%d  failed=%d", ticker, saved, failed)
        return saved, failed

    # ── Utility ───────────────────────────────────────────────────────────────
    def get_ohlcv(self, ticker: str, limit: int = 500) -> pd.DataFrame:
        """Read back validated OHLCV from DB into a DataFrame."""
        with Session(self.engine) as session:
            rows = (
                session.query(OHLCVRecord)
                .filter(OHLCVRecord.ticker == ticker.upper())
                .order_by(OHLCVRecord.date)
                .limit(limit)
                .all()
            )
        if not rows:
            return pd.DataFrame()

        records = [
            {
                "date": r.date, "open": r.open, "high": r.high,
                "low": r.low, "close": r.close, "volume": r.volume,
            }
            for r in rows
        ]
        df = pd.DataFrame(records).set_index("date")
        df.index = pd.to_datetime(df.index)
        return df

    def get_ingestion_logs(self) -> pd.DataFrame:
        """Return the full audit log as a DataFrame."""
        with Session(self.engine) as session:
            rows = session.query(IngestionLog).order_by(IngestionLog.started_at.desc()).all()
        return pd.DataFrame([r.__dict__ for r in rows]).drop(columns=["_sa_instance_state"], errors="ignore")

    def get_failed_records(self) -> pd.DataFrame:
        """Return all quarantined records."""
        with Session(self.engine) as session:
            rows = session.query(FailedRecord).all()
        return pd.DataFrame([r.__dict__ for r in rows]).drop(columns=["_sa_instance_state"], errors="ignore")


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "finsight.db")
    etl = FinSightETL(db_url=f"sqlite:///{DB_PATH}")

    summary = etl.ingest(["AAPL", "MSFT", "GOOGL"], period="1y")
    print("\n── Ingestion Summary ──")
    for ticker, res in summary.items():
        print(f"  {ticker}: {res}")

    print("\n── Sample AAPL rows ──")
    df = etl.get_ohlcv("AAPL", limit=5)
    print(df)

    print("\n── Ingestion Log ──")
    print(etl.get_ingestion_logs()[["ticker", "records_fetched", "records_saved", "records_failed", "status"]])
