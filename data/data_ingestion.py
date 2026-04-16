"""
data/data_ingestion.py - Production-grade stock data pipeline
Fetches, validates, cleans, and stores OHLCV data.
"""

import time
import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("data_ingestion")


class DataValidationError(Exception):
    """Raised when data fails validation checks."""
    pass


class DataIngestionPipeline:
    """
    End-to-end data ingestion pipeline:
      1. Fetch from yfinance with retry
      2. Validate schema + quality
      3. Detect and handle anomalies
      4. Save raw + processed copies
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.raw_dir = Path(self.cfg["data"]["raw_dir"])
        self.processed_dir = Path(self.cfg["data"]["processed_dir"])
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.validation_cfg = self.cfg["data"]["validation"]

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def fetch(
        self,
        ticker: str,
        period: str = "5y",
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch stock data with caching.

        Args:
            ticker: Stock ticker symbol (e.g. 'AAPL')
            period:  yfinance period string ('1y', '5y', 'max', …)
            interval: Data frequency ('1d', '1h', '5m', …)
            force_refresh: Bypass cache and re-download

        Returns:
            Validated, cleaned OHLCV DataFrame
        """
        ticker = ticker.upper().strip()
        cache_path = self._cache_path(ticker, period, interval)

        if not force_refresh and self._cache_valid(cache_path):
            logger.info(f"[{ticker}] Loading from cache: {cache_path}")
            df = pd.read_parquet(cache_path)
            return df

        logger.info(f"[{ticker}] Fetching {period} @ {interval} from yfinance …")
        df = self._download_with_retry(ticker, period, interval)

        # Validate
        df = self._validate(ticker, df)

        # Anomaly detection + cleaning
        df = self._handle_anomalies(ticker, df)

        # Persist
        self._save_raw(ticker, df)
        df = self._add_derived_columns(df)
        df.to_parquet(cache_path)
        logger.info(f"[{ticker}] Saved {len(df)} rows → {cache_path}")

        return df

    def fetch_multiple(
        self, tickers: List[str], period: str = "5y"
    ) -> dict:
        """Fetch multiple tickers, returns {ticker: DataFrame}."""
        results = {}
        for t in tickers:
            try:
                results[t] = self.fetch(t, period)
            except Exception as e:
                logger.error(f"[{t}] Failed: {e}")
        return results

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def _download_with_retry(
        self, ticker: str, period: str, interval: str
    ) -> pd.DataFrame:
        """Download from yfinance with exponential back-off retry."""
        ticker_obj = yf.Ticker(ticker)
        df = ticker_obj.history(period=period, interval=interval, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError(f"Empty response for {ticker}")
        return df

    def _validate(self, ticker: str, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run schema and quality checks.
        Raises DataValidationError on critical failures.
        """
        # Required columns
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(df.columns)
        if missing:
            raise DataValidationError(f"[{ticker}] Missing columns: {missing}")

        # Minimum rows
        if len(df) < self.validation_cfg["min_rows"]:
            raise DataValidationError(
                f"[{ticker}] Only {len(df)} rows (min={self.validation_cfg['min_rows']})"
            )

        # Missing value threshold
        missing_pct = df[list(required)].isnull().mean().max()
        if missing_pct > self.validation_cfg["max_missing_pct"]:
            raise DataValidationError(
                f"[{ticker}] Missing data {missing_pct:.1%} exceeds threshold"
            )

        # Non-negative prices / volumes
        for col in ["Open", "High", "Low", "Close"]:
            if (df[col] <= 0).any():
                logger.warning(f"[{ticker}] Non-positive values in {col}; dropping rows")
                df = df[df[col] > 0]

        # OHLC logical consistency
        bad = (df["High"] < df["Low"]) | (df["Close"] > df["High"] * 1.01) | (df["Close"] < df["Low"] * 0.99)
        if bad.sum() > 0:
            logger.warning(f"[{ticker}] {bad.sum()} OHLC inconsistency rows dropped")
            df = df[~bad]

        logger.info(f"[{ticker}] Validation passed — {len(df)} rows")
        return df

    def _handle_anomalies(self, ticker: str, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalous price/volume spikes via z-score and cap/drop them.
        """
        thresh = self.validation_cfg["anomaly_std_threshold"]
        anomaly_report = {}

        for col in ["Close", "Volume"]:
            zscore = (df[col] - df[col].rolling(30, min_periods=5).mean()) / (
                df[col].rolling(30, min_periods=5).std() + 1e-9
            )
            anomalies = zscore.abs() > thresh
            n_anom = anomalies.sum()
            if n_anom > 0:
                anomaly_report[col] = n_anom
                # Interpolate anomalies
                df.loc[anomalies, col] = np.nan
                df[col] = df[col].interpolate(method="time")

        if anomaly_report:
            logger.warning(f"[{ticker}] Anomalies fixed: {anomaly_report}")

        # Forward-fill remaining NaNs, then back-fill
        df.ffill(inplace=True)
        df.bfill(inplace=True)

        return df

    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic derived columns used everywhere downstream."""
        df = df.copy()
        df["Returns"] = df["Close"].pct_change()
        df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))
        df["HL_Pct"] = (df["High"] - df["Low"]) / df["Close"]
        df["CO_Pct"] = (df["Close"] - df["Open"]) / df["Open"]
        df.dropna(subset=["Returns"], inplace=True)
        return df

    def _cache_path(self, ticker: str, period: str, interval: str) -> Path:
        key = hashlib.md5(f"{ticker}_{period}_{interval}".encode()).hexdigest()[:8]
        return self.processed_dir / f"{ticker}_{period}_{interval}_{key}.parquet"

    def _cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        ttl_hours = self.cfg["data"]["cache_ttl_hours"]
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return datetime.now() - mtime < timedelta(hours=ttl_hours)

    def _save_raw(self, ticker: str, df: pd.DataFrame) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_path = self.raw_dir / f"{ticker}_raw_{ts}.csv"
        df.to_csv(raw_path)
        logger.debug(f"[{ticker}] Raw saved → {raw_path}")


# ------------------------------------------------------------------ #
# Convenience function                                                 #
# ------------------------------------------------------------------ #

def get_stock_data(
    ticker: str,
    period: str = "5y",
    interval: str = "1d",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """One-liner API for fetching stock data."""
    pipeline = DataIngestionPipeline()
    return pipeline.fetch(ticker, period, interval, force_refresh)
