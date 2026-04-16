"""
pipelines/prediction_pipeline.py
Real-time prediction pipeline: fetch latest data → features → predict → signal.
"""

import json
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from data.data_ingestion import DataIngestionPipeline
from features.feature_engineering import FeatureEngineer
from models.ml_models import XGBoostModel, LightGBMModel
from models.ensemble import EnsembleModel
from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("prediction_pipeline")

# Project root: pipelines/ -> parent -> project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_model_path(raw_path: Optional[str]) -> Optional[Path]:
    """
    Normalise a model path stored in the run JSON.

    The JSON files are written with str(Path(...)) which uses the OS separator
    at training time.  When models are trained on Windows and loaded on Linux
    (Docker) the stored paths contain backslashes, e.g.:
        "models\\saved\\xgb_reg_20260416_010305.pkl"

    This helper:
      1. Replaces every backslash with a forward slash.
      2. Strips any leading slash so the path stays relative.
      3. Resolves the result against the project root so the absolute path
         is always correct regardless of the current working directory.

    Returns None when raw_path is None (e.g. lstm_reg not trained).
    """
    if raw_path is None:
        return None

    # Convert Windows backslashes to forward slashes and make a pure-posix path
    normalized = raw_path.replace("\\", "/").lstrip("/")
    resolved   = _PROJECT_ROOT / normalized

    if not resolved.exists():
        raise FileNotFoundError(
            f"Model file not found: {resolved}\n"
            f"  (original path in JSON: {raw_path!r})\n"
            f"  (project root: {_PROJECT_ROOT})"
        )
    return resolved


class PredictionPipeline:
    """
    Loads trained models and generates live predictions.

    Usage:
        pipeline = PredictionPipeline()
        result = pipeline.predict("AAPL")
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg      = get_config(config_path)
        # Resolve model_dir from project root so it works from any CWD
        _raw_dir      = self.cfg["training"]["model_dir"]
        self.model_dir = (_PROJECT_ROOT / _raw_dir).resolve()
        self.fe        = FeatureEngineer(config_path)
        self.data_pipe = DataIngestionPipeline(config_path)
        self.ensemble  = EnsembleModel(config_path)

        # Loaded model cache
        self._xgb_reg  : Optional[XGBoostModel]    = None
        self._lgb_reg  : Optional[LightGBMModel]   = None
        self._xgb_cls  : Optional[XGBoostModel]    = None
        self._lgb_cls  : Optional[LightGBMModel]   = None
        self._metadata : Optional[Dict]             = None

    # ================================================================== #

    def load_models(self, run_id: Optional[str] = None) -> "PredictionPipeline":
        """
        Load the latest (or a specified) trained model set.

        Args:
            run_id: Specific run ID to load; defaults to the most recently
                    modified run_*.json file in model_dir.
        """
        meta_files = sorted(
            self.model_dir.glob("run_*.json"),
            key=lambda p: p.stat().st_mtime,
        )
        if not meta_files:
            raise FileNotFoundError(
                f"No trained models found in {self.model_dir}. "
                "Run the training pipeline first: python main.py train --ticker AAPL"
            )

        meta_path = (
            self.model_dir / f"run_{run_id}.json" if run_id else meta_files[-1]
        )

        with open(meta_path) as f:
            self._metadata = json.load(f)

        paths = self._metadata["model_paths"]

        # FIX: use _resolve_model_path to handle Windows backslash paths
        # stored in JSON files that were generated on Windows.
        self._xgb_reg = XGBoostModel(task="regression").load(
            str(_resolve_model_path(paths["xgb_reg"]))
        )
        self._lgb_reg = LightGBMModel(task="regression").load(
            str(_resolve_model_path(paths["lgb_reg"]))
        )
        self._xgb_cls = XGBoostModel(task="classification").load(
            str(_resolve_model_path(paths["xgb_cls"]))
        )
        self._lgb_cls = LightGBMModel(task="classification").load(
            str(_resolve_model_path(paths["lgb_cls"]))
        )

        # Restore the feature set selected during training
        self.fe.selected_features = self._metadata.get("selected_features")

        logger.info(f"Models loaded from run: {self._metadata['run_id']}")
        return self

    # ================================================================== #

    def predict(
        self,
        ticker: str,
        period: str = "1y",
        force_refresh: bool = False,
    ) -> Dict:
        """
        Generate next-day prediction for a ticker.

        Returns:
            {
                ticker, date, current_price,
                predicted_price, trend, signal, confidence,
                expected_return_pct, direction_probability,
                signal_strength, risk_score, model_version, latency_ms
            }
        """
        if self._xgb_reg is None:
            raise RuntimeError("Call load_models() before predict()")

        t0 = time.time()

        # Fetch & engineer features
        df_raw  = self.data_pipe.fetch(ticker, period, force_refresh=force_refresh)
        df_feat = self.fe.build_features(df_raw)
        feature_cols = (
            self._metadata.get("selected_features")
            or self.fe.get_feature_columns(df_feat)
        )

        current_price = float(df_raw["Close"].iloc[-1])
        last_date     = df_feat.index[-1]

        existing_cols = [c for c in feature_cols if c in df_feat.columns]
        X    = df_feat[existing_cols].values
        X_sc = self.fe.scale_features(X, fit=False)   # never refit on live data
        x_live = X_sc[[-1]]

        # Ensemble regression
        xgb_price      = float(self._xgb_reg.predict(x_live)[0])
        lgb_price      = float(self._lgb_reg.predict(x_live)[0])
        ensemble_price = self.ensemble.predict_weighted(
            None, np.array([xgb_price]), np.array([lgb_price])
        )[0]

        # Direction probability
        xgb_prob       = float(self._xgb_cls.predict_proba(x_live)[0])
        lgb_prob       = float(self._lgb_cls.predict_proba(x_live)[0])
        direction_prob = (xgb_prob + lgb_prob) / 2

        # Confidence = agreement between the two models
        price_spread = abs(xgb_price - lgb_price) / (current_price + 1e-9)
        prob_spread  = abs(xgb_prob  - lgb_prob)
        confidence   = max(0.0, 1.0 - price_spread * 10 - prob_spread)

        risk_score   = self._compute_risk_score(df_feat)

        signal_info  = self.ensemble.generate_signal(
            pred_price=ensemble_price,
            current_price=current_price,
            pred_direction=direction_prob,
            confidence=confidence,
            risk_score=risk_score,
        )

        latency = int((time.time() - t0) * 1000)

        result = {
            "ticker":               ticker,
            "date":                 str(last_date.date() if hasattr(last_date, "date") else last_date),
            "current_price":        round(current_price, 4),
            "predicted_price":      signal_info["predicted_price"],
            "trend":                "UP" if direction_prob > 0.5 else "DOWN",
            "signal":               signal_info["signal"],
            "confidence":           signal_info["confidence"],
            "expected_return_pct":  signal_info["expected_return"],
            "direction_probability":signal_info["direction_probability"],
            "signal_strength":      signal_info["signal_strength"],
            "risk_score":           round(float(risk_score), 4),
            "model_version":        self._metadata.get("run_id", "unknown"),
            "latency_ms":           latency,
        }

        logger.info(
            f"[{ticker}] {result['signal']} | price={ensemble_price:.2f} "
            f"| dir={direction_prob:.2f} | conf={confidence:.2f} | {latency}ms"
        )
        return result

    # ------------------------------------------------------------------ #

    def predict_batch(self, tickers: List[str]) -> List[Dict]:
        """Predict for multiple tickers."""
        results = []
        for t in tickers:
            try:
                results.append(self.predict(t))
            except Exception as e:
                logger.error(f"[{t}] Prediction failed: {e}")
                results.append({"ticker": t, "error": str(e)})
        return results

    # ------------------------------------------------------------------ #

    def _compute_risk_score(self, df: pd.DataFrame) -> float:
        """
        Composite risk score [0 = low, 1 = high] based on:
          - 20-day return volatility
          - RSI extremes (overbought / oversold)
          - ATR relative to price
        """
        score = 0.0

        if "Returns" in df.columns:
            vol = df["Returns"].rolling(20).std().iloc[-1]
            score += min(vol * 100, 0.4)

        if "RSI" in df.columns:
            rsi = df["RSI"].iloc[-1]
            if rsi > 75 or rsi < 25:
                score += 0.3

        if "ATR_Pct" in df.columns:
            atr_pct = df["ATR_Pct"].iloc[-1]
            score += min(atr_pct * 10, 0.3)

        return min(score, 1.0)
