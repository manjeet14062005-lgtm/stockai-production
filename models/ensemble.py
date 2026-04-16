"""
models/ensemble.py - Weighted / stacking ensemble of LSTM + XGBoost + LightGBM.
"""

import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("ensemble")


class EnsembleModel:
    """
    Combines predictions from LSTM, XGBoost, and LightGBM.

    Supports two modes:
      - 'weighted': fixed weight averaging
      - 'stacking': train a meta-learner on OOF predictions
    """

    def __init__(self, config_path: str = "configs/config.yaml", task: str = "regression"):
        self.cfg = get_config(config_path)
        self.ensemble_cfg = self.cfg["models"]["ensemble"]
        self.model_dir = Path(self.cfg["training"]["model_dir"])
        self.task = task
        self.weights = self.ensemble_cfg["weights"]
        self.meta_model = None

    # ------------------------------------------------------------------ #

    def predict_weighted(
        self,
        preds_lstm: Optional[np.ndarray],
        preds_xgb: Optional[np.ndarray],
        preds_lgb: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Weighted average of available model predictions.
        Handles missing models by redistributing weights.
        """
        available = []
        total_weight = 0.0

        if preds_lstm is not None:
            available.append((preds_lstm, self.weights["lstm"]))
            total_weight += self.weights["lstm"]
        if preds_xgb is not None:
            available.append((preds_xgb, self.weights["xgboost"]))
            total_weight += self.weights["xgboost"]
        if preds_lgb is not None:
            available.append((preds_lgb, self.weights["lightgbm"]))
            total_weight += self.weights["lightgbm"]

        if not available:
            raise ValueError("No model predictions provided")

        result = sum(p * (w / total_weight) for p, w in available)
        logger.debug(f"Weighted ensemble: {len(available)} models, total_w={total_weight:.2f}")
        return result

    # ------------------------------------------------------------------ #

    def fit_stacking(
        self,
        oof_lstm: Optional[np.ndarray],
        oof_xgb: Optional[np.ndarray],
        oof_lgb: Optional[np.ndarray],
        y_true: np.ndarray,
    ) -> "EnsembleModel":
        """
        Train a meta-learner on out-of-fold predictions.

        Args:
            oof_*: Out-of-fold predictions from each base model
            y_true: True labels
        """
        # Stack available OOF preds
        cols = [p for p in [oof_lstm, oof_xgb, oof_lgb] if p is not None]
        if len(cols) < 2:
            logger.warning("Need ≥2 models for stacking — falling back to weighted")
            return self

        meta_X = np.column_stack(cols)

        if self.task == "classification":
            self.meta_model = LogisticRegression(C=1.0, random_state=42)
        else:
            self.meta_model = Ridge(alpha=1.0)

        self.meta_model.fit(meta_X, y_true)
        logger.info(f"Stacking meta-learner trained on {meta_X.shape}")
        return self

    def predict_stacking(
        self,
        preds_lstm: Optional[np.ndarray],
        preds_xgb: Optional[np.ndarray],
        preds_lgb: Optional[np.ndarray],
    ) -> np.ndarray:
        """Predict using stacking meta-learner."""
        if self.meta_model is None:
            return self.predict_weighted(preds_lstm, preds_xgb, preds_lgb)

        cols = [p for p in [preds_lstm, preds_xgb, preds_lgb] if p is not None]
        meta_X = np.column_stack(cols)
        return self.meta_model.predict(meta_X)

    # ------------------------------------------------------------------ #

    def generate_signal(
        self,
        pred_price: float,
        current_price: float,
        pred_direction: float,
        confidence: float,
        risk_score: float = 0.5,
    ) -> Dict:
        """
        Convert model outputs into a BUY / SELL / HOLD trading signal.

        Args:
            pred_price: Predicted next-day close
            current_price: Current close price
            pred_direction: Probability of UP move [0, 1]
            confidence: Model confidence score [0, 1]
            risk_score: Risk indicator [0=low, 1=high]

        Returns:
            dict with signal, confidence, price_target, expected_return
        """
        expected_return = (pred_price - current_price) / (current_price + 1e-9)

        # Thresholds
        BUY_THRESHOLD = 0.6
        SELL_THRESHOLD = 0.4
        MIN_CONFIDENCE = 0.55
        MIN_RETURN = 0.003  # 0.3%

        signal = "HOLD"
        signal_strength = abs(expected_return)

        if (
            pred_direction > BUY_THRESHOLD
            and confidence > MIN_CONFIDENCE
            and expected_return > MIN_RETURN
            and risk_score < 0.7
        ):
            signal = "BUY"
        elif (
            pred_direction < SELL_THRESHOLD
            and confidence > MIN_CONFIDENCE
            and expected_return < -MIN_RETURN
        ):
            signal = "SELL"

        # Adjust confidence for risk
        adjusted_confidence = confidence * (1 - 0.3 * risk_score)

        return {
            "signal": signal,
            "confidence": round(float(adjusted_confidence), 4),
            "signal_strength": round(float(signal_strength), 4),
            "predicted_price": round(float(pred_price), 4),
            "current_price": round(float(current_price), 4),
            "expected_return": round(float(expected_return * 100), 4),  # %
            "direction_probability": round(float(pred_direction), 4),
        }

    # ------------------------------------------------------------------ #

    def save(self, tag: str = "ensemble") -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self.model_dir / f"{tag}_{ts}.pkl"
        with open(path, "wb") as f:
            pickle.dump({"weights": self.weights, "meta_model": self.meta_model}, f)
        logger.info(f"Ensemble saved → {path}")
        return str(path)

    def load(self, path: str) -> "EnsembleModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.weights = data["weights"]
        self.meta_model = data.get("meta_model")
        return self
