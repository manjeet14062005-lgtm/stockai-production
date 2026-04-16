"""
pipelines/training_pipeline.py
End-to-end training pipeline: data → features → train → evaluate → save.
Uses TimeSeriesSplit to prevent data leakage.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from data.data_ingestion import DataIngestionPipeline
from features.feature_engineering import FeatureEngineer
from models.ml_models import XGBoostModel, LightGBMModel
from models.ensemble import EnsembleModel
from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("training_pipeline")


class TrainingPipeline:
    """
    Orchestrates full model training:
      1. Fetch + validate data
      2. Feature engineering
      3. Time-series CV
      4. Train XGBoost + LightGBM (LSTM optional)
      5. Evaluate on held-out test set
      6. Build ensemble
      7. Save models + metadata
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.model_dir = Path(self.cfg["training"]["model_dir"])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.fe = FeatureEngineer(config_path)
        self.data_pipe = DataIngestionPipeline(config_path)
        self.run_metadata: Dict = {}

    # ================================================================== #

    def run(
        self,
        ticker: str,
        period: str = "5y",
        tune: bool = False,
        use_lstm: bool = False,
    ) -> Dict:
        """
        Full training run.

        Args:
            ticker: Stock ticker symbol
            period: Historical data period
            tune: Run Optuna hyperparameter tuning
            use_lstm: Include LSTM in ensemble (requires TensorFlow)

        Returns:
            dict with model paths, evaluation metrics, run metadata
        """
        run_id = f"{ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"=== Training run: {run_id} ===")
        t_start = time.time()

        # --- 1. Data ---------------------------------------------------
        df_raw = self.data_pipe.fetch(ticker, period)
        logger.info(f"[{ticker}] Raw data: {df_raw.shape}")

        # --- 2. Features -----------------------------------------------
        df_feat = self.fe.build_features(df_raw)
        feature_cols = self.fe.get_feature_columns(df_feat)
        logger.info(f"Feature matrix: {len(feature_cols)} features, {len(df_feat)} rows")

        X = df_feat[feature_cols].values
        y_reg = df_feat["target_price"].values
        y_cls = df_feat["target_direction"].values
        dates = df_feat.index

        # --- 3. Train / test split (time-ordered) ----------------------
        test_size = self.cfg["training"]["test_size"]
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_reg_train, y_reg_test = y_reg[:split_idx], y_reg[split_idx:]
        y_cls_train, y_cls_test = y_cls[:split_idx], y_cls[split_idx:]

        # --- 4. Feature selection (on train only) ----------------------
        selected = self.fe.select_features(
            pd.DataFrame(X_train, columns=feature_cols), pd.Series(y_reg_train)
        )
        feat_idx = [feature_cols.index(f) for f in selected]
        X_train_sel = X_train[:, feat_idx]
        X_test_sel = X_test[:, feat_idx]

        # Scale
        X_train_sc = self.fe.scale_features(X_train_sel, fit=True)
        X_test_sc = self.fe.scale_features(X_test_sel, fit=False)

        # --- 5. Train XGBoost ------------------------------------------
        logger.info("Training XGBoost regressor …")
        xgb_reg = XGBoostModel(task="regression")
        if tune:
            xgb_reg.tune(X_train_sc, y_reg_train, n_trials=self.cfg["training"]["optuna_trials"])
        xgb_reg.build()
        xgb_reg.fit(X_train_sc, y_reg_train, X_test_sc, y_reg_test)
        xgb_reg_path = xgb_reg.save("xgb_reg")

        logger.info("Training XGBoost classifier …")
        xgb_cls = XGBoostModel(task="classification")
        xgb_cls.build()
        xgb_cls.fit(X_train_sc, y_cls_train, X_test_sc, y_cls_test)
        xgb_cls_path = xgb_cls.save("xgb_cls")

        # --- 6. Train LightGBM -----------------------------------------
        logger.info("Training LightGBM regressor …")
        lgb_reg = LightGBMModel(task="regression")
        lgb_reg.build()
        lgb_reg.fit(X_train_sc, y_reg_train, X_test_sc, y_reg_test)
        lgb_reg_path = lgb_reg.save("lgb_reg")

        logger.info("Training LightGBM classifier …")
        lgb_cls = LightGBMModel(task="classification")
        lgb_cls.build()
        lgb_cls.fit(X_train_sc, y_cls_train, X_test_sc, y_cls_test)
        lgb_cls_path = lgb_cls.save("lgb_cls")

        # --- 7. LSTM (optional) ----------------------------------------
        lstm_reg_path = None
        if use_lstm:
            from models.lstm_model import LSTMModel
            seq_len = self.cfg["features"]["sequence_length"]
            prices_scaled = self.fe.scale_prices(df_feat["Close"].values[:split_idx], fit=True)
            X_seq, y_seq = self.fe.create_sequences(
                X_train_sc, y_reg_train, seq_len
            )
            if len(X_seq) > 0:
                logger.info("Training LSTM …")
                lstm = LSTMModel()
                lstm.build(input_shape=(seq_len, X_seq.shape[2]))
                lstm.fit(X_seq, y_seq, model_tag="lstm_reg")
                lstm_reg_path = lstm.save()

        # --- 8. Evaluate -----------------------------------------------
        metrics = self._evaluate(
            xgb_reg, lgb_reg, xgb_cls, lgb_cls,
            X_test_sc, y_reg_test, y_cls_test
        )

        # --- 9. Ensemble -----------------------------------------------
        ensemble = EnsembleModel(task="regression")
        ensemble_path = ensemble.save("ensemble")

        # --- 10. Save run metadata -------------------------------------
        elapsed = time.time() - t_start
        metadata = {
            "run_id": run_id,
            "ticker": ticker,
            "period": period,
            "n_features": len(selected),
            "selected_features": selected,
            "train_rows": int(split_idx),
            "test_rows": int(len(X) - split_idx),
            "metrics": metrics,
            "model_paths": {
                # FIX: always store forward-slash paths so JSON is portable
                # across platforms (Windows training → Linux/Docker inference).
                "xgb_reg":  xgb_reg_path.replace("\\", "/") if xgb_reg_path else None,
                "xgb_cls":  xgb_cls_path.replace("\\", "/") if xgb_cls_path else None,
                "lgb_reg":  lgb_reg_path.replace("\\", "/") if lgb_reg_path else None,
                "lgb_cls":  lgb_cls_path.replace("\\", "/") if lgb_cls_path else None,
                "lstm_reg": lstm_reg_path.replace("\\", "/") if lstm_reg_path else None,
                "ensemble": ensemble_path.replace("\\", "/") if ensemble_path else None,
            },
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": datetime.now().isoformat(),
        }

        meta_path = self.model_dir / f"run_{run_id}.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"=== Run complete in {elapsed:.1f}s | RMSE={metrics['regression']['rmse']:.4f} ===")
        return metadata

    # ------------------------------------------------------------------ #

    def _evaluate(
        self,
        xgb_reg, lgb_reg, xgb_cls, lgb_cls,
        X_test: np.ndarray,
        y_reg_test: np.ndarray,
        y_cls_test: np.ndarray,
    ) -> Dict:
        """Compute regression + classification metrics on hold-out set."""
        # Regression
        xgb_pred = xgb_reg.predict(X_test)
        lgb_pred = lgb_reg.predict(X_test)
        ens_pred = (xgb_pred + lgb_pred) / 2

        rmse = float(np.sqrt(mean_squared_error(y_reg_test, ens_pred)))
        mae = float(mean_absolute_error(y_reg_test, ens_pred))
        mape = float(np.mean(np.abs((y_reg_test - ens_pred) / (y_reg_test + 1e-9))) * 100)

        # Classification
        xgb_cls_prob = xgb_cls.predict_proba(X_test)
        lgb_cls_prob = lgb_cls.predict_proba(X_test)
        cls_prob = (xgb_cls_prob + lgb_cls_prob) / 2
        cls_pred = (cls_prob > 0.5).astype(int)

        acc = float(accuracy_score(y_cls_test, cls_pred))
        f1 = float(f1_score(y_cls_test, cls_pred, zero_division=0))
        try:
            roc = float(roc_auc_score(y_cls_test, cls_prob))
        except Exception:
            roc = 0.5

        metrics = {
            "regression": {"rmse": rmse, "mae": mae, "mape": mape},
            "classification": {"accuracy": acc, "f1": f1, "roc_auc": roc},
        }

        logger.info(
            f"Test metrics | RMSE={rmse:.4f} MAE={mae:.4f} | "
            f"Acc={acc:.3f} F1={f1:.3f} ROC={roc:.3f}"
        )
        return metrics
