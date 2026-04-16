"""
utils/model_monitoring.py  — Bonus feature
Production model monitoring: drift detection + auto-retraining trigger.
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
from scipy import stats

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("model_monitoring")


class ModelMonitor:
    """
    Tracks live prediction performance and detects:
      1. Feature drift  (KS-test on input distributions)
      2. Prediction drift (mean shift in predictions)
      3. Performance degradation (RMSE / accuracy trend)

    Triggers auto-retraining when drift exceeds threshold.
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.drift_threshold = self.cfg["monitoring"]["drift_threshold"]
        self.model_dir = Path(self.cfg["training"]["model_dir"])
        self.monitor_dir = Path("logs/monitoring")
        self.monitor_dir.mkdir(parents=True, exist_ok=True)

        # In-memory prediction log
        self.prediction_log: List[Dict] = []
        self.baseline_stats: Optional[Dict] = None

    # ================================================================== #

    def set_baseline(self, X_train: np.ndarray, feature_names: List[str]) -> None:
        """Compute baseline feature statistics from training data."""
        self.baseline_stats = {}
        for i, name in enumerate(feature_names):
            col = X_train[:, i]
            self.baseline_stats[name] = {
                "mean": float(np.mean(col)),
                "std": float(np.std(col)),
                "p25": float(np.percentile(col, 25)),
                "p75": float(np.percentile(col, 75)),
                "training_sample": col[:500].tolist(),  # store sample for KS test
            }
        logger.info(f"Baseline set for {len(feature_names)} features")

    def log_prediction(
        self,
        ticker: str,
        predicted: float,
        actual: Optional[float] = None,
        features: Optional[np.ndarray] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Log a prediction event."""
        entry = {
            "ticker": ticker,
            "timestamp": timestamp or datetime.now().isoformat(),
            "predicted": float(predicted),
            "actual": float(actual) if actual is not None else None,
            "error": float(abs(predicted - actual)) if actual is not None else None,
        }
        self.prediction_log.append(entry)

        # Persist every 100 predictions
        if len(self.prediction_log) % 100 == 0:
            self._persist_log()

    def detect_drift(
        self,
        X_recent: np.ndarray,
        feature_names: List[str],
        window: int = 100,
    ) -> Dict:
        """
        Run KS-test to detect feature distribution drift.

        Returns drift report with per-feature p-values and overall alert.
        """
        if self.baseline_stats is None:
            return {"status": "no_baseline", "drift_detected": False}

        drift_features = []
        p_values = {}

        for i, name in enumerate(feature_names):
            if name not in self.baseline_stats:
                continue
            baseline_sample = np.array(self.baseline_stats[name]["training_sample"])
            recent_sample = X_recent[-window:, i]

            # KS test: low p-value → distributions differ → drift
            ks_stat, p_val = stats.ks_2samp(baseline_sample, recent_sample)
            p_values[name] = float(p_val)

            if p_val < self.drift_threshold:
                drift_features.append({
                    "feature": name,
                    "ks_stat": round(float(ks_stat), 4),
                    "p_value": round(float(p_val), 6),
                })

        drift_detected = len(drift_features) > max(1, len(feature_names) * 0.1)

        report = {
            "timestamp": datetime.now().isoformat(),
            "features_tested": len(feature_names),
            "drift_features_count": len(drift_features),
            "drift_features": drift_features[:10],  # top 10
            "drift_detected": drift_detected,
            "alert": "RETRAIN" if drift_detected else "OK",
        }

        if drift_detected:
            logger.warning(
                f"Feature drift detected! {len(drift_features)} features drifted. "
                f"Recommend retraining."
            )
            self._save_drift_report(report)

        return report

    def compute_rolling_metrics(self, window: int = 30) -> Dict:
        """
        Compute rolling prediction performance over recent window.
        Only uses predictions where actual values are available.
        """
        logged = [p for p in self.prediction_log if p["actual"] is not None]
        if len(logged) < window:
            return {"status": "insufficient_data", "n": len(logged)}

        recent = logged[-window:]
        errors = [p["error"] for p in recent]
        preds = [p["predicted"] for p in recent]
        actuals = [p["actual"] for p in recent]

        rmse = float(np.sqrt(np.mean(np.square(errors))))
        mae = float(np.mean(errors))
        mape = float(np.mean(np.abs(np.array(errors) / (np.array(actuals) + 1e-9))) * 100)

        # Direction accuracy
        dir_correct = sum(
            1 for p, a, prev_a in zip(preds, actuals, actuals[1:])
            if (p > prev_a) == (a > prev_a)
        )
        dir_acc = dir_correct / max(len(preds) - 1, 1)

        return {
            "window": window,
            "n_samples": len(recent),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 2),
            "direction_accuracy": round(dir_acc, 4),
            "performance_degraded": rmse > 10.0,  # configurable
        }

    def should_retrain(self, drift_report: Dict, perf_metrics: Dict) -> bool:
        """Decision: should we trigger retraining?"""
        reasons = []
        if drift_report.get("drift_detected"):
            reasons.append("feature_drift")
        if perf_metrics.get("performance_degraded"):
            reasons.append("performance_degradation")

        if reasons:
            logger.warning(f"Retraining triggered: {reasons}")
        return len(reasons) > 0

    def trigger_retraining(self, ticker: str) -> None:
        """Trigger async retraining (writes a trigger file for scheduler pickup)."""
        trigger = {
            "ticker": ticker,
            "reason": "drift_detected",
            "timestamp": datetime.now().isoformat(),
        }
        trigger_path = self.monitor_dir / f"retrain_{ticker}_{int(time.time())}.json"
        with open(trigger_path, "w") as f:
            json.dump(trigger, f, indent=2)
        logger.info(f"Retraining trigger written: {trigger_path}")

    def _persist_log(self) -> None:
        path = self.monitor_dir / "prediction_log.jsonl"
        with open(path, "a") as f:
            for entry in self.prediction_log[-100:]:
                f.write(json.dumps(entry) + "\n")

    def _save_drift_report(self, report: Dict) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.monitor_dir / f"drift_{ts}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
