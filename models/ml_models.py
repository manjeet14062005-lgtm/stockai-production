"""
models/ml_models.py - XGBoost + LightGBM models with Optuna hyperparameter tuning.
"""

import time
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, f1_score

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("ml_models")


class XGBoostModel:
    """XGBoost wrapper with Optuna tuning support."""

    def __init__(self, config_path: str = "configs/config.yaml", task: str = "regression"):
        self.cfg = get_config(config_path)
        self.model_cfg = self.cfg["models"]["xgboost"]
        self.model_dir = Path(self.cfg["training"]["model_dir"])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.model = None
        self.feature_importances_: Optional[np.ndarray] = None

    def build(self, params: Optional[Dict] = None):
        """Build XGBoost model with given or default params."""
        try:
            import xgboost as xgb
        except ImportError:
            logger.warning("xgboost not installed")
            return self

        p = params or self.model_cfg
        if self.task == "classification":
            self.model = xgb.XGBClassifier(
                n_estimators=p.get("n_estimators", 500),
                max_depth=p.get("max_depth", 6),
                learning_rate=p.get("learning_rate", 0.05),
                subsample=p.get("subsample", 0.8),
                colsample_bytree=p.get("colsample_bytree", 0.8),
                min_child_weight=p.get("min_child_weight", 1),
                gamma=p.get("gamma", 0),
                reg_alpha=p.get("reg_alpha", 0.1),
                reg_lambda=p.get("reg_lambda", 1.0),
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=self.cfg["training"]["random_seed"],
                n_jobs=-1,
                tree_method="hist",
            )
        else:
            self.model = xgb.XGBRegressor(
                n_estimators=p.get("n_estimators", 500),
                max_depth=p.get("max_depth", 6),
                learning_rate=p.get("learning_rate", 0.05),
                subsample=p.get("subsample", 0.8),
                colsample_bytree=p.get("colsample_bytree", 0.8),
                min_child_weight=p.get("min_child_weight", 1),
                gamma=p.get("gamma", 0),
                reg_alpha=p.get("reg_alpha", 0.1),
                reg_lambda=p.get("reg_lambda", 1.0),
                objective="reg:squarederror",
                random_state=self.cfg["training"]["random_seed"],
                n_jobs=-1,
                tree_method="hist",
            )
        return self

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict:
        """Train with optional early stopping on validation set."""
        if self.model is None:
            self.build()

        eval_set = [(X_train, y_train)]
        if X_val is not None:
            eval_set.append((X_val, y_val))

        t0 = time.time()
        # XGBoost 2.x: early_stopping_rounds moved to constructor
        fit_kwargs: dict = {"eval_set": eval_set, "verbose": False}
        if X_val is not None:
            try:
                self.model.set_params(early_stopping_rounds=50)
            except Exception:
                pass
        self.model.fit(X_train, y_train, **fit_kwargs)
        elapsed = time.time() - t0
        self.feature_importances_ = self.model.feature_importances_

        # Metrics
        preds = self.model.predict(X_train)
        if self.task == "regression":
            train_metric = {"rmse": float(np.sqrt(mean_squared_error(y_train, preds)))}
        else:
            train_metric = {"accuracy": float(accuracy_score(y_train, preds))}

        logger.info(f"XGBoost trained in {elapsed:.1f}s | train {train_metric}")
        return {"elapsed_seconds": elapsed, "train_metrics": train_metric}

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("predict_proba only for classification")
        return self.model.predict_proba(X)[:, 1]

    def tune(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_trials: int = 50,
    ) -> Dict:
        """Hyperparameter optimisation with Optuna."""
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.warning("optuna not installed — skipping tuning")
            return {}

        import xgboost as xgb
        from sklearn.model_selection import cross_val_score, TimeSeriesSplit

        tscv = TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 800),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0, 5),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            }
            self.build(params)
            scoring = "neg_mean_squared_error" if self.task == "regression" else "accuracy"
            scores = cross_val_score(self.model, X, y, cv=tscv, scoring=scoring)
            return scores.mean()

        direction = "minimize" if self.task == "regression" else "maximize"
        study = optuna.create_study(direction=direction)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        best_params = study.best_params
        logger.info(f"Best XGBoost params: {best_params}")
        self.build(best_params)
        return best_params

    def save(self, tag: str = "xgb") -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = str(self.model_dir / f"{tag}_{ts}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"XGBoost saved → {path}")
        return path

    def load(self, path: str) -> "XGBoostModel":
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        return self


class LightGBMModel:
    """LightGBM wrapper — faster than XGBoost on large tabular datasets."""

    def __init__(self, config_path: str = "configs/config.yaml", task: str = "regression"):
        self.cfg = get_config(config_path)
        self.model_cfg = self.cfg["models"]["lightgbm"]
        self.model_dir = Path(self.cfg["training"]["model_dir"])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.model = None
        self.feature_importances_: Optional[np.ndarray] = None

    def build(self, params: Optional[Dict] = None):
        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("lightgbm not installed")
            return self

        p = params or self.model_cfg
        common = dict(
            n_estimators=p.get("n_estimators", 500),
            num_leaves=p.get("num_leaves", 31),
            learning_rate=p.get("learning_rate", 0.05),
            subsample=p.get("subsample", 0.8),
            colsample_bytree=p.get("colsample_bytree", 0.8),
            min_child_samples=p.get("min_child_samples", 20),
            reg_alpha=p.get("reg_alpha", 0.1),
            reg_lambda=p.get("reg_lambda", 1.0),
            random_state=self.cfg["training"]["random_seed"],
            n_jobs=-1,
            verbose=-1,
        )
        if self.task == "classification":
            self.model = lgb.LGBMClassifier(objective="binary", **common)
        else:
            self.model = lgb.LGBMRegressor(objective="regression", **common)
        return self

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict:
        if self.model is None:
            self.build()

        callbacks = []
        eval_set = None
        try:
            import lightgbm as lgb
            callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
            if X_val is not None:
                eval_set = [(X_val, y_val)]
        except Exception:
            pass

        t0 = time.time()
        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            callbacks=callbacks if eval_set else None,
        )
        elapsed = time.time() - t0
        self.feature_importances_ = self.model.feature_importances_

        preds = self.model.predict(X_train)
        if self.task == "regression":
            metric = {"rmse": float(np.sqrt(mean_squared_error(y_train, preds)))}
        else:
            metric = {"accuracy": float(accuracy_score(y_train, preds))}

        logger.info(f"LightGBM trained in {elapsed:.1f}s | {metric}")
        return {"elapsed_seconds": elapsed, "train_metrics": metric}

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def save(self, tag: str = "lgb") -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = str(self.model_dir / f"{tag}_{ts}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"LightGBM saved → {path}")
        return path

    def load(self, path: str) -> "LightGBMModel":
        with open(path, "rb") as f:
            self.model = pickle.load(f)
        return self
