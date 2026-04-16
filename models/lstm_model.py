"""
models/lstm_model.py - LSTM/GRU deep learning model for time-series prediction.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("lstm_model")


def _try_import_keras():
    """Try to import TensorFlow/Keras, return None if unavailable."""
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential, load_model
        from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
        from tensorflow.keras.optimizers import Adam
        return tf, Sequential, load_model, LSTM, GRU, Dense, Dropout, BatchNormalization, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Adam
    except ImportError:
        return None


class LSTMModel:
    """
    Bidirectional LSTM / GRU model with:
      - Dropout + BatchNorm regularisation
      - Early stopping + LR scheduling
      - Model checkpointing
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.model_cfg = self.cfg["models"]["lstm"]
        self.model = None
        self.model_dir = Path(self.cfg["training"]["model_dir"])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._keras = _try_import_keras()

    def build(
        self,
        input_shape: Tuple[int, int],
        task: str = "regression",
        use_gru: bool = False,
    ):
        """
        Build model architecture.

        Args:
            input_shape: (sequence_length, n_features)
            task: 'regression' or 'classification'
            use_gru: Use GRU cells instead of LSTM
        """
        if self._keras is None:
            logger.warning("TensorFlow not available; LSTM model disabled")
            return self

        tf, Sequential, _, LSTM, GRU, Dense, Dropout, BatchNorm, *_ = self._keras
        Adam = self._keras[-1]

        units = self.model_cfg["units"]
        dropout = self.model_cfg["dropout"]
        rec_dropout = self.model_cfg["recurrent_dropout"]
        lr = self.model_cfg["learning_rate"]

        CellType = GRU if use_gru else LSTM
        model = Sequential(name=f"{'GRU' if use_gru else 'LSTM'}_{task}")

        # Layer 1 — return sequences for stacking
        model.add(
            CellType(
                units[0],
                return_sequences=True,
                dropout=dropout,
                recurrent_dropout=rec_dropout,
                input_shape=input_shape,
                name="rnn_1",
            )
        )
        model.add(BatchNorm(name="bn_1"))

        # Layer 2
        model.add(
            CellType(
                units[1],
                return_sequences=True,
                dropout=dropout,
                recurrent_dropout=rec_dropout,
                name="rnn_2",
            )
        )
        model.add(BatchNorm(name="bn_2"))

        # Layer 3 — final RNN
        model.add(
            CellType(
                units[2],
                return_sequences=False,
                dropout=dropout,
                name="rnn_3",
            )
        )
        model.add(Dropout(dropout, name="drop_3"))

        # Dense head
        model.add(Dense(32, activation="relu", name="dense_1"))
        model.add(Dropout(dropout / 2, name="drop_head"))

        if task == "classification":
            model.add(Dense(1, activation="sigmoid", name="output"))
            model.compile(
                optimizer=Adam(learning_rate=lr),
                loss="binary_crossentropy",
                metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
            )
        else:
            model.add(Dense(1, name="output"))
            model.compile(
                optimizer=Adam(learning_rate=lr),
                loss="huber",
                metrics=["mae"],
            )

        self.model = model
        logger.info(f"Built {model.name}: {model.count_params():,} parameters")
        return self

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        model_tag: str = "lstm",
    ) -> Dict:
        """Train model with callbacks."""
        if self.model is None:
            raise RuntimeError("Call build() before fit()")

        _, _, _, _, _, _, _, _, EarlyStopping, ReduceLR, ModelCheckpoint, _ = self._keras
        cfg = self.model_cfg
        checkpoint_path = self.model_dir / f"{model_tag}_best.h5"

        callbacks = [
            EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=cfg["patience"],
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLR(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=cfg["patience"] // 2,
                min_lr=1e-6,
                verbose=1,
            ),
            ModelCheckpoint(
                str(checkpoint_path),
                monitor="val_loss" if X_val is not None else "loss",
                save_best_only=True,
                verbose=0,
            ),
        ]

        val_data = (X_val, y_val) if X_val is not None else None
        val_split = cfg["validation_split"] if val_data is None else 0.0

        t0 = time.time()
        history = self.model.fit(
            X_train,
            y_train,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            validation_data=val_data,
            validation_split=val_split,
            callbacks=callbacks,
            verbose=1,
            shuffle=False,  # CRITICAL: no shuffle for time series!
        )
        elapsed = time.time() - t0
        logger.info(f"Training complete in {elapsed:.1f}s — {len(history.epoch)} epochs")

        return {
            "history": history.history,
            "best_epoch": np.argmin(history.history.get("val_loss", history.history["loss"])),
            "elapsed_seconds": elapsed,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        if self.model is None:
            raise RuntimeError("Model not built/loaded")
        return self.model.predict(X, verbose=0).flatten()

    def save(self, path: Optional[str] = None) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        save_path = path or str(self.model_dir / f"lstm_{ts}.h5")
        self.model.save(save_path)
        logger.info(f"Model saved → {save_path}")
        return save_path

    def load(self, path: str) -> "LSTMModel":
        _, _, load_model, *_ = self._keras
        self.model = load_model(path)
        logger.info(f"Model loaded ← {path}")
        return self
