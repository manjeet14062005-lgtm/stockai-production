"""
features/feature_engineering.py
Full technical indicator suite + lag/rolling features + feature selection.
NO data leakage: all features computed on shifted or rolling past data only.
"""

from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

from utils.logger import get_run_logger
from utils.config import get_config

logger = get_run_logger("features")


class FeatureEngineer:
    """
    Transforms raw OHLCV data into ML-ready feature matrix.

    Pipeline:
        1. Technical indicators (RSI, MACD, BB, EMA, SMA, ATR, OBV, …)
        2. Lag features
        3. Rolling statistical features
        4. Target variable construction
        5. Feature selection
        6. Scaling
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.cfg = get_config(config_path)
        self.feat_cfg = self.cfg["features"]
        self.scaler_price: Optional[MinMaxScaler] = None
        self.scaler_features: Optional[StandardScaler] = None
        self.selected_features: Optional[List[str]] = None

    # ================================================================== #
    # Public                                                               #
    # ================================================================== #

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full feature engineering pipeline. Returns feature-rich DataFrame."""
        logger.info(f"Building features on {len(df)} rows …")
        df = df.copy()

        df = self._add_technical_indicators(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_targets(df)
        df.dropna(inplace=True)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        logger.info(f"Feature matrix: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Return list of feature column names (exclude OHLCV + targets)."""
        exclude = {
            "Open", "High", "Low", "Close", "Volume",
            "Dividends", "Stock Splits",
            "target_price", "target_return", "target_direction",
        }
        return [c for c in df.columns if c not in exclude]

    def select_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        k: int = 30,
        method: str = "mutual_info",
    ) -> List[str]:
        """
        Select top-k features using correlation or mutual information.

        Args:
            X: Feature DataFrame
            y: Target Series
            k: Number of features to select
            method: 'mutual_info' or 'f_regression'

        Returns:
            List of selected feature names
        """
        k = min(k, X.shape[1])
        scorer = (
            mutual_info_regression if method == "mutual_info" else f_regression
        )
        selector = SelectKBest(scorer, k=k)
        selector.fit(X, y)
        selected = X.columns[selector.get_support()].tolist()
        self.selected_features = selected
        logger.info(f"Selected {len(selected)} features via {method}")
        return selected

    def scale_features(
        self, X: pd.DataFrame, fit: bool = True
    ) -> np.ndarray:
        """Scale features with StandardScaler."""
        if fit or self.scaler_features is None:
            self.scaler_features = StandardScaler()
            return self.scaler_features.fit_transform(X)
        return self.scaler_features.transform(X)

    def scale_prices(
        self, prices: np.ndarray, fit: bool = True
    ) -> np.ndarray:
        """Scale prices with MinMaxScaler for LSTM."""
        prices = prices.reshape(-1, 1)
        if fit or self.scaler_price is None:
            self.scaler_price = MinMaxScaler(feature_range=(0, 1))
            return self.scaler_price.fit_transform(prices).flatten()
        return self.scaler_price.transform(prices).flatten()

    def inverse_scale_prices(self, scaled: np.ndarray) -> np.ndarray:
        """Invert price scaling."""
        return self.scaler_price.inverse_transform(
            scaled.reshape(-1, 1)
        ).flatten()

    def create_sequences(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_len: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding-window sequences for LSTM input.
        No data leakage: target at t uses features up to t-1.

        Returns:
            X: (n_samples, seq_len, n_features)
            y: (n_samples,)
        """
        X, y = [], []
        for i in range(seq_len, len(features)):
            X.append(features[i - seq_len : i])
            y.append(targets[i])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    # ================================================================== #
    # Technical Indicators                                                 #
    # ================================================================== #

    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        # --- RSI --------------------------------------------------------
        period = self.feat_cfg["technical_indicators"]["rsi_period"]
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-9)
        df["RSI"] = 100 - (100 / (1 + rs))

        # --- MACD -------------------------------------------------------
        fast = self.feat_cfg["technical_indicators"]["macd_fast"]
        slow = self.feat_cfg["technical_indicators"]["macd_slow"]
        signal = self.feat_cfg["technical_indicators"]["macd_signal"]
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        df["MACD"] = ema_fast - ema_slow
        df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # --- Bollinger Bands --------------------------------------------
        bb_p = self.feat_cfg["technical_indicators"]["bb_period"]
        bb_std = self.feat_cfg["technical_indicators"]["bb_std"]
        bb_ma = close.rolling(bb_p).mean()
        bb_sigma = close.rolling(bb_p).std()
        df["BB_Upper"] = bb_ma + bb_std * bb_sigma
        df["BB_Lower"] = bb_ma - bb_std * bb_sigma
        df["BB_Middle"] = bb_ma
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / bb_ma
        df["BB_Position"] = (close - df["BB_Lower"]) / (
            df["BB_Upper"] - df["BB_Lower"] + 1e-9
        )

        # --- EMA --------------------------------------------------------
        for p in self.feat_cfg["technical_indicators"]["ema_periods"]:
            df[f"EMA_{p}"] = close.ewm(span=p, adjust=False).mean()

        # --- SMA --------------------------------------------------------
        for p in self.feat_cfg["technical_indicators"]["sma_periods"]:
            df[f"SMA_{p}"] = close.rolling(p).mean()

        # --- ATR (Average True Range) -----------------------------------
        atr_p = self.feat_cfg["technical_indicators"]["atr_period"]
        tr = pd.concat(
            [
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1)
        df["ATR"] = tr.rolling(atr_p).mean()
        df["ATR_Pct"] = df["ATR"] / close

        # --- OBV (On-Balance Volume) ------------------------------------
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        df["OBV"] = obv
        df["OBV_MA"] = obv.rolling(20).mean()

        # --- Stochastic Oscillator --------------------------------------
        low_14 = low.rolling(14).min()
        high_14 = high.rolling(14).max()
        df["Stoch_K"] = 100 * (close - low_14) / (high_14 - low_14 + 1e-9)
        df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

        # --- Williams %R ------------------------------------------------
        df["Williams_R"] = -100 * (high_14 - close) / (high_14 - low_14 + 1e-9)

        # --- CCI (Commodity Channel Index) ------------------------------
        typical_price = (high + low + close) / 3
        tp_ma = typical_price.rolling(20).mean()
        tp_std = typical_price.rolling(20).std()
        df["CCI"] = (typical_price - tp_ma) / (0.015 * tp_std + 1e-9)

        # --- Momentum ---------------------------------------------------
        df["MOM_10"] = close - close.shift(10)
        df["MOM_20"] = close - close.shift(20)
        df["ROC_10"] = close.pct_change(10) * 100

        # --- Volume indicators ------------------------------------------
        vol_ma_p = self.feat_cfg["technical_indicators"]["volume_ma_period"]
        df["Volume_MA"] = volume.rolling(vol_ma_p).mean()
        df["Volume_Ratio"] = volume / (df["Volume_MA"] + 1e-9)
        df["Volume_Change"] = volume.pct_change()

        # --- Price position relative to MAs ----------------------------
        for p in [20, 50, 200]:
            sma_col = f"SMA_{p}"
            if sma_col in df.columns:
                df[f"Price_to_SMA{p}"] = (close - df[sma_col]) / df[sma_col]

        # --- Golden/Death cross signal ----------------------------------
        if "SMA_50" in df.columns and "SMA_200" in df.columns:
            df["Golden_Cross"] = (df["SMA_50"] > df["SMA_200"]).astype(int)

        logger.debug("Technical indicators added")
        return df

    # ================================================================== #
    # Lag Features                                                         #
    # ================================================================== #

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        lags = self.feat_cfg["lag_features"]["lags"]
        base_cols = ["Close", "Returns", "Volume", "RSI", "MACD"]
        existing = [c for c in base_cols if c in df.columns]
        for col in existing:
            for lag in lags:
                df[f"{col}_Lag{lag}"] = df[col].shift(lag)
        logger.debug(f"Lag features added: {len(existing)} cols × {len(lags)} lags")
        return df

    # ================================================================== #
    # Rolling Features                                                     #
    # ================================================================== #

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        windows = self.feat_cfg["rolling_windows"]["windows"]
        if "Returns" not in df.columns:
            df["Returns"] = df["Close"].pct_change()
        for w in windows:
            df[f"Return_Mean_{w}"] = df["Returns"].rolling(w).mean()
            df[f"Return_Std_{w}"] = df["Returns"].rolling(w).std()
            df[f"Close_Skew_{w}"] = df["Close"].rolling(w).skew()
            df[f"Volume_Mean_{w}"] = df["Volume"].rolling(w).mean()
            df[f"High_Max_{w}"] = df["High"].rolling(w).max()
            df[f"Low_Min_{w}"] = df["Low"].rolling(w).min()
            df[f"Price_Range_{w}"] = (df[f"High_Max_{w}"] - df[f"Low_Min_{w}"]) / df["Close"]
        logger.debug(f"Rolling features added: {len(windows)} windows")
        return df

    # ================================================================== #
    # Targets                                                              #
    # ================================================================== #

    def _add_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create prediction targets (shifted forward — NO leakage).
        target_price     : next-day closing price
        target_return    : next-day return
        target_direction : 1=UP, 0=DOWN
        """
        df["target_price"] = df["Close"].shift(-1)
        df["target_return"] = df["Close"].pct_change(-1) * -1
        df["target_direction"] = (df["target_return"] > 0).astype(int)
        # Drop last row (no future target)
        df = df.iloc[:-1]
        logger.debug("Targets created")
        return df
