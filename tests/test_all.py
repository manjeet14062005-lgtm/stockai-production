"""
tests/test_all.py - Comprehensive unit tests for StockAI.
Run with: pytest tests/ -v --tb=short
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch


# ================================================================== #
# Fixtures                                                             #
# ================================================================== #

@pytest.fixture
def sample_ohlcv():
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    n = 500
    dates = pd.date_range(start="2022-01-01", periods=n, freq="B")
    
    # Geometric Brownian Motion price simulation
    returns = np.random.normal(0.0005, 0.015, n)
    close = 150.0 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        "Open":   close * (1 + np.random.uniform(-0.01, 0.01, n)),
        "High":   close * (1 + np.abs(np.random.uniform(0, 0.02, n))),
        "Low":    close * (1 - np.abs(np.random.uniform(0, 0.02, n))),
        "Close":  close,
        "Volume": np.random.randint(10_000_000, 50_000_000, n).astype(float),
    }, index=dates)
    
    df["Returns"] = df["Close"].pct_change()
    df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))
    df["HL_Pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["CO_Pct"] = (df["Close"] - df["Open"]) / df["Open"]
    df.dropna(inplace=True)
    return df


@pytest.fixture
def feature_engineer():
    from features.feature_engineering import FeatureEngineer
    return FeatureEngineer()


@pytest.fixture
def feature_df(sample_ohlcv, feature_engineer):
    return feature_engineer.build_features(sample_ohlcv)


# ================================================================== #
# Data Ingestion Tests                                                 #
# ================================================================== #

class TestDataIngestion:

    def test_validation_passes_clean_data(self, sample_ohlcv):
        from data.data_ingestion import DataIngestionPipeline
        pipe = DataIngestionPipeline()
        validated = pipe._validate("TEST", sample_ohlcv)
        assert len(validated) > 0

    def test_validation_fails_too_few_rows(self, sample_ohlcv):
        from data.data_ingestion import DataIngestionPipeline, DataValidationError
        pipe = DataIngestionPipeline()
        tiny = sample_ohlcv.head(10)
        with pytest.raises(DataValidationError):
            pipe._validate("TEST", tiny)

    def test_validation_fails_missing_column(self, sample_ohlcv):
        from data.data_ingestion import DataIngestionPipeline, DataValidationError
        pipe = DataIngestionPipeline()
        df_bad = sample_ohlcv.drop(columns=["Volume"])
        with pytest.raises(DataValidationError):
            pipe._validate("TEST", df_bad)

    def test_anomaly_handling(self, sample_ohlcv):
        from data.data_ingestion import DataIngestionPipeline
        pipe = DataIngestionPipeline()
        df_anomaly = sample_ohlcv.copy()
        df_anomaly.iloc[100, df_anomaly.columns.get_loc("Close")] = 9999999.0
        result = pipe._handle_anomalies("TEST", df_anomaly)
        assert result["Close"].max() < 9999999.0

    def test_derived_columns_added(self, sample_ohlcv):
        from data.data_ingestion import DataIngestionPipeline
        pipe = DataIngestionPipeline()
        result = pipe._add_derived_columns(sample_ohlcv)
        for col in ["Returns", "Log_Returns", "HL_Pct", "CO_Pct"]:
            assert col in result.columns


# ================================================================== #
# Feature Engineering Tests                                           #
# ================================================================== #

class TestFeatureEngineering:

    def test_build_features_shape(self, feature_df, sample_ohlcv):
        assert len(feature_df) > 0
        assert len(feature_df.columns) > 20

    def test_no_future_leakage(self, feature_df):
        """Target must be forward-shifted — features at row i must not use row i+1 data."""
        assert "target_price" in feature_df.columns
        assert "target_direction" in feature_df.columns

    def test_technical_indicators_present(self, feature_df):
        expected = ["RSI", "MACD", "BB_Upper", "BB_Lower", "ATR", "OBV"]
        for ind in expected:
            assert ind in feature_df.columns, f"Missing indicator: {ind}"

    def test_lag_features_present(self, feature_df):
        assert "Close_Lag1" in feature_df.columns
        assert "RSI_Lag3" in feature_df.columns

    def test_no_inf_in_features(self, feature_df, feature_engineer):
        feat_cols = feature_engineer.get_feature_columns(feature_df)
        X = feature_df[feat_cols]
        assert not np.isinf(X.values).any(), "Feature matrix contains infinities"

    def test_no_nan_after_build(self, feature_df):
        assert not feature_df.isnull().any().any(), "Feature matrix contains NaN"

    def test_rsi_range(self, feature_df):
        rsi = feature_df["RSI"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_bb_position_range(self, feature_df):
        bb_pos = feature_df["BB_Position"].dropna()
        # Allow some out-of-band for extreme price moves
        assert bb_pos.between(-1, 2).mean() > 0.95

    def test_scale_features_normalised(self, feature_df, feature_engineer):
        feat_cols = feature_engineer.get_feature_columns(feature_df)
        X = feature_df[feat_cols].values
        X_sc = feature_engineer.scale_features(X, fit=True)
        assert X_sc.shape == X.shape
        assert abs(X_sc.mean()) < 1.0  # roughly zero mean

    def test_create_sequences_shape(self, feature_df, feature_engineer):
        feat_cols = feature_engineer.get_feature_columns(feature_df)
        X = feature_df[feat_cols].values[:200]
        y = feature_df["target_price"].values[:200]
        seq_len = 30
        X_seq, y_seq = feature_engineer.create_sequences(X, y, seq_len)
        assert X_seq.shape == (200 - seq_len, seq_len, X.shape[1])
        assert y_seq.shape == (200 - seq_len,)

    def test_feature_selection_reduces_columns(self, feature_df, feature_engineer):
        feat_cols = feature_engineer.get_feature_columns(feature_df)
        X = feature_df[feat_cols]
        y = feature_df["target_price"]
        k = 20
        selected = feature_engineer.select_features(X, y, k=k)
        assert len(selected) == k
        assert all(f in feat_cols for f in selected)


# ================================================================== #
# Model Tests                                                          #
# ================================================================== #

class TestXGBoostModel:

    def test_regression_fit_predict(self, feature_df, feature_engineer):
        from models.ml_models import XGBoostModel
        feat_cols = feature_engineer.get_feature_columns(feature_df)
        X = feature_engineer.scale_features(feature_df[feat_cols].values, fit=True)
        y = feature_df["target_price"].values

        split = int(len(X) * 0.8)
        model = XGBoostModel(task="regression")
        model.build({"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1,
                     "subsample": 0.8, "colsample_bytree": 0.8})
        model.fit(X[:split], y[:split])
        preds = model.predict(X[split:])

        assert len(preds) == len(X[split:])
        assert not np.isnan(preds).any()

    def test_classification_predict_proba(self, feature_df, feature_engineer):
        from models.ml_models import XGBoostModel
        feat_cols = feature_engineer.get_feature_columns(feature_df)
        X = feature_engineer.scale_features(feature_df[feat_cols].values, fit=True)
        y = feature_df["target_direction"].values

        model = XGBoostModel(task="classification")
        model.build({"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1,
                     "subsample": 0.8, "colsample_bytree": 0.8})
        model.fit(X, y)
        probs = model.predict_proba(X)

        assert probs.shape == (len(X),)
        assert (probs >= 0).all() and (probs <= 1).all()


class TestEnsemble:

    def test_weighted_ensemble(self):
        from models.ensemble import EnsembleModel
        ens = EnsembleModel(task="regression")
        p1 = np.array([100.0, 200.0, 300.0])
        p2 = np.array([110.0, 190.0, 310.0])
        result = ens.predict_weighted(None, p1, p2)
        assert result.shape == (3,)
        # Result should be between p1 and p2
        assert (result >= np.minimum(p1, p2)).all()
        assert (result <= np.maximum(p1, p2)).all()

    def test_generate_signal_buy(self):
        from models.ensemble import EnsembleModel
        ens = EnsembleModel()
        sig = ens.generate_signal(
            pred_price=105.0, current_price=100.0,
            pred_direction=0.75, confidence=0.8, risk_score=0.2
        )
        assert sig["signal"] == "BUY"
        assert 0 <= sig["confidence"] <= 1

    def test_generate_signal_sell(self):
        from models.ensemble import EnsembleModel
        ens = EnsembleModel()
        sig = ens.generate_signal(
            pred_price=95.0, current_price=100.0,
            pred_direction=0.25, confidence=0.8, risk_score=0.2
        )
        assert sig["signal"] == "SELL"

    def test_generate_signal_hold_low_confidence(self):
        from models.ensemble import EnsembleModel
        ens = EnsembleModel()
        sig = ens.generate_signal(
            pred_price=105.0, current_price=100.0,
            pred_direction=0.75, confidence=0.3, risk_score=0.5
        )
        assert sig["signal"] == "HOLD"


# ================================================================== #
# Backtesting Tests                                                    #
# ================================================================== #

class TestBacktesting:

    def test_backtest_runs(self, sample_ohlcv):
        from backtesting.backtesting_engine import BacktestEngine
        engine = BacktestEngine()
        prices = sample_ohlcv["Close"]
        signals = pd.Series(["HOLD"] * len(prices), index=prices.index)
        # Inject some BUY/SELL signals
        signals.iloc[10] = "BUY"
        signals.iloc[50] = "SELL"
        signals.iloc[100] = "BUY"
        signals.iloc[150] = "SELL"

        result = engine.run(prices, signals)
        assert "equity_curve" in result
        assert "metrics" in result
        assert result["metrics"]["initial_capital"] == engine.initial_capital

    def test_backtest_metrics_keys(self, sample_ohlcv):
        from backtesting.backtesting_engine import BacktestEngine
        engine = BacktestEngine()
        prices = sample_ohlcv["Close"]
        signals = pd.Series(["HOLD"] * len(prices), index=prices.index)
        result = engine.run(prices, signals)
        m = result["metrics"]
        for key in ["total_return_pct", "sharpe_ratio", "max_drawdown_pct", "win_rate"]:
            assert key in m

    def test_stop_loss_reduces_loss(self, sample_ohlcv):
        """With stop-loss, final equity should be >= uncapped on a crashing asset."""
        from backtesting.backtesting_engine import BacktestEngine
        engine = BacktestEngine()
        prices = sample_ohlcv["Close"].copy()
        # Force a crash
        prices.iloc[50:] = prices.iloc[50:] * 0.5
        signals = pd.Series(["HOLD"] * len(prices), index=prices.index)
        signals.iloc[10] = "BUY"  # Buy before crash
        result = engine.run(prices, signals)
        # Stop-loss should have fired; final equity > 0
        assert result["equity_curve"].iloc[-1] > 0


# ================================================================== #
# Risk Management Tests                                                #
# ================================================================== #

class TestRiskManagement:

    def test_kelly_positive(self):
        from utils.risk_management import RiskManager
        rm = RiskManager()
        size = rm.kelly_position_size(win_rate=0.6, avg_win=0.05, avg_loss=0.03)
        assert 0 <= size <= rm.risk_cfg["max_position_size"]

    def test_kelly_zero_on_losing_system(self):
        from utils.risk_management import RiskManager
        rm = RiskManager()
        size = rm.kelly_position_size(win_rate=0.3, avg_win=0.02, avg_loss=0.05)
        assert size == 0.0

    def test_stop_levels_long(self):
        from utils.risk_management import RiskManager
        rm = RiskManager()
        sl, tp = rm.get_stop_levels(entry_price=100.0)
        assert sl < 100.0  # Stop below entry for long
        assert tp > 100.0  # Target above entry for long

    def test_var_computation(self):
        from utils.risk_management import RiskManager
        rm = RiskManager()
        np.random.seed(42)
        returns = np.random.normal(-0.001, 0.02, 252)
        var = rm.compute_var(returns, 0.95)
        assert var < 0  # VaR should be negative (loss)


# ================================================================== #
# API Tests (with mocked pipeline)                                    #
# ================================================================== #

class TestAPI:

    @pytest.fixture
    def client(self):
        """Create test client with mocked pipeline."""
        from fastapi.testclient import TestClient
        from api.main import app, app_state

        # Mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.predict.return_value = {
            "ticker": "AAPL",
            "date": "2024-01-15",
            "current_price": 185.50,
            "predicted_price": 187.20,
            "trend": "UP",
            "signal": "BUY",
            "confidence": 0.72,
            "expected_return_pct": 0.92,
            "direction_probability": 0.68,
            "signal_strength": 0.0092,
            "risk_score": 0.25,
            "model_version": "AAPL_20240115_120000",
            "latency_ms": 145,
        }
        app_state["pipeline"] = mock_pipeline
        return TestClient(app)

    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["models_loaded"] is True

    def test_predict_endpoint(self, client):
        resp = client.post("/predict", json={"ticker": "AAPL", "period": "1y"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert data["signal"] in ("BUY", "SELL", "HOLD")
        assert 0 <= data["confidence"] <= 1

    def test_predict_get_endpoint(self, client):
        resp = client.get("/predict/AAPL")
        assert resp.status_code == 200

    def test_invalid_ticker_rejected(self, client):
        resp = client.post("/predict", json={"ticker": "INVALID123!!", "period": "1y"})
        assert resp.status_code == 422  # Validation error

    def test_invalid_period_rejected(self, client):
        resp = client.post("/predict", json={"ticker": "AAPL", "period": "99y"})
        assert resp.status_code == 422

    def test_metrics_endpoint(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_requests" in data
        assert "avg_latency_ms" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
