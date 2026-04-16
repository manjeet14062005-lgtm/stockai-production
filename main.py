#!/usr/bin/env python3
"""
main.py — StockAI CLI entry-point.

Usage:
    python main.py train  --ticker AAPL --period 5y
    python main.py predict --ticker AAPL
    python main.py backtest --ticker AAPL
    python main.py api
    python main.py dashboard
"""

import argparse
import sys
import json
from pathlib import Path


def cmd_train(args):
    from pipelines.training_pipeline import TrainingPipeline
    pipe = TrainingPipeline()
    result = pipe.run(
        ticker=args.ticker,
        period=args.period,
        tune=args.tune,
        use_lstm=args.lstm,
    )
    print(json.dumps(result["metrics"], indent=2))
    print(f"\nRun ID: {result['run_id']}")
    print(f"Models saved to: {result['model_paths']}")


def cmd_predict(args):
    from pipelines.prediction_pipeline import PredictionPipeline
    pipe = PredictionPipeline()
    pipe.load_models()
    result = pipe.predict(ticker=args.ticker, period=args.period)
    print(json.dumps(result, indent=2))


def cmd_backtest(args):
    from data.data_ingestion import get_stock_data
    from features.feature_engineering import FeatureEngineer
    from pipelines.prediction_pipeline import PredictionPipeline
    from backtesting.backtesting_engine import BacktestEngine
    import pandas as pd
    import numpy as np

    print(f"Running backtest for {args.ticker} …")
    df = get_stock_data(args.ticker, period=args.period)
    fe = FeatureEngineer()
    df_feat = fe.build_features(df)

    # Use simple momentum signal as demo if no trained model
    try:
        pipe = PredictionPipeline()
        pipe.load_models()
        # Generate signals for last N rows
        feature_cols = pipe._metadata["selected_features"]
        existing = [c for c in feature_cols if c in df_feat.columns]
        X = df_feat[existing].values
        X_sc = fe.scale_features(X, fit=True)
        xgb_prob = pipe._xgb_cls.predict_proba(X_sc)
        lgb_prob = pipe._lgb_cls.predict_proba(X_sc)
        probs = (xgb_prob + lgb_prob) / 2

        raw_signals = []
        for p in probs:
            if p > 0.62:
                raw_signals.append("BUY")
            elif p < 0.38:
                raw_signals.append("SELL")
            else:
                raw_signals.append("HOLD")
        signals = pd.Series(raw_signals, index=df_feat.index)
    except Exception:
        # Fallback: momentum signal
        print("(Using simple momentum signal — train models for ML signals)")
        ma_fast = df["Close"].rolling(10).mean()
        ma_slow = df["Close"].rolling(30).mean()
        raw = np.where(ma_fast > ma_slow, "BUY", np.where(ma_fast < ma_slow * 0.99, "SELL", "HOLD"))
        signals = pd.Series(raw, index=df.index)

    engine = BacktestEngine()
    result = engine.run(df["Close"], signals.reindex(df.index, fill_value="HOLD"))
    m = result["metrics"]

    print("\n" + "="*50)
    print(f"BACKTEST RESULTS — {args.ticker}")
    print("="*50)
    print(f"Total Return:       {m['total_return_pct']:+.2f}%")
    print(f"Annual Return:      {m['annual_return_pct']:+.2f}%")
    print(f"Benchmark Return:   {m['benchmark_return_pct']:+.2f}%")
    print(f"Alpha:              {m['alpha_pct']:+.2f}%")
    print(f"Sharpe Ratio:       {m['sharpe_ratio']:.3f}")
    print(f"Max Drawdown:       {m['max_drawdown_pct']:.2f}%")
    print(f"Win Rate:           {m['win_rate']:.1%}")
    print(f"Total Trades:       {m['n_trades']}")
    print(f"Final Equity:       ${m['final_equity']:,.2f}")
    print("="*50)


def cmd_api(args):
    import uvicorn
    from utils.config import get_config
    cfg = get_config()
    print(f"Starting StockAI API on port {cfg['api']['port']} …")
    uvicorn.run(
        "api.main:app",
        host=cfg["api"]["host"],
        port=cfg["api"]["port"],
        reload=True,
        log_level="info",
    )


def cmd_dashboard(args):
    import subprocess
    print("Starting Streamlit dashboard …")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"])


def main():
    parser = argparse.ArgumentParser(
        prog="stockai",
        description="StockAI — Production Stock Market Prediction System",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Train
    p_train = sub.add_parser("train", help="Train models for a ticker")
    p_train.add_argument("--ticker", default="AAPL")
    p_train.add_argument("--period", default="5y")
    p_train.add_argument("--tune", action="store_true", help="Run Optuna HPO")
    p_train.add_argument("--lstm", action="store_true", help="Include LSTM model")

    # Predict
    p_pred = sub.add_parser("predict", help="Generate next-day prediction")
    p_pred.add_argument("--ticker", default="AAPL")
    p_pred.add_argument("--period", default="1y")

    # Backtest
    p_bt = sub.add_parser("backtest", help="Run backtesting simulation")
    p_bt.add_argument("--ticker", default="AAPL")
    p_bt.add_argument("--period", default="3y")

    # API
    sub.add_parser("api", help="Start FastAPI prediction server")

    # Dashboard
    sub.add_parser("dashboard", help="Start Streamlit dashboard")

    args = parser.parse_args()

    dispatch = {
        "train": cmd_train,
        "predict": cmd_predict,
        "backtest": cmd_backtest,
        "api": cmd_api,
        "dashboard": cmd_dashboard,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
