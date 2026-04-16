"""
dashboard/app.py - Streamlit dashboard for StockAI.

Run locally:   streamlit run dashboard/app.py
Run in Docker: handled by Dockerfile.dashboard (PYTHONPATH=/app)
"""

# FIX 3: Ensure the project root is on sys.path when the dashboard is launched
# directly (e.g. `streamlit run dashboard/app.py` from inside the dashboard/
# directory, or from any working directory other than the project root).
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent   # dashboard/ -> project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from utils.config import get_config

cfg = get_config()
# Allow overriding API URL via environment variable for Docker vs local usage
import os
API_URL = os.environ.get("STOCKAI_API_URL", cfg["dashboard"]["api_url"])

# ------------------------------------------------------------------ #
# Page config                                                          #
# ------------------------------------------------------------------ #

st.set_page_config(
    page_title="StockAI Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border: 1px solid #3d4166;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
    }
    .signal-buy  { color: #00d4aa; font-weight: bold; font-size: 1.4rem; }
    .signal-sell { color: #ff4b6e; font-weight: bold; font-size: 1.4rem; }
    .signal-hold { color: #ffd700; font-weight: bold; font-size: 1.4rem; }
    .stPlotlyChart { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ #
# API helpers                                                          #
# ------------------------------------------------------------------ #

from pipelines.prediction_pipeline import PredictionPipeline

@st.cache_resource
def load_pipeline():
    pipe = PredictionPipeline()
    pipe.load_models()
    return pipe


@st.cache_data(ttl=300)
def fetch_prediction(ticker: str, period: str = "1y") -> Optional[Dict]:
    try:
        pipe = load_pipeline()
        result = pipe.predict(ticker, period)
        return result
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


@st.cache_data(ttl=600)
def fetch_stock_data(ticker: str, period: str = "2y") -> Optional[pd.DataFrame]:
    """Fetch OHLCV data locally (bypass API for chart data)."""
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if df.empty:
            return None
        df["Returns"] = df["Close"].pct_change()
        return df
    except Exception as e:
        st.error(f"Data fetch error: {e}")
        return None


def check_api_health() -> bool:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


# ------------------------------------------------------------------ #
# Charts                                                               #
# ------------------------------------------------------------------ #

def candlestick_chart(df: pd.DataFrame, ticker: str, pred: Optional[Dict] = None) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.6, 0.2, 0.2],
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f"{ticker} Price", "Volume", "RSI"),
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="OHLC",
            increasing_line_color="#00d4aa",
            decreasing_line_color="#ff4b6e",
        ),
        row=1, col=1,
    )

    # SMA 20 & 50
    df_copy = df.copy()
    df_copy["SMA20"] = df["Close"].rolling(20).mean()
    df_copy["SMA50"] = df["Close"].rolling(50).mean()
    fig.add_trace(go.Scatter(x=df.index, y=df_copy["SMA20"], name="SMA 20", line=dict(color="#ffd700", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df_copy["SMA50"], name="SMA 50", line=dict(color="#a78bfa", width=1)), row=1, col=1)

    # Predicted price marker
    if pred:
        tomorrow = df.index[-1] + timedelta(days=1)
        fig.add_trace(
            go.Scatter(
                x=[tomorrow],
                y=[pred["predicted_price"]],
                mode="markers+text",
                marker=dict(size=12, color="#ffd700", symbol="star"),
                text=[f"Pred: ${pred['predicted_price']:.2f}"],
                textposition="top right",
                name="Prediction",
            ),
            row=1, col=1,
        )

    # Volume
    colors = ["#00d4aa" if r >= 0 else "#ff4b6e" for r in df["Returns"].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=colors, opacity=0.7), row=2, col=1)

    # RSI
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / (loss + 1e-9)))
    fig.add_trace(go.Scatter(x=df.index, y=rsi, name="RSI", line=dict(color="#60a5fa", width=1.5)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ff4b6e", opacity=0.5, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#00d4aa", opacity=0.5, row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=700,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        font=dict(color="#e2e8f0"),
        margin=dict(l=40, r=20, t=40, b=20),
    )
    return fig


def equity_curve_chart(equity: pd.Series, benchmark: pd.Series) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity / equity.iloc[0] * 100 - 100,
        name="Strategy", line=dict(color="#00d4aa", width=2), fill="tozeroy", fillcolor="rgba(0,212,170,0.1)"
    ))
    fig.add_trace(go.Scatter(
        x=benchmark.index, y=benchmark / benchmark.iloc[0] * 100 - 100,
        name="Buy & Hold", line=dict(color="#a78bfa", width=2, dash="dash")
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        title="Cumulative Returns (%)",
        yaxis_title="Return (%)",
        height=350,
        margin=dict(l=40, r=20, t=40, b=20),
    )
    return fig


# ------------------------------------------------------------------ #
# Main app                                                             #
# ------------------------------------------------------------------ #

def main():
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/stock-market.png", width=60)
        st.title("StockAI")
        st.markdown("---")

        ticker = st.text_input("Ticker Symbol", value="AAPL", max_chars=10).upper()
        period = st.selectbox("Historical Period", ["6mo", "1y", "2y", "5y"], index=1)
        auto_refresh = st.checkbox("Auto-refresh (5 min)", value=False)
        st.markdown("---")

        api_ok = check_api_health()
        if api_ok:
            st.success("🟢 API Online")
        else:
            st.error("🔴 API Offline")

        st.markdown("---")
        st.caption(f"StockAI v{cfg['app']['version']}")

    # Header
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title(f"📈 {ticker} — AI Prediction Dashboard")
        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    with col2:
        if st.button("🔄 Refresh", type="primary"):
            st.cache_data.clear()
            st.rerun()

    # Fetch data
    with st.spinner(f"Loading {ticker} data …"):
        df = fetch_stock_data(ticker, period)

    if df is None or df.empty:
        st.error(f"No data found for {ticker}")
        return

    # Prediction
    pred = None
    if api_ok:
        with st.spinner("Getting AI prediction …"):
            pred = fetch_prediction(ticker, "1y")

    # ---- KPI row ----
    current_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[-2]) if len(df) > 1 else current_price
    price_change = (current_price - prev_price) / prev_price * 100

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Current Price", f"${current_price:.2f}", f"{price_change:+.2f}%")
    with col2:
        if pred:
            st.metric("Predicted Price", f"${pred['predicted_price']:.2f}",
                      f"{pred['expected_return_pct']:+.2f}%")
        else:
            st.metric("Predicted Price", "—")
    with col3:
        if pred:
            sig = pred["signal"]
            st.metric("Signal", sig)
        else:
            st.metric("Signal", "—")
    with col4:
        if pred:
            conf_pct = round(pred["confidence"] * 100, 1)
            st.metric("Confidence", f"{conf_pct}%")
        else:
            st.metric("Confidence", "—")
    with col5:
        vol = df["Returns"].std() * np.sqrt(252) * 100
        st.metric("Annual Volatility", f"{vol:.1f}%")

    st.markdown("---")

    # Signal panel
    if pred:
        sig = pred["signal"]
        sig_color = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(sig, "⚪")
        trend_icon = "📈" if pred["trend"] == "UP" else "📉"

        with st.container():
            c1, c2, c3 = st.columns(3)
            with c1:
                st.info(f"{sig_color} **Signal: {sig}**\n\nStrength: {pred['signal_strength']:.3f}")
            with c2:
                st.info(f"{trend_icon} **Trend: {pred['trend']}**\n\nProb(UP): {pred['direction_probability']:.1%}")
            with c3:
                risk_label = "LOW" if pred["risk_score"] < 0.3 else ("MED" if pred["risk_score"] < 0.6 else "HIGH")
                st.info(f"⚠️ **Risk: {risk_label}**\n\nScore: {pred['risk_score']:.3f}")

    # Chart
    st.plotly_chart(candlestick_chart(df, ticker, pred), use_container_width=True)

    # Stats
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Performance Stats")
        returns = df["Returns"].dropna()
        sharpe = returns.mean() / (returns.std() + 1e-9) * np.sqrt(252)
        roll_max = df["Close"].cummax()
        max_dd = ((df["Close"] - roll_max) / roll_max).min() * 100

        stats = {
            "1D Return": f"{price_change:+.2f}%",
            "1M Return": f"{df['Close'].pct_change(21).iloc[-1]*100:+.2f}%" if len(df) > 21 else "—",
            "YTD Return": f"{(current_price/df['Close'].iloc[0]-1)*100:+.2f}%",
            "Sharpe (1Y)": f"{sharpe:.2f}",
            "Max Drawdown": f"{max_dd:.2f}%",
            "Avg Volume": f"{df['Volume'].tail(20).mean()/1e6:.1f}M",
        }
        st.dataframe(pd.DataFrame(stats.items(), columns=["Metric", "Value"]), hide_index=True)

    with col2:
        st.subheader("📡 Model Details")
        if pred:
            model_stats = {
                "Model Version": pred.get("model_version", "—"),
                "Prediction Date": pred.get("date", "—"),
                "Latency": f"{pred.get('latency_ms', '—')} ms",
                "Expected Return": f"{pred['expected_return_pct']:+.2f}%",
                "Direction Prob": f"{pred['direction_probability']:.1%}",
                "Risk Score": f"{pred['risk_score']:.3f}",
            }
            st.dataframe(pd.DataFrame(model_stats.items(), columns=["Field", "Value"]), hide_index=True)
        else:
            st.info("Start the API server to see model predictions")

    # Auto-refresh
    if auto_refresh:
        time.sleep(300)
        st.rerun()


if __name__ == "__main__":
    main()
