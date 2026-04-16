# 📈 StockAI — Industrial-Grade Stock Market Prediction System

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green)
![License](https://img.shields.io/badge/license-MIT-blue)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-orange)

A **production-ready, end-to-end stock market prediction system** with ML ensemble, REST API, interactive dashboard, backtesting engine, and full CI/CD deployment.

---

## 🏗️ Architecture

```
stockai/
├── configs/            # YAML configuration
├── data/               # Ingestion pipeline (yfinance + retry + validation)
├── features/           # Technical indicators, lag/rolling features, sentiment
├── models/             # LSTM, XGBoost, LightGBM, Ensemble
├── pipelines/          # Training + prediction orchestration
├── api/                # FastAPI REST server
├── dashboard/          # Streamlit UI
├── backtesting/        # Trading simulation engine
├── utils/              # Config, logging, risk management, monitoring
├── tests/              # Pytest unit tests
├── docker/             # Dockerfiles + docker-compose + nginx
└── ci_cd/              # GitHub Actions workflow
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/you/stockai.git
cd stockai
pip install -r requirements.txt
```

### 2. Train Models

```bash
python main.py train --ticker AAPL --period 5y
```

Optional flags:
- `--tune` — run Optuna hyperparameter optimisation (slower, better)
- `--lstm` — include LSTM in ensemble (requires TensorFlow)

### 3. Run Prediction

```bash
python main.py predict --ticker AAPL
```

### 4. Backtest

```bash
python main.py backtest --ticker AAPL --period 3y
```

### 5. Start API Server

```bash
python main.py api
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 6. Start Dashboard

```bash
python main.py dashboard
# Dashboard at http://localhost:8501
```

---

## 🐳 Docker Deployment

```bash
cd docker
docker compose up --build -d
```

Services:
| Service   | URL                        |
|-----------|----------------------------|
| API       | http://localhost:8000      |
| Dashboard | http://localhost:8501      |
| API Docs  | http://localhost:8000/docs |

---

## ☁️ Cloud Deployment

### Option A: Render (Beginner-Friendly)
1. Fork this repo
2. Create two Render services (Web Service) pointing to:
   - `Dockerfile.api` → API service
   - `Dockerfile.dashboard` → Dashboard service
3. Add `RENDER_DEPLOY_HOOK_API` and `RENDER_DEPLOY_HOOK_DASH` as GitHub secrets

### Option B: AWS EC2
```bash
# On EC2 (Ubuntu 22.04):
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2
git clone https://github.com/you/stockai.git
cd stockai/docker
docker compose up -d
```
Add GitHub secrets: `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY`

---

## 🌐 API Reference

| Method | Endpoint         | Description                    |
|--------|------------------|--------------------------------|
| GET    | /health          | Health check                   |
| GET    | /metrics         | Application metrics            |
| POST   | /predict         | Predict for a ticker (JSON)    |
| GET    | /predict/{ticker}| Quick prediction (GET)         |
| POST   | /predict/batch   | Batch predictions              |

**Example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "period": "1y"}'
```

**Response:**
```json
{
  "ticker": "AAPL",
  "date": "2024-01-15",
  "current_price": 185.50,
  "predicted_price": 187.20,
  "trend": "UP",
  "signal": "BUY",
  "confidence": 0.72,
  "expected_return_pct": 0.92,
  "direction_probability": 0.68,
  "risk_score": 0.25,
  "model_version": "AAPL_20240115_120000",
  "latency_ms": 145
}
```

---

## 🤖 Models

| Model    | Task           | Algorithm              |
|----------|----------------|------------------------|
| XGBoost  | Regression     | Gradient Boosted Trees |
| XGBoost  | Classification | Gradient Boosted Trees |
| LightGBM | Regression     | Gradient Boosted Trees |
| LightGBM | Classification | Gradient Boosted Trees |
| LSTM     | Regression     | Deep Learning (opt.)   |
| Ensemble | Both           | Weighted average       |

---

## 📊 Features (70+ engineered features)

- **RSI**, **MACD** (line + signal + histogram), **Bollinger Bands** (width + position)
- **EMA** (9, 21, 50, 200), **SMA** (10, 20, 50, 200)
- **ATR**, **OBV**, **Stochastic %K/%D**, **Williams %R**, **CCI**
- **Momentum** (10d, 20d), **Rate of Change**
- **Lag features** (1, 2, 3, 5, 10 days)
- **Rolling stats** (mean, std, skew over 5/10/20 days)
- **Volume ratio**, **Golden/Death Cross**
- **News sentiment score** (FinBERT / VADER)

---

## 📉 Backtesting

Simulates a realistic trading strategy with:
- 0.1% transaction cost + 0.05% slippage
- Stop-loss (5%) + Take-profit (15%)
- Kelly Criterion position sizing
- Benchmark comparison vs Buy & Hold
- Metrics: Sharpe, Max Drawdown, Win Rate, Calmar

---

## ⚠️ Risk Management

- Stop-loss / take-profit levels (ATR-based or fixed %)
- Kelly Criterion position sizing
- Portfolio-level drawdown limits
- VaR / CVaR computation

---

## 🧪 Testing

```bash
pytest tests/ -v --tb=short --cov=.
```

Tests cover:
- Data ingestion (validation, anomaly detection)
- Feature engineering (no leakage, indicator ranges)
- XGBoost / LightGBM models
- Ensemble signal generation
- Backtesting engine
- Risk management calculations
- FastAPI endpoints (mocked pipeline)

---

## 🔄 CI/CD

GitHub Actions pipeline:
1. **Test** (Python 3.10 + 3.11, coverage report)
2. **Security scan** (Bandit + Safety)
3. **Docker build & push** (GitHub Container Registry)
4. **Auto-deploy** (Render webhook or AWS EC2 SSH)
5. **Post-deploy health check**

---

## ⚙️ Configuration

All settings in `configs/config.yaml`. Key sections:

```yaml
data:
  default_ticker: AAPL
  default_period: 5y

models:
  xgboost:
    n_estimators: 500
    max_depth: 6

risk:
  stop_loss_pct: 0.05
  take_profit_pct: 0.15
  max_position_size: 0.20
```

Environment variable overrides:
- `STOCKAI_API_PORT`
- `STOCKAI_LOG_LEVEL`
- `NEWS_API_KEY`

---

## ⚠️ Disclaimer

This system is for **educational and research purposes only**.  
It does **not constitute financial advice**.  
Past performance does not guarantee future results.  
Always do your own research before making any investment decisions.

---

## 📄 License

MIT License — see `LICENSE`
