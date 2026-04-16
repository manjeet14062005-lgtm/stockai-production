"""
api/main.py - Production FastAPI server for StockAI predictions.
"""

import time
import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from utils.config import get_config
from utils.logger import get_logger

logger = get_logger("api")
cfg = get_config()

# ------------------------------------------------------------------ #
# Schemas                                                              #
# ------------------------------------------------------------------ #

class PredictionRequest(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol", json_schema_extra={"example": "AAPL"})
    period: str = Field("1y", description="Historical data period", json_schema_extra={"example": "1y"})
    force_refresh: bool = Field(False, description="Force fresh data fetch")

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, v):
        v = v.upper().strip()
        if not v.isalpha() or len(v) > 10:
            raise ValueError("Invalid ticker format")
        return v

    @field_validator("period")
    @classmethod
    def validate_period(cls, v):
        valid = {"1d","5d","1mo","3mo","6mo","1y","2y","5y","10y","ytd","max"}
        if v not in valid:
            raise ValueError(f"period must be one of {valid}")
        return v


class PredictionResponse(BaseModel):
    ticker: str
    date: str
    current_price: float
    predicted_price: float
    trend: str
    signal: str
    confidence: float
    expected_return_pct: float
    direction_probability: float
    signal_strength: float
    risk_score: float
    model_version: str
    latency_ms: int


class BatchPredictionRequest(BaseModel):
    tickers: List[str] = Field(..., max_length=20)
    period: str = "1y"


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float
    models_loaded: bool


class MetricsResponse(BaseModel):
    total_requests: int
    successful_predictions: int
    failed_predictions: int
    avg_latency_ms: float
    uptime_seconds: float


# ------------------------------------------------------------------ #
# Application state                                                    #
# ------------------------------------------------------------------ #

app_state = {
    "start_time": time.time(),
    "total_requests": 0,
    "successful": 0,
    "failed": 0,
    "latencies": [],
    "pipeline": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load models. Shutdown: cleanup."""
    logger.info("StockAI API starting …")
    try:
        from pipelines.prediction_pipeline import PredictionPipeline
        pipeline = PredictionPipeline()
        pipeline.load_models()
        app_state["pipeline"] = pipeline
        logger.info("Models loaded successfully")
    except FileNotFoundError:
        logger.warning("No trained models found — train models first via training_pipeline")
    except Exception as e:
        logger.error(f"Model load failed: {e}")
    yield
    logger.info("StockAI API shutting down")


# ------------------------------------------------------------------ #
# App                                                                  #
# ------------------------------------------------------------------ #

app = FastAPI(
    title="StockAI Prediction API",
    description="Industrial-grade stock market prediction with ML ensemble",
    version=cfg["app"]["version"],
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["api"]["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log all requests and track metrics."""
    app_state["total_requests"] += 1
    t0 = time.time()
    try:
        response = await call_next(request)
        latency = (time.time() - t0) * 1000
        app_state["latencies"].append(latency)
        # Keep last 1000
        if len(app_state["latencies"]) > 1000:
            app_state["latencies"] = app_state["latencies"][-1000:]
        logger.info(
            f"{request.method} {request.url.path} → {response.status_code} ({latency:.1f}ms)"
        )
        return response
    except Exception as e:
        app_state["failed"] += 1
        logger.error(f"Request failed: {e}")
        raise


# ------------------------------------------------------------------ #
# Endpoints                                                            #
# ------------------------------------------------------------------ #

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=cfg["app"]["version"],
        uptime_seconds=round(time.time() - app_state["start_time"], 1),
        models_loaded=app_state["pipeline"] is not None,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["System"])
async def metrics():
    """Application metrics."""
    lats = app_state["latencies"]
    return MetricsResponse(
        total_requests=app_state["total_requests"],
        successful_predictions=app_state["successful"],
        failed_predictions=app_state["failed"],
        avg_latency_ms=round(sum(lats) / max(len(lats), 1), 2),
        uptime_seconds=round(time.time() - app_state["start_time"], 1),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(req: PredictionRequest):
    """
    Generate next-day prediction for a single stock.

    Returns price forecast, trend direction, trading signal, and confidence.
    """
    if app_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Run training pipeline first.",
        )
    try:
        result = app_state["pipeline"].predict(
            ticker=req.ticker,
            period=req.period,
            force_refresh=req.force_refresh,
        )
        app_state["successful"] += 1
        return PredictionResponse(**result)
    except Exception as e:
        app_state["failed"] += 1
        logger.error(f"Prediction error for {req.ticker}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )


@app.post("/predict/batch", tags=["Predictions"])
async def predict_batch(req: BatchPredictionRequest):
    """Batch predictions for multiple tickers."""
    if app_state["pipeline"] is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    results = app_state["pipeline"].predict_batch(req.tickers)
    return {"predictions": results, "count": len(results)}


@app.get("/predict/{ticker}", response_model=PredictionResponse, tags=["Predictions"])
async def predict_get(
    ticker: str,
    period: str = Query("1y", description="Historical period"),
):
    """GET endpoint for quick predictions (browser / curl friendly)."""
    req = PredictionRequest(ticker=ticker, period=period)
    return await predict(req)


@app.get("/", tags=["System"])
async def root():
    return {
        "name": "StockAI Prediction API",
        "version": cfg["app"]["version"],
        "docs": "/docs",
        "health": "/health",
    }


# ------------------------------------------------------------------ #
# Exception handlers                                                   #
# ------------------------------------------------------------------ #

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=cfg["api"]["host"],
        port=cfg["api"]["port"],
        workers=cfg["api"]["workers"],
        reload=cfg["app"]["debug"],
        log_level=cfg["app"]["log_level"].lower(),
    )
