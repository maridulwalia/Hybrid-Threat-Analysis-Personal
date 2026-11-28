"""
ml_service/main.py
──────────────────
FastAPI application entry point for the ML / XAI / RAG / Decision Support service.

Exposes:
  - GET  /health           — liveness probe and memory telemetry
  - POST /predict/flow     — real-time flow classification and rule evaluation
  - POST /risk/score       — calibrated transparent incident risk scoring
  - POST /rag/retrieve     — grounded ATT&CK / NIST guidance retrieval
  - POST /decision/recommend — grounded decision support with fail-safe fallback

Run locally:
    uvicorn main:app --reload --port 8000
"""

import os
import sys
import time
from pathlib import Path

# Ensure project root directory is on sys.path
_ML_DIR = Path(__file__).resolve().parent
_ROOT = _ML_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import psutil
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from ml_service.src.api.assistant import router as assistant_router
from ml_service.src.api.decision import router as decision_router
from ml_service.src.api.inference import explain_router, router as inference_router
from ml_service.src.api.rag import router as rag_router
from ml_service.src.api.risk import router as risk_router
from ml_service.src.config import settings

app = FastAPI(
    title="Hybrid Threat Analysis — ML Service",
    description=(
        "Python/FastAPI service providing ML inference, deterministic rules, "
        "calibrated risk scoring, RAG knowledge retrieval, and grounded decision support."
    ),
    version="1.0.0",
)

# Allow the Node/Express backend and the Next.js dev server to call this service.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4000",   # Express backend
        "http://localhost:3000",   # Next.js frontend (dev)
        "*",                       # Permissive for local development & Docker testing
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register modular routers
app.include_router(inference_router)
app.include_router(explain_router)
app.include_router(risk_router)
app.include_router(rag_router)
app.include_router(decision_router)
app.include_router(assistant_router)

_START_TIME = time.time()
_PROCESS = psutil.Process(os.getpid())


@app.get("/health", tags=["System"])
def health_check():
    """Liveness probe. Returns service status, uptime, and memory consumption.
    The Express backend pings this endpoint on startup to verify
    the ML service is reachable and within the memory budget (< 500 MB).
    """
    rss_mb = round(_PROCESS.memory_info().rss / (1024 * 1024), 2)
    return {
        "status": "ok",
        "service": "ml_service",
        "version": "1.0.0",
        "uptime_seconds": round(time.time() - _START_TIME, 1),
        "memory_rss_mb": rss_mb,
        "memory_budget_ceiling_mb": 500.0,
        "within_memory_budget": bool(rss_mb < 500.0),
        "dataset_dir": str(settings.DATASET_DIR),
        "models_dir": str(settings.MODELS_DIR),
        "gemini_model": settings.GEMINI_MODEL,
        "subsystems": {
            "inference": True,
            "risk_scoring": True,
            "rag": True,
            "decision_support": True,
        },
    }
