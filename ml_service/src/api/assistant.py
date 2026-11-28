"""
ml_service/src/api/assistant.py
───────────────────────────────
FastAPI router for Phase 13b Analyst Assistant (free-text advisory).
Exposes POST /assistant/describe with:
  - length cap (<= 1500 chars)
  - control character stripping
  - per-IP in-memory sliding-window rate limit (10 requests / 60s)
  - zero raw-text logging (logs length + sha256 only)
  - zero persistence / zero incident creation
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import APIRouter, HTTPException, Request

from ml_service.src.assistant.extractor import MAX_TEXT_LENGTH, sanitize_user_text
from ml_service.src.assistant.schemas import (
    AssistantDescribeRequest,
    AssistantDescribeResponse,
)
from ml_service.src.assistant.service import describe_activity

logger = logging.getLogger("assistant_api")

router = APIRouter(prefix="/assistant", tags=["Analyst Assistant"])

RATE_LIMIT_MAX = 10
RATE_LIMIT_WINDOW_S = 60.0
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    q = _RATE_BUCKETS[client_ip]
    while q and (now - q[0]) > RATE_LIMIT_WINDOW_S:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded (max 10 requests per minute per IP).",
        )
    q.append(now)


@router.post("/describe", response_model=AssistantDescribeResponse)
def assistant_describe(request: AssistantDescribeRequest, http_req: Request) -> AssistantDescribeResponse:
    """Advisory free-text description analysis. Never creates incidents or alters risk scores."""
    client_ip = (http_req.client.host if http_req.client else None) or "unknown"
    _check_rate_limit(client_ip)

    if len(request.text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Input text exceeds maximum length of {MAX_TEXT_LENGTH} characters.",
        )

    clean_text = sanitize_user_text(request.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Input text must not be empty.")

    text_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:16]
    logger.info(f"assistant_describe request len={len(clean_text)} sha256={text_hash}")

    return describe_activity(clean_text, mode=request.mode)
