"""
ml_service/src/api/decision.py
──────────────────────────────
FastAPI router for grounded analyst decision support.
Exposes POST /decision/recommend with 100% fail-safe fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml_service.src.config import settings
from ml_service.src.llm.bundle_builder import build_evidence_bundle
from ml_service.src.llm.client import LLMClientAdapter
from ml_service.src.llm.fallback_template import generate_fallback_decision
from ml_service.src.llm.schemas import DecisionOutput
from ml_service.src.llm.validator import DecisionValidator

logger = logging.getLogger("decision_api")

router = APIRouter(prefix="/decision", tags=["Decision Support"])

_CLIENT_INSTANCE: Optional[LLMClientAdapter] = None
_VALIDATOR_INSTANCE: Optional[DecisionValidator] = None


def _get_client() -> LLMClientAdapter:
    global _CLIENT_INSTANCE
    if _CLIENT_INSTANCE is None:
        _CLIENT_INSTANCE = LLMClientAdapter(
            api_key=settings.GEMINI_API_KEY,
            model_id=settings.GEMINI_MODEL,
        )
    return _CLIENT_INSTANCE


def _get_validator() -> DecisionValidator:
    global _VALIDATOR_INSTANCE
    if _VALIDATOR_INSTANCE is None:
        _VALIDATOR_INSTANCE = DecisionValidator()
    return _VALIDATOR_INSTANCE


class DecisionRequest(BaseModel):
    incident: Dict[str, Any] = Field(
        ...,
        description="Incident record conforming strictly to Operational Serving Schema v1.1",
    )
    top2_prediction: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional dict with predicted_class, confidence, runner_up_class, runner_up_confidence, p_attack",
    )
    shap_top_features: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional list of SHAP feature attributions for representative flow",
    )
    rule_evaluation: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional rule evaluation output (matched_rule_ids, r104_hit)",
    )
    mode: str = Field(
        default="llm",
        description="Execution mode: 'llm' (with fail-safe fallback) or 'fallback_only'",
    )


@router.post("/recommend", response_model=DecisionOutput)
def generate_recommendation(request: DecisionRequest) -> DecisionOutput:
    """Generates grounded analyst guidance from an operational incident.
    Enforces closed-world verification and provides 100% fail-safe deterministic fallback."""
    # 1. Format optional components & build structured Evidence Bundle
    top2_tuple = None
    if request.top2_prediction:
        if isinstance(request.top2_prediction, (list, tuple)) and len(request.top2_prediction) == 4:
            top2_tuple = tuple(request.top2_prediction)
        elif isinstance(request.top2_prediction, dict):
            top2_tuple = (
                request.top2_prediction.get("predicted_class", ""),
                float(request.top2_prediction.get("confidence", 0.0)),
                request.top2_prediction.get("runner_up_class", ""),
                float(request.top2_prediction.get("runner_up_confidence", 0.0)),
            )

    shap_dict = None
    if request.shap_top_features:
        if isinstance(request.shap_top_features, dict):
            shap_dict = request.shap_top_features
        elif isinstance(request.shap_top_features, list):
            shap_dict = {f"SHAP-{i+1}": item for i, item in enumerate(request.shap_top_features)}

    try:
        bundle = build_evidence_bundle(
            incident=request.incident,
            top2_predictions=top2_tuple,
            shap_items=shap_dict,
        )
    except Exception as e:
        logger.error(f"Bundle generation failed: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to build evidence bundle: {str(e)}")

    # 2. If fallback_only requested, generate immediately
    if request.mode == "fallback_only":
        logger.info(f"Generating deterministic fallback for incident #{request.incident.get('incident_id')}")
        return generate_fallback_decision(bundle)

    # 3. Otherwise, invoke LLMClientAdapter
    client = _get_client()
    try:
        record = client.generate_decision(bundle)
        return record.payload
    except Exception as e:
        logger.warning(
            f"Client generation or validation failed ({e}); invoking deterministic fail-safe fallback."
        )
        return generate_fallback_decision(bundle)
