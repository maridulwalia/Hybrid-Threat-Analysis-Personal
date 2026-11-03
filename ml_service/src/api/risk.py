"""
ml_service/src/api/risk.py
──────────────────────────
FastAPI router for transparent, calibrated incident risk scoring.
Exposes POST /risk/score.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml_service.src.config import settings
from ml_service.src.risk.risk_scorer import (
    SEVERITY_TABLE_PRIMARY,
    IncidentRiskScorer,
)

logger = logging.getLogger("risk_api")

router = APIRouter(prefix="/risk", tags=["Risk Scoring"])

_SCORER_CACHE: Dict[str, Any] = {"scorer": None, "weights_config": None}


def _get_risk_scorer() -> IncidentRiskScorer:
    if _SCORER_CACHE["scorer"] is None:
        weights_path = settings.ARTIFACTS_DIR / "risk" / "risk_weights_v1.json"
        if not weights_path.exists():
            raise FileNotFoundError(f"Risk weights artifact missing at {weights_path}")

        with open(weights_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        _SCORER_CACHE["weights_config"] = cfg
        _SCORER_CACHE["scorer"] = IncidentRiskScorer(
            weights=cfg["weights"],
            n_ref=cfg["N_ref"],
            rule_variant=cfg.get("rule_variant", "Variant_B"),
            severity_table=SEVERITY_TABLE_PRIMARY,
        )
        logger.info(
            f"Initialized IncidentRiskScorer with frozen weights {cfg['weights']} and N_ref={cfg['N_ref']}"
        )

    return _SCORER_CACHE["scorer"]


class SubScoresModel(BaseModel):
    c_ml_contrib: float
    sev_contrib: float
    vol_contrib: float
    rule_contrib: float


class RiskScoreRequest(BaseModel):
    mean_ml_confidence: float = Field(..., ge=0.0, le=1.0, description="Mean ML confidence across incident flows")
    primary_threat: str = Field(..., description="Plurality predicted attack class")
    flow_count: int = Field(..., ge=1, description="Number of correlated constituent flows")
    has_rule_hit: bool = Field(default=False, description="Whether any flow matched a deterministic security rule")
    is_ml_threat: bool = Field(default=True, description="Whether any flow was flagged as a threat by ML")


class RiskScoreResponse(BaseModel):
    risk_score: float = Field(..., ge=0.0, le=100.0)
    severity_tier: str
    severity_value: float
    sub_scores: SubScoresModel
    flow_count_cap_note: str


def _get_severity_tier_name(sev_val: float) -> str:
    if sev_val >= 100.0:
        return "Critical"
    elif sev_val >= 80.0:
        return "High"
    elif sev_val >= 60.0:
        return "Medium"
    elif sev_val >= 40.0:
        return "Low / Volumetric Availability"
    elif sev_val >= 20.0:
        return "Reconnaissance"
    return "Zero"


@router.post("/score", response_model=RiskScoreResponse)
def compute_risk_score(request: RiskScoreRequest) -> RiskScoreResponse:
    """Computes transparent, calibrated incident risk score in [0, 100]
    alongside additive sub-score contributions."""
    try:
        scorer = _get_risk_scorer()
    except Exception as e:
        logger.error(f"Failed to load risk scorer: {e}")
        raise HTTPException(status_code=500, detail=f"Risk scorer init error: {str(e)}")

    record = {
        "p_attack_series": [request.mean_ml_confidence] * request.flow_count,
        "primary_threat": request.primary_threat,
        "n_flows": request.flow_count,
        "r104_any": request.has_rule_hit,
        "has_ml_flag": request.is_ml_threat,
    }

    scored = scorer.score_incident(record)
    sev_val = float(scored["sev_raw"])
    sev_tier = _get_severity_tier_name(sev_val)

    vol_cap_note = (
        f"Volume saturates at N_ref={scorer.n_ref:.0f} flows (S_vol=100.00)"
        if request.flow_count >= scorer.n_ref
        else f"Volume: {request.flow_count} flows (N_ref={scorer.n_ref:.0f})"
    )

    return RiskScoreResponse(
        risk_score=float(scored["risk_score"]),
        severity_tier=sev_tier,
        severity_value=sev_val,
        sub_scores=SubScoresModel(
            c_ml_contrib=float(scored["contrib_cml"]),
            sev_contrib=float(scored["contrib_sev"]),
            vol_contrib=float(scored["contrib_svol"]),
            rule_contrib=float(scored["contrib_brule"]),
        ),
        flow_count_cap_note=vol_cap_note,
    )
