"""
ml_service/src/api/inference.py
───────────────────────────────
FastAPI router for real-time flow inference and rule evaluation.
Exposes POST /predict/flow for single or mini-batch classification.
"""

from __future__ import annotations

import logging
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml_service.src.config import settings
from ml_service.src.rules.rule_engine import SecurityRuleEngine

logger = logging.getLogger("inference_api")

router = APIRouter(prefix="/predict", tags=["Inference"])

# ── Global Singleton Model Cache ─────────────────────────────────────────────
_MODEL_CACHE: Dict[str, Any] = {
    "model": None,
    "scaler": None,
    "label_encoder": None,
    "feature_names": None,
    "rule_engine": None,
    "explainer": None,
}
_CACHE_LOCK = threading.Lock()


def _get_feature_names() -> List[str]:
    if _MODEL_CACHE["feature_names"] is None:
        parquet_path = settings.ARTIFACTS_DIR / "splits" / "X_test_v1.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Feature schema not found at {parquet_path}")
        schema = pq.read_schema(parquet_path)
        _MODEL_CACHE["feature_names"] = list(schema.names)
    return _MODEL_CACHE["feature_names"]


def _get_inference_components():
    """Lazily load scaler, label encoder, XGBoost model, and rule engine."""
    if _MODEL_CACHE["model"] is None:
        with _CACHE_LOCK:
            if _MODEL_CACHE["model"] is None:
                splits_dir = settings.ARTIFACTS_DIR / "splits"
                models_dir = settings.MODELS_DIR

                scaler_path = splits_dir / "scaler_v1.pkl"
                encoder_path = splits_dir / "label_encoder_v1.pkl"
                model_path = models_dir / "xgb_baseline_category_v1.json"

                if not scaler_path.exists():
                    raise FileNotFoundError(f"Scaler missing at {scaler_path}")
                if not encoder_path.exists():
                    raise FileNotFoundError(f"Encoder missing at {encoder_path}")
                if not model_path.exists():
                    raise FileNotFoundError(f"XGBoost model missing at {model_path}")

                logger.info("Loading inference artifacts into memory...")
                with open(scaler_path, "rb") as f:
                    _MODEL_CACHE["scaler"] = pickle.load(f)

                with open(encoder_path, "rb") as f:
                    _MODEL_CACHE["label_encoder"] = pickle.load(f)

                clf = xgb.XGBClassifier()
                clf.load_model(str(model_path))
                _MODEL_CACHE["rule_engine"] = SecurityRuleEngine()
                _get_feature_names()
                # Assign model last so concurrent readers never observe partial cache state.
                _MODEL_CACHE["model"] = clf
                logger.info("Inference artifacts loaded successfully.")

    return (
        _MODEL_CACHE["scaler"],
        _MODEL_CACHE["label_encoder"],
        _MODEL_CACHE["model"],
        _MODEL_CACHE["feature_names"],
        _MODEL_CACHE["rule_engine"],
    )


# ── Request / Response Schemas ───────────────────────────────────────────────
class FlowPredictionRequest(BaseModel):
    row_id: Optional[int] = Field(default=None, description="Optional flow row identifier")
    features: Union[Dict[str, float], List[float]] = Field(
        ...,
        description="Either dict of 76 raw feature name->value or list of 76 values in canonical column order.",
    )
    destination_port: Optional[int] = Field(
        default=None,
        description="Destination port (required for deterministic security rule R104 evaluation)",
    )


class FlowPredictionResponse(BaseModel):
    row_id: Optional[int] = None
    predicted_class: str
    confidence: float
    runner_up_class: str
    runner_up_confidence: float
    margin_caveat: bool = Field(
        ...,
        description="True if delta between top-2 confidence values < 0.15 (ambiguous boundary).",
    )
    p_attack: float
    r104_flag: bool
    is_flagged: bool
    class_probabilities: Dict[str, float]


@router.post("/flow", response_model=FlowPredictionResponse)
def predict_flow(request: FlowPredictionRequest) -> FlowPredictionResponse:
    """Classifies a network flow using Phase 5 XGBoost, extracts runner-up margin caveats,
    evaluates Phase 7 deterministic security rules, and reports full threat probabilities."""
    try:
        scaler, encoder, model, feature_names, rule_engine = _get_inference_components()
    except Exception as e:
        logger.error(f"Failed to load model artifacts: {e}")
        raise HTTPException(status_code=500, detail=f"Model loading error: {str(e)}")

    # 1. Format raw input features
    if isinstance(request.features, dict):
        raw_vals = []
        for name in feature_names:
            if name not in request.features:
                raise HTTPException(
                    status_code=400,
                    detail=f"Missing feature: '{name}' in request features dict.",
                )
            raw_vals.append(float(request.features[name]))
        raw_array = np.array([raw_vals], dtype=np.float32)
    elif isinstance(request.features, list):
        if len(request.features) != len(feature_names):
            raise HTTPException(
                status_code=400,
                detail=f"Expected {len(feature_names)} features, got {len(request.features)}.",
            )
        raw_array = np.array([request.features], dtype=np.float32)
    else:
        raise HTTPException(status_code=400, detail="Invalid feature format.")

    # 2. Scale features & predict probabilities
    scaled_array = scaler.transform(raw_array)
    probs = model.predict_proba(scaled_array)[0]

    # 3. Extract top-2 classes
    classes = encoder.classes_
    top_indices = np.argsort(probs)[::-1]
    idx1, idx2 = top_indices[0], top_indices[1]

    pred_class = str(classes[idx1])
    conf = float(probs[idx1])
    runner_up_class = str(classes[idx2])
    runner_up_conf = float(probs[idx2])
    margin_caveat = bool((conf - runner_up_conf) < 0.15)

    # 4. Binary p_attack (1.0 - p_benign)
    benign_idx = np.where(classes == "BENIGN")[0]
    p_benign = float(probs[benign_idx[0]]) if len(benign_idx) > 0 else 0.0
    p_attack = float(np.clip(1.0 - p_benign, 0.0, 1.0))

    # 5. Rule evaluation (R104)
    r104_hit = False
    if request.destination_port is not None:
        raw_flow_dict = {
            name: raw_array[0, col_i] for col_i, name in enumerate(feature_names)
        }
        raw_flow_dict["Destination Port"] = int(request.destination_port)
        eval_result = rule_engine.evaluate_flow(raw_flow_dict)
        matched_ids = eval_result.get("matched_rule_ids", []) if isinstance(eval_result, dict) else getattr(eval_result, "matched_rule_ids", [])
        r104_hit = bool("R104_PORT_BRUTE_FORCE" in matched_ids)

    is_flagged = bool((pred_class != "BENIGN") or r104_hit)
    class_probs_dict = {str(c): float(p) for c, p in zip(classes, probs)}

    return FlowPredictionResponse(
        row_id=request.row_id,
        predicted_class=pred_class,
        confidence=conf,
        runner_up_class=runner_up_class,
        runner_up_confidence=runner_up_conf,
        margin_caveat=margin_caveat,
        p_attack=p_attack,
        r104_flag=r104_hit,
        is_flagged=is_flagged,
        class_probabilities=class_probs_dict,
    )


explain_router = APIRouter(prefix="/explain", tags=["Explainability"])


@explain_router.post("/flow")
def explain_flow(request: FlowPredictionRequest) -> Dict[str, Any]:
    """Computes SHAP top-5 contributions for a single network flow using get_top_k_contributions."""
    import shap
    from ml_service.src.shap_explain import get_top_k_contributions

    try:
        scaler, encoder, model, feature_names, _ = _get_inference_components()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model loading error: {str(e)}")

    if isinstance(request.features, dict):
        raw_vals = []
        for name in feature_names:
            if name not in request.features:
                raise HTTPException(status_code=400, detail=f"Missing feature: '{name}'")
            raw_vals.append(float(request.features[name]))
        raw_array = np.array([raw_vals], dtype=np.float32)
    elif isinstance(request.features, list):
        if len(request.features) != len(feature_names):
            raise HTTPException(status_code=400, detail=f"Expected {len(feature_names)} features, got {len(request.features)}.")
        raw_array = np.array([request.features], dtype=np.float32)
    else:
        raise HTTPException(status_code=400, detail="Invalid feature format.")

    scaled_array = scaler.transform(raw_array)
    probs = model.predict_proba(scaled_array)[0]
    idx1 = int(np.argmax(probs))
    pred_class = str(encoder.classes_[idx1])

    if _MODEL_CACHE["explainer"] is None:
        with _CACHE_LOCK:
            if _MODEL_CACHE["explainer"] is None:
                _MODEL_CACHE["explainer"] = shap.TreeExplainer(
                    model.get_booster(), feature_perturbation="tree_path_dependent"
                )
    explainer = _MODEL_CACHE["explainer"]
    shap_vals = explainer.shap_values(scaled_array)
    # shap_vals shape: (1, n_features, n_classes) or list of (1, n_features)
    if isinstance(shap_vals, list):
        row_shap = np.column_stack([sv[0] for sv in shap_vals])
    else:
        row_shap = shap_vals[0]

    contrib = get_top_k_contributions(row_shap, feature_names, class_idx=idx1, k=5)
    return {
        "row_id": request.row_id,
        "predicted_class": pred_class,
        "confidence": float(probs[idx1]),
        "shap_top_5": contrib,
    }
