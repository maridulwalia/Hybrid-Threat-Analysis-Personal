"""
ml_service/src/api/rag.py
────────────────────────
FastAPI router for grounded cybersecurity knowledge retrieval.
Exposes POST /rag/retrieve.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ml_service.src.config import settings
from ml_service.src.llm.bundle_builder import get_knowledge_items

logger = logging.getLogger("rag_api")

router = APIRouter(prefix="/rag", tags=["RAG Knowledge"])

_CHUNKS_CACHE: Optional[List[Dict[str, Any]]] = None


def _get_all_chunks() -> List[Dict[str, Any]]:
    global _CHUNKS_CACHE
    if _CHUNKS_CACHE is None:
        chunks_path = settings.ARTIFACTS_DIR / "rag" / "chunks_tok256_v1.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks artifact missing at {chunks_path}")
        with open(chunks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            _CHUNKS_CACHE = data["chunks"]
    return _CHUNKS_CACHE


class KnowledgeChunkItem(BaseModel):
    chunk_id: str
    technique_id: str
    technique_name: str
    section_type: str
    source_url: str
    is_generic: bool
    text: str


class RetrieveRequest(BaseModel):
    primary_threat: Optional[str] = Field(default=None, description="Predicted threat label (e.g. 'PortScan', 'FTP-Patator')")
    query_text: Optional[str] = Field(default=None, description="Free-text observable query string")
    top_k: int = Field(default=5, ge=1, le=20)


class RetrieveResponse(BaseModel):
    primary_threat: Optional[str] = None
    query_text: Optional[str] = None
    total_chunks_returned: int
    chunks: List[KnowledgeChunkItem]


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_knowledge(request: RetrieveRequest) -> RetrieveResponse:
    """Retrieves authoritative MITRE ATT&CK / NIST cybersecurity guidance
    grounded in the predicted threat category or observable text."""
    results: List[KnowledgeChunkItem] = []

    if request.primary_threat:
        try:
            items_dict = get_knowledge_items(request.primary_threat)
            for _, item in items_dict.items():
                results.append(
                    KnowledgeChunkItem(
                        chunk_id=item["chunk_id"],
                        technique_id=item["technique_id"],
                        technique_name=item["technique_name"],
                        section_type=item["section_type"],
                        source_url=item["source_url"],
                        is_generic=item["is_generic"],
                        text=item["text"],
                    )
                )
        except Exception as e:
            logger.error(f"Error retrieving mapped knowledge items: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    # If query text provided or more chunks requested, scan token-capped chunks
    if (request.query_text or len(results) < request.top_k) and request.query_text:
        try:
            all_chunks = _get_all_chunks()
            q_lower = request.query_text.lower()
            matched = []
            for c in all_chunks:
                if q_lower in c.get("text", "").lower() or q_lower in c.get("technique_name", "").lower():
                    matched.append(c)
                    if len(matched) >= request.top_k:
                        break

            for c in matched:
                results.append(
                    KnowledgeChunkItem(
                        chunk_id=c.get("chunk_id", "chunk_unknown"),
                        technique_id=c.get("technique_id", "N/A"),
                        technique_name=c.get("technique_name", "Unknown"),
                        section_type=c.get("section_type", "general"),
                        source_url=f"https://attack.mitre.org/techniques/{c.get('technique_id', '').replace('.', '/')}/",
                        is_generic=False,
                        text=c.get("text", "")[:300],
                    )
                )
        except Exception as e:
            logger.warning(f"Secondary chunk search encountered warning: {e}")

    # Deduplicate by chunk_id
    seen_ids = set()
    unique_results = []
    for r in results:
        if r.chunk_id not in seen_ids:
            seen_ids.add(r.chunk_id)
            unique_results.append(r)
        if len(unique_results) >= request.top_k:
            break

    return RetrieveResponse(
        primary_threat=request.primary_threat,
        query_text=request.query_text,
        total_chunks_returned=len(unique_results),
        chunks=unique_results,
    )

