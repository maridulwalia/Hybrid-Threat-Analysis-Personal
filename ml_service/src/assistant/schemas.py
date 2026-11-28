"""
ml_service/src/assistant/schemas.py
───────────────────────────────────
Pydantic contracts for Phase 13b Analyst Assistant (free-text advisory).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


FIXED_CAVEAT_TEXT = (
    "Advisory interpretation of your description, not a detection result. "
    "Detection runs on network-flow features. "
    "'No match' does not mean the activity is benign. "
    "Confirm whether the activity is authorized/expected."
)


class VerdictCategory(str, Enum):
    CONSISTENT_WITH_KNOWN_PATTERN = "consistent_with_known_pattern"
    INSUFFICIENT_DETAIL = "insufficient_detail"
    NO_KNOWN_PATTERN_MATCHED = "no_known_pattern_matched"


class AssistantGenerationMode(str, Enum):
    LLM = "llm"
    KEYWORD_FALLBACK = "keyword_fallback"
    TEMPLATE_FALLBACK = "template_fallback"


class AssistantCandidate(BaseModel):
    label: str = Field(description="Closed-list label from label_technique_map_v2.json or NONE")
    rationale: str = Field(description="Why the description relates to this pattern, citing USER-* IDs")
    citations: List[str] = Field(description="List of USER-* Citation IDs supporting this candidate")


class AssistantAction(BaseModel):
    action_text: str = Field(description="Recommended next step or containment/investigation check")
    phase: str = Field(description="Lifecycle phase (Investigation, Containment, Mitigation, Eradication)")
    knowledge_citations: List[str] = Field(description="List of KNOW-* Citation IDs supporting this action")


class AssistantLLMOutput(BaseModel):
    """Structured output schema for Gemini candidate selection."""
    verdict_category: VerdictCategory
    candidates: List[AssistantCandidate] = Field(default_factory=list, max_length=3)
    checks_to_run_next: List[str] = Field(default_factory=list)
    recommended_actions: List[AssistantAction] = Field(default_factory=list)


class AssistantDescribeRequest(BaseModel):
    text: str = Field(..., description="Free-text analyst description (max 1500 chars)")
    mode: str = Field(default="llm", description="Execution mode: 'llm' or 'fallback_only'")


class AssistantDescribeResponse(BaseModel):
    verdict_category: VerdictCategory
    candidates: List[AssistantCandidate]
    extracted_entities: Dict[str, Dict[str, Any]]
    checks_to_run_next: List[str]
    recommended_actions: List[AssistantAction]
    knowledge_chunks: Dict[str, Dict[str, Any]]
    fixed_caveat: str = FIXED_CAVEAT_TEXT
    generation_mode: AssistantGenerationMode
    model_id: str
