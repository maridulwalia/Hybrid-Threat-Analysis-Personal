"""
ml_service/src/assistant/validator.py
─────────────────────────────────────
Extends DecisionValidator with USER-* / USER-TEXT / KNOW-* citation checks,
closed-list label enforcement, claim-level entity checks, and forbidden-word
regex defense in depth.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Set

from ml_service.src.assistant.schemas import AssistantLLMOutput
from ml_service.src.llm.validator import (
    DecisionValidator,
    IP_REGEX,
    PORT_REGEX,
    TECHNIQUE_REGEX,
)

FORBIDDEN_VERDICT_WORDS_RE = re.compile(
    r"\b(benign|normal|safe|no\s+threat)\b",
    re.IGNORECASE,
)


class AssistantValidator(DecisionValidator):
    """Deterministic validator for Phase 13b Analyst Assistant outputs."""

    VERSION = "assistant_v1.0"

    def __init__(self, bundle_items: Dict[str, Any], allowed_labels: Set[str]) -> None:
        super().__init__({"items": bundle_items})
        self.allowed_labels = set(allowed_labels) | {"NONE"}

    def validate_assistant(self, candidate: Any) -> tuple[bool, List[str], AssistantLLMOutput | None]:
        errors: List[str] = []

        try:
            if isinstance(candidate, dict):
                output = AssistantLLMOutput.model_validate(candidate)
            elif isinstance(candidate, str):
                output = AssistantLLMOutput.model_validate_json(candidate)
            elif isinstance(candidate, AssistantLLMOutput):
                output = candidate
            else:
                return False, [f"Invalid input type: {type(candidate)}"], None
        except Exception as e:
            return False, [f"SchemaValidationError: {e}"], None

        # 1. Closed-list label check & candidate citations (USER-*)
        for idx, cand in enumerate(output.candidates):
            if cand.label not in self.allowed_labels:
                errors.append(f"InvalidCandidateLabelError: '{cand.label}' is not in closed list.")
            if not cand.citations:
                errors.append(f"CandidateCitationError: Candidate #{idx} has empty citations.")
            for cid in cand.citations:
                if cid not in self.item_ids:
                    errors.append(f"UnresolvedCitationsError: Candidate #{idx} cites unknown ID '{cid}'.")
                elif not cid.startswith("USER-"):
                    errors.append(f"CandidateCitationScopeError: Candidate #{idx} must cite USER-* IDs, got '{cid}'.")

            # Claim-level entity check against cited USER-* items
            ips, ports, techs, _, _ = self._get_item_entities(cand.citations)
            for ip in IP_REGEX.findall(cand.rationale):
                if ip not in ips:
                    errors.append(f"ClaimEntityError: IP '{ip}' in candidate #{idx} not in cited {cand.citations}.")
            for cp in PORT_REGEX.findall(cand.rationale):
                if int(cp) not in ports:
                    errors.append(f"ClaimPortError: Port '{cp}' in candidate #{idx} not in cited {cand.citations}.")
            for t in TECHNIQUE_REGEX.findall(cand.rationale):
                if t not in techs:
                    errors.append(f"ClaimTechniqueError: Technique '{t}' in candidate #{idx} not in cited {cand.citations}.")

        # 2. Action grounding: every action must cite at least one KNOW-* ID
        for idx, act in enumerate(output.recommended_actions):
            know_cites = [c for c in act.knowledge_citations if c.startswith("KNOW-") and c in self.item_ids]
            if not know_cites:
                errors.append(f"ActionGroundingError: Action #{idx} does not cite a valid KNOW-* ID.")

        # 3. Forbidden-word regex defense in depth (excluding any verbatim KNOW-* text?
        # Check candidate rationales, checks_to_run_next, and action_text)
        text_parts = [c.rationale for c in output.candidates] + list(output.checks_to_run_next) + [
            a.action_text for a in output.recommended_actions
        ]
        combined = " ".join(text_parts)
        forbidden = FORBIDDEN_VERDICT_WORDS_RE.findall(combined)
        if forbidden:
            errors.append(f"ForbiddenVerdictWordError: Output contains forbidden word '{forbidden[0]}'.")

        if errors:
            return False, errors, None
        return True, [], output
