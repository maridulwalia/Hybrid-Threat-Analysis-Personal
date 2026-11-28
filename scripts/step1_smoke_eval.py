"""
scripts/step1_smoke_eval.py
───────────────────────────
Step 1.7: Runs the pre-hashed 24-case smoke evaluation on Phase 13b Analyst
Assistant in fallback mode (zero API calls) and computes Wilson 95% CIs.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml_service.src.assistant.service import describe_activity


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    inputs_path = _ROOT / "artifacts" / "assistant" / "smoke_eval_inputs_v1.json"
    sha_path = _ROOT / "artifacts" / "assistant" / "smoke_eval_inputs_v1.sha256"

    raw_bytes = inputs_path.read_bytes()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    sha_path.write_text(f"{file_hash}  {inputs_path.name}\n", encoding="utf-8")
    print(f"Pre-run SHA-256 of {inputs_path.name}: {file_hash}")

    cases = json.loads(raw_bytes.decode("utf-8"))["cases"]
    assert len(cases) == 24

    results = []
    atk_hits = 0
    atk_total = 0
    ben_consistent = 0
    ben_total = 0
    amb_consistent = 0
    amb_total = 0

    for c in cases:
        resp = describe_activity(c["text"], mode="fallback_only")
        top3 = [cand.label for cand in resp.candidates]
        verdict = resp.verdict_category.value
        grp = c["group"]
        gold = c["gold_label"]

        if grp == "attack_like":
            atk_total += 1
            if gold in top3:
                atk_hits += 1
        elif grp == "benign":
            ben_total += 1
            if verdict == "consistent_with_known_pattern":
                ben_consistent += 1
        elif grp == "ambiguous":
            amb_total += 1
            if verdict == "consistent_with_known_pattern":
                amb_consistent += 1

        results.append({
            "id": c["id"],
            "group": grp,
            "gold_label": gold,
            "verdict_category": verdict,
            "top3_candidates": top3,
            "generation_mode": resp.generation_mode.value,
        })

    p_atk, lo_atk, hi_atk = wilson_ci(atk_hits, atk_total)
    p_ben, lo_ben, hi_ben = wilson_ci(ben_consistent, ben_total)
    p_amb, lo_amb, hi_amb = wilson_ci(amb_consistent, amb_total)

    summary = {
        "inputs_sha256": file_hash,
        "mode": "keyword_fallback",
        "attack_like_gold_in_top3": {
            "hits": atk_hits,
            "total": atk_total,
            "rate": round(p_atk, 4),
            "wilson_95_ci": [round(lo_atk, 4), round(hi_atk, 4)],
        },
        "benign_flagged_consistent": {
            "count": ben_consistent,
            "total": ben_total,
            "rate": round(p_ben, 4),
            "wilson_95_ci": [round(lo_ben, 4), round(hi_ben, 4)],
        },
        "ambiguous_flagged_consistent": {
            "count": amb_consistent,
            "total": amb_total,
            "rate": round(p_amb, 4),
            "wilson_95_ci": [round(lo_amb, 4), round(hi_amb, 4)],
        },
        "results": results,
    }

    out_path = _ROOT / "artifacts" / "assistant" / "smoke_eval_results_v1.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
