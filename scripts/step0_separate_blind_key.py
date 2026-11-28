"""
scripts/step0_separate_blind_key.py
────────────────────────────────────
Step 0.4: Separates ground_truth_metadata (the key) from blind_review_v1.json
into blind_review_key_v1.json and blind_review_blinded_v1.json, and reports
(without revealing the key) how many pairs have a live-LLM side.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    src_path = _ROOT / "artifacts" / "llm" / "blind_review_v1.json"
    with open(src_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pairs = data.get("pairs", [])
    blinded_pairs = []
    key_records = []
    live_llm_pairs = 0

    for p in pairs:
        a_txt = p["candidate_A"]["assessment_summary"]["text"]
        b_txt = p["candidate_B"]["assessment_summary"]["text"]
        a_is_live = not a_txt.startswith("Automated baseline assessment:")
        b_is_live = not b_txt.startswith("Automated baseline assessment:")
        if a_is_live or b_is_live:
            live_llm_pairs += 1

        blinded_pairs.append({
            "pair_id": p["pair_id"],
            "incident_id": p["incident_id"],
            "candidate_A": p["candidate_A"],
            "candidate_B": p["candidate_B"],
        })
        key_records.append({
            "pair_id": p["pair_id"],
            "incident_id": p["incident_id"],
            "ground_truth_metadata": p.get("ground_truth_metadata", {}),
        })

    key_path = _ROOT / "artifacts" / "llm" / "blind_review_key_v1.json"
    blinded_path = _ROOT / "artifacts" / "llm" / "blind_review_blinded_v1.json"
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump({"keys": key_records}, f, indent=2)
    with open(blinded_path, "w", encoding="utf-8") as f:
        json.dump({"pairs": blinded_pairs}, f, indent=2)

    print(f"Total pairs: {len(pairs)}")
    print(f"Pairs with a live-LLM side: {live_llm_pairs} / {len(pairs)}")
    print(f"Wrote blinded pairs to: {blinded_path.name}")
    print(f"Wrote key to separate file: {key_path.name}")


if __name__ == "__main__":
    main()
