"""
scripts/run_live_eval_and_blind_pairs.py
────────────────────────────────────────
Executes Item 6:
  1. Verifies GEMINI_API_KEY and prints model_id and call budget.
  2. Runs <= 24 live calls on the 24 smoke evaluation inputs (artifacts/assistant/smoke_eval_inputs_v1.json)
     with first-pass / retry / fallback tracking.
  3. Generates 10 live-LLM vs template pairs for blind review into NEW files:
     - artifacts/llm/blind_review_v2_blinded.json
     - artifacts/llm/blind_review_v2_key.json
"""

import json
import random
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml_service.src.config import settings
from ml_service.src.assistant.service import describe_activity
from ml_service.src.assistant.schemas import AssistantGenerationMode
from ml_service.src.llm.client import LLMClientAdapter
from ml_service.src.llm.bundle_builder import build_evidence_bundle
from ml_service.src.llm.fallback_template import generate_fallback_decision

def main():
    print("=" * 80)
    print("ITEM 6: LIVE GEMINI EVALUATION & BLIND REVIEW PAIR GENERATION")
    print("=" * 80)
    
    model_id = settings.GEMINI_MODEL or "gemini-3.5-flash-lite"
    api_key = settings.GEMINI_API_KEY
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set. Skipping live calls.")
        return

    print(f"Model ID: {model_id}")
    print(f"Key configured: Yes (length {len(api_key)})")
    
    # ── PART 1: 24-Case Smoke Evaluation with Live LLM ────────────────────────
    inputs_path = _ROOT / "artifacts" / "assistant" / "smoke_eval_inputs_v1.json"
    with open(inputs_path, "r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    assert len(cases) == 24, f"Expected 24 cases, got {len(cases)}"
    print(f"\nRunning live evaluation on {len(cases)} smoke cases...")

    results = []
    call_count = 0
    
    for idx, c in enumerate(cases):
        time.sleep(0.5) # gentle pacing for RPM
        t0 = time.time()
        resp = describe_activity(c["text"], mode="llm")
        dur = time.time() - t0
        call_count += 1
        
        mode_val = resp.generation_mode.value
        top3 = [cand.label for cand in resp.candidates]
        verdict = resp.verdict_category.value
        
        results.append({
            "id": c["id"],
            "group": c["group"],
            "gold_label": c["gold_label"],
            "generation_mode": mode_val,
            "verdict": verdict,
            "top3": top3,
            "duration_s": round(dur, 2),
        })
        print(f"  [{idx+1:02d}/24] {c['id']} ({c['group']}): mode={mode_val}, verdict={verdict}, top3={top3[:2]}")

    print(f"\nCompleted {call_count} live smoke calls.")
    
    # Analyze by group
    by_group = {}
    for r in results:
        by_group.setdefault(r["group"], []).append(r)
        
    print("\n--- Live LLM Smoke Evaluation Breakdown by Group ---")
    for grp, rows in by_group.items():
        n = len(rows)
        llm_count = sum(1 for r in rows if r["generation_mode"] == "llm")
        fallback_count = sum(1 for r in rows if r["generation_mode"] != "llm")
        consistent_count = sum(1 for r in rows if r["verdict"] == "consistent_with_known_pattern")
        
        hits = 0
        if grp == "attack_like":
            hits = sum(1 for r in rows if r["gold_label"] in r["top3"])
            hit_desc = f"Gold-in-top3: {hits}/{n} ({hits/n:.1%})"
        else:
            hit_desc = f"Consistent: {consistent_count}/{n} ({consistent_count/n:.1%})"
            
        print(f"Group '{grp}' (n={n}):")
        print(f"  LLM success: {llm_count}/{n} ({llm_count/n:.1%}) | Fallback: {fallback_count}/{n}")
        print(f"  {hit_desc}")

    # ── PART 2: Generate 10 Blind Review Pairs ─────────────────────────────────
    print("\n" + "=" * 80)
    print("PART 2: Generating 10 Live-LLM vs Template Pairs for Blind Review")
    print("=" * 80)
    
    op_path = _ROOT / "artifacts" / "backend" / "operational_incidents_v2.json"
    with open(op_path, "r", encoding="utf-8") as f:
        op_data = json.load(f)
    incidents = op_data["incidents"] if isinstance(op_data, dict) else op_data
    
    # Pick 10 diverse incidents (attacks, portscans, patators, and rule candidates)
    selected_ids = [740, 151, 10, 25, 50, 100, 200, 300, 500, 1000]
    selected_incs = []
    for sid in selected_ids:
        match = next((inc for inc in incidents if inc.get("incident_id") == sid), None)
        if match:
            selected_incs.append(match)
        else:
            selected_incs.append(incidents[sid % len(incidents)])
            
    print(f"Selected {len(selected_incs)} incidents for blind review pairs.")
    
    adapter = LLMClientAdapter(api_key=api_key, model_id=model_id)
    blinded_pairs = []
    key_records = []
    
    random.seed(42) # reproducible assignment
    
    for i, inc in enumerate(selected_incs):
        inc_id = inc.get("incident_id")
        bundle = build_evidence_bundle(inc)
        
        # 1. Fallback Decision
        fallback_dec = generate_fallback_decision(bundle)
        fallback_dict = fallback_dec.model_dump()
        
        # 2. Live LLM Decision
        time.sleep(0.5)
        print(f"  Generating pair #{i+1} for incident #{inc_id}...")
        try:
            llm_rec = adapter.generate_decision(bundle, use_cache=False)
            llm_dict = llm_rec.payload.model_dump()
            llm_mode = llm_rec.generation_mode.value
        except Exception as e:
            print(f"    LLM generation failed: {e}; using fallback.")
            llm_dict = dict(fallback_dict)
            llm_mode = "fallback_due_to_error"
            
        # Flip coin: 0 -> A is LLM, B is Fallback; 1 -> A is Fallback, B is LLM
        coin = random.choice([0, 1])
        if coin == 0:
            sys_a = llm_dict
            sys_b = fallback_dict
            true_mapping = {"system_a": llm_mode, "system_b": "template_fallback"}
        else:
            sys_a = fallback_dict
            sys_b = llm_dict
            true_mapping = {"system_a": "template_fallback", "system_b": llm_mode}
            
        blinded_pairs.append({
            "pair_id": f"PAIR-V2-{i+1:02d}",
            "incident_id": inc_id,
            "evidence_bundle_summary": {
                "primary_threat": inc.get("primary_threat"),
                "risk_score": inc.get("risk_score"),
                "flow_count": inc.get("flow_count"),
                "source_ip": inc.get("source_ip"),
                "destination_ip": inc.get("destination_ip"),
            },
            "system_a": sys_a,
            "system_b": sys_b,
        })
        
        key_records.append({
            "pair_id": f"PAIR-V2-{i+1:02d}",
            "incident_id": inc_id,
            "mapping": true_mapping,
            "llm_model": model_id,
        })
        
    out_blinded = _ROOT / "artifacts" / "llm" / "blind_review_v2_blinded.json"
    out_key = _ROOT / "artifacts" / "llm" / "blind_review_v2_key.json"
    
    with open(out_blinded, "w", encoding="utf-8") as f:
        json.dump({"pairs": blinded_pairs, "version": "2.0", "count": len(blinded_pairs)}, f, indent=2)
    with open(out_key, "w", encoding="utf-8") as f:
        json.dump({"keys": key_records, "version": "2.0", "count": len(key_records)}, f, indent=2)
        
    print(f"\nSaved blinded review pairs to: {out_blinded}")
    print(f"Saved unblinded key to:        {out_key}")
    print("=" * 80)
    print("ITEM 6 COMPLETE!")

if __name__ == "__main__":
    main()
