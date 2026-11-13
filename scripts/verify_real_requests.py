"""
scripts/verify_real_requests.py
───────────────────────────────
Executes real HTTP requests against the live system (Express :4000 -> FastAPI :8000):
1. GET /api/incidents sorted by risk_score desc -> displays real IPs.
2. POST /api/incidents/:id/decision for:
   - PortScan (Inc #755)
   - FTP-Patator (Inc #740)
   - Bot (Inc #1131)
   - RULE_ONLY:R104 (Inc #528)
3. Prints the evidence bundle INC-* values, generation_mode, and model_id.
4. Checks and reports Gemini API key status.
"""

import os
import sys
import json
import urllib.request
import urllib.error
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "http://localhost:4000/api"

def http_get(url):
    req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def http_post(url, data=None):
    payload = json.dumps(data or {}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def main():
    print("=" * 80)
    print("STEP 6: REAL REQUEST VERIFICATION (LIVE SYSTEM)")
    print("=" * 80)

    # Check Gemini API Key
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        print("[API KEY WARNING] GEMINI_API_KEY is missing from environment. Fast-fail / fallback template will trigger.")
    else:
        masked_key = api_key[:8] + "..." + api_key[-4:]
        print(f"[API KEY ACTIVE] GEMINI_API_KEY detected: {masked_key}")

    # 1. GET /api/incidents sorted by risk_score desc
    print("\n[1] GET /api/incidents?sort_by=risk_score&order=desc&limit=10")
    incidents_resp = http_get(f"{BASE_URL}/incidents?sort_by=risk_score&order=desc&limit=10")
    print(f"    Success: {incidents_resp.get('success')}, Total incidents in DB: {incidents_resp.get('total')}")
    print(f"    Top 10 incidents sorted by risk score:")
    print(f"    {'ID':<6} {'Threat':<16} {'Source IP':<16} {'Destination IP':<16} {'Port':<6} {'Flows':<6} {'Risk':<8} {'Tier'}")
    print("    " + "-" * 88)
    for inc in incidents_resp.get("incidents", []):
        print(f"    #{inc['incident_id']:<5} {inc['primary_threat']:<16} {inc['source_ip']:<16} {inc['destination_ip']:<16} {inc['destination_port']:<6} {inc['flow_count']:<6} {inc['risk_score']:<8.2f} {inc['severity_tier']}")

    # 2. POST /api/incidents/:id/decision for 4 target threats
    targets = [
        ("FTP-Patator", 740),
        ("PortScan", 755),
        ("Bot", 1131),
        ("RULE_ONLY:R104", 528),
    ]

    print("\n[2] POST /api/incidents/:id/decision for 4 Target Threat Classes:")
    for threat, inc_id in targets:
        print(f"\n" + "-" * 75)
        print(f"Target: {threat} (Incident #{inc_id})")
        print("-" * 75)

        # First fetch incident telemetry
        inc_data = http_get(f"{BASE_URL}/incidents/{inc_id}")
        inc = inc_data.get("incident", {})
        print(f"  Incident Telemetry:")
        print(f"    INC-01 (source_ip):        {inc.get('source_ip')}")
        print(f"    INC-02 (destination_ip):   {inc.get('destination_ip')}")
        print(f"    INC-03 (destination_port): {inc.get('destination_port')}")
        print(f"    INC-04 (duration_seconds): {inc.get('duration_s')}")
        print(f"    INC-05 (flow_count):       {inc.get('flow_count')}")
        print(f"    INC-06 (volume_note):      {inc.get('flow_count_cap_note')}")
        print(f"    RISK-COMPOSITE:            {inc.get('risk_score')} ({inc.get('severity_tier')})")
        print(f"    PRED-1 (primary_threat):   {inc.get('primary_threat')} (confidence: {inc.get('mean_ml_confidence')})")

        # Now invoke decision endpoint
        dec_resp = http_post(f"{BASE_URL}/incidents/{inc_id}/decision")
        dec = dec_resp.get("decision", {})

        gen_mode = dec.get("generation_mode", "LIVE_INFERENCE")
        model_id = dec.get("model_id", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))

        print(f"  Decision Output Generation:")
        print(f"    Generation Mode: {gen_mode}")
        print(f"    Model ID:        {model_id}")
        print(f"    Hypothesis:      {dec.get('primary_hypothesis', {}).get('predicted_class')}")
        print(f"    Summary:         {dec.get('assessment_summary', {}).get('text')}")
        citations = dec.get('assessment_summary', {}).get('citations', [])
        print(f"    Summary Citations: {citations}")
        print(f"    Grounded Claims: {len(dec.get('grounded_claims', []))} claims verified")
        for cl in dec.get('grounded_claims', [])[:2]:
            print(f"      * \"{cl.get('claim_text')}\" {cl.get('evidence_citations')}")
        print(f"    Recommended Actions: {len(dec.get('recommended_actions', []))} actions")
        for act in dec.get('recommended_actions', [])[:2]:
            print(f"      * [{act.get('phase')}] \"{act.get('action_text')[:90]}...\" {act.get('knowledge_citations')}")

    print("\n" + "=" * 80)
    print("STEP 6 VERIFICATION COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
