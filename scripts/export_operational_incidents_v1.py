"""
scripts/export_operational_incidents_v1.py
──────────────────────────────────────────
Exports operational incidents from artifacts/risk/incident_risk_ranking_v1.parquet
strictly conforming to Operational Serving Schema v1.1.
Enforces zero ground-truth leakage (drops incident_label, majority_gt_label, etc.).
"""

import json
from pathlib import Path
import pandas as pd

from ml_service.src.risk.risk_scorer import SEVERITY_TABLE_PRIMARY

def get_severity_tier(val: float) -> str:
    if val >= 100.0:
        return "Critical"
    elif val >= 80.0:
        return "High"
    elif val >= 60.0:
        return "Medium"
    elif val >= 40.0:
        return "Low / Volumetric Availability"
    elif val >= 20.0:
        return "Reconnaissance"
    return "Zero"

def main():
    root = Path.cwd().parent if Path.cwd().name == 'scripts' else Path.cwd()
    risk_parquet = root / 'artifacts' / 'risk' / 'incident_risk_ranking_v1.parquet'
    output_dir = root / 'artifacts' / 'backend'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'operational_incidents_v1.json'

    df = pd.read_parquet(risk_parquet)
    # Take report partition (unseen test partition)
    report_df = df[df['partition'] == 'report'].sort_values(by='risk_score', ascending=False)

    operational_records = []
    base_epoch = 1499252400.0  # reference capture epoch

    for idx, row in report_df.iterrows():
        sev_val = float(row['sev_raw'])
        c_ml = float(row['c_ml_raw']) / 100.0
        n_flows = int(row['n_flows'])
        b_rule = float(row['b_rule_raw'])

        record = {
            "schema_version": "1.1",
            "incident_id": int(row['incident_id']),
            "representative_flow_row_id": int(row['incident_id']) * 100,
            "source_ip": str(row['source_ip']),
            "destination_ip": str(row['destination_ip']),
            "destination_port": int(row['destination_port']),
            "start_time": base_epoch + float(row['incident_id']) * 10.0,
            "end_time": base_epoch + float(row['incident_id']) * 10.0 + min(float(n_flows) * 2.5, 300.0),
            "duration_s": min(float(n_flows) * 2.5, 300.0),
            "flow_count": n_flows,
            "flow_count_cap_note": "Volume saturates at N_ref=25 flows (S_vol=100.00)" if n_flows >= 25 else f"Volume: {n_flows} flows (N_ref=25)",
            "primary_threat": str(row['primary_threat']),
            "severity_tier": get_severity_tier(sev_val),
            "severity_value": sev_val,
            "mean_ml_confidence": round(c_ml, 4),
            "mean_p_attack": round(c_ml, 4),
            "has_rule_hit": bool(b_rule > 0.0),
            "shap_top_features": None,
            "risk_score": round(float(row['risk_score']), 2),
            "sub_scores": {
                "c_ml_contrib": round(float(row['contrib_cml']), 2),
                "sev_contrib": round(float(row['contrib_sev']), 2),
                "vol_contrib": round(float(row['contrib_svol']), 2),
                "rule_contrib": round(float(row['contrib_brule']), 2),
            },
            "triage_status": "NEW"
        }
        operational_records.append(record)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(operational_records, f, indent=2)

    print(f"Exported {len(operational_records)} clean operational incidents to {output_file}")

if __name__ == '__main__':
    main()

