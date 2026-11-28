"""
scripts/step0_compute_incident_top2.py
────────────────────────────────────────
Step 0.1: Computes real incident-level top-2 predictions from the frozen
Phase 5 XGBoost model on each incident's constituent flows.

Primary class = Phase 8 primary_threat.
Runner-up class = highest mean probability among the other XGBoost classes.
For RULE_ONLY:R104 incidents (where primary_threat is not an XGBoost class),
top2_available=False so bundle_builder omits PRED-2 / PRED-MARGIN and marks
ambiguity "unknown".

Writes:
  artifacts/correlation/incident_top2_v1.parquet
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.paths import Paths
from ml_service.src.correlation.correlator import correlate_flows


def main() -> None:
    print("=" * 80)
    print("STEP 0.1: COMPUTE REAL INCIDENT-LEVEL TOP-2 PREDICTIONS")
    print("=" * 80)

    # 1. Load train/test mask to isolate test partition (N=504,160)
    mask_path = Paths.ARTIFACTS_DIR / "splits" / "is_train_mask_v1.npy"
    is_train_mask = np.load(mask_path)
    test_indices = np.where(~is_train_mask)[0]
    print(f"[1/5] Test partition size: {len(test_indices):,}")

    # 2. Load whitelisted reference columns + ml_flags_v2
    ref_path = Paths.ARTIFACTS_DIR / "reference" / "flow_reference_v1.parquet"
    test_ref = pq.read_table(
        ref_path,
        columns=["row_id", "source_ip", "destination_ip", "destination_port", "epoch_s"],
    ).take(test_indices).to_pandas()

    flags2_path = Paths.ARTIFACTS_DIR / "correlation" / "ml_flags_v2.parquet"
    test_flags2 = pq.read_table(
        flags2_path,
        columns=["row_id", "predicted_class", "confidence", "r104_flag", "is_flagged"],
    ).take(test_indices).to_pandas()

    flagged_mask = test_flags2["is_flagged"].to_numpy(dtype=bool)
    sub_ref = test_ref[flagged_mask].reset_index(drop=True)
    sub_flags2 = test_flags2[flagged_mask].reset_index(drop=True)
    del test_ref, test_flags2

    assert len(sub_ref) == 86170, f"Expected 86,170 flagged flows, got {len(sub_ref)}"

    blind_input = pd.DataFrame({
        "row_id": sub_ref["row_id"].to_numpy(dtype=np.int64),
        "source_ip": sub_ref["source_ip"].to_numpy(),
        "destination_ip": sub_ref["destination_ip"].to_numpy(),
        "destination_port": sub_ref["destination_port"].to_numpy(dtype=np.int32),
        "epoch_s": sub_ref["epoch_s"].to_numpy(dtype=np.float64),
        "predicted_class": sub_flags2["predicted_class"].to_numpy(),
        "confidence": sub_flags2["confidence"].to_numpy(dtype=np.float32),
        "r104_flag": sub_flags2["r104_flag"].to_numpy(dtype=bool),
    })

    # 3. Correlate using frozen K3, G=300.0s
    print("[2/5] Running frozen correlator (K3, G=300s)...")
    incidents_df = correlate_flows(
        blind_input,
        key_cols=("source_ip", "destination_ip", "destination_port"),
        gap_seconds=300.0,
    )
    assert len(incidents_df) == 3296, f"Expected 3,296 incidents, got {len(incidents_df)}"

    # Verify alignment with incident_risk_ranking_v1.parquet
    ranking_df = pd.read_parquet(Paths.ARTIFACTS_DIR / "risk" / "incident_risk_ranking_v1.parquet")
    merged = incidents_df.merge(
        ranking_df[["incident_id", "primary_threat", "n_flows"]],
        on="incident_id",
        suffixes=("_corr", "_rank"),
    )
    assert len(merged) == 3296, "Merge count mismatch"
    assert (merged["primary_threat_corr"] == merged["primary_threat_rank"]).all(), "primary_threat mismatch"
    assert (merged["flow_count"] == merged["n_flows"]).all(), "flow_count mismatch"
    print("      Verified 100% alignment with incident_risk_ranking_v1.parquet (3,296 incidents).")

    # 4. Load X_test_v1.parquet (flagged rows only) and frozen XGBoost + label encoder
    print("[3/5] Loading X_test_v1.parquet (flagged rows) and frozen XGBoost...")
    x_test_df = pd.read_parquet(Paths.ARTIFACTS_DIR / "splits" / "X_test_v1.parquet")
    x_flagged = x_test_df.iloc[flagged_mask].to_numpy(dtype=np.float32)
    row_id_to_pos = {int(rid): idx for idx, rid in enumerate(sub_ref["row_id"].to_numpy(dtype=np.int64))}
    del x_test_df

    with open(Paths.ARTIFACTS_DIR / "splits" / "label_encoder_v1.pkl", "rb") as f:
        le = pickle.load(f)
    classes = list(le.classes_)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    clf = xgb.XGBClassifier()
    clf.load_model(str(Paths.MODELS_DIR / "xgb_baseline_category_v1.json"))

    print("[4/5] Computing predict_proba on 86,170 flagged flows...")
    probs = clf.predict_proba(x_flagged)  # (86170, 15)
    del x_flagged

    # 5. Aggregate mean probabilities per incident
    print("[5/5] Aggregating incident-level top-2...")
    records = []
    for _, row in incidents_df.iterrows():
        inc_id = int(row["incident_id"])
        primary_threat = str(row["primary_threat"])
        fids = row["flow_ids"]
        positions = [row_id_to_pos[int(rid)] for rid in fids]
        mean_probs = probs[positions].mean(axis=0)

        if primary_threat in class_to_idx:
            p_idx = class_to_idx[primary_threat]
            p1_prob = float(mean_probs[p_idx])
            # Runner-up = highest mean probability among the other classes
            other_probs = mean_probs.copy()
            other_probs[p_idx] = -1.0
            r_idx = int(np.argmax(other_probs))
            r_cls = str(classes[r_idx])
            r_prob = float(mean_probs[r_idx])
            margin = float(p1_prob - r_prob)
            records.append({
                "incident_id": inc_id,
                "primary_class": primary_threat,
                "primary_prob": p1_prob,
                "runner_up_class": r_cls,
                "runner_up_prob": r_prob,
                "margin": margin,
                "is_ambiguous": bool(margin < 0.15),
                "top2_available": True,
            })
        else:
            # e.g. RULE_ONLY:R104 — not an XGBoost class; do not synthesize runner-up
            records.append({
                "incident_id": inc_id,
                "primary_class": primary_threat,
                "primary_prob": np.nan,
                "runner_up_class": None,
                "runner_up_prob": np.nan,
                "margin": np.nan,
                "is_ambiguous": False,
                "top2_available": False,
            })

    out_df = pd.DataFrame(records)
    out_path = Paths.ARTIFACTS_DIR / "correlation" / "incident_top2_v1.parquet"
    out_df.to_parquet(out_path, index=False)

    n_avail = int(out_df["top2_available"].sum())
    n_unavail = len(out_df) - n_avail
    n_ambig = int(out_df.loc[out_df["top2_available"], "is_ambiguous"].sum())
    print(f"Saved {out_path} ({len(out_df)} rows)")
    print(f"  top2_available=True:  {n_avail} (ambiguous margin < 0.15: {n_ambig})")
    print(f"  top2_available=False: {n_unavail} (RULE_ONLY:R104)")


if __name__ == "__main__":
    main()
