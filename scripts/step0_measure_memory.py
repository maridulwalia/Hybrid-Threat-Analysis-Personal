"""
scripts/step0_measure_memory.py
───────────────────────────────
Step 0.3: Measures fresh uvicorn process RSS (via /health's os.getpid() RSS):
  - at idle (after startup)
  - after first call to each endpoint (/predict/flow, /risk/score, /rag/retrieve, /decision/recommend)
  - after 100 /decision/recommend calls
  - checks whether 'torch' is in sys.modules in a fresh in-process TestClient run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def get_server_rss(client: httpx.Client) -> float:
    r = client.get("/health")
    r.raise_for_status()
    return float(r.json()["memory_rss_mb"])


def main() -> None:
    print("=" * 80)
    print("STEP 0.3: FRESH UVICORN MEMORY & TORCH CHECK")
    print("=" * 80)

    port = 8019
    base = f"http://127.0.0.1:{port}"
    python_exe = str(_ROOT / "ml_service" / "venv" / "Scripts" / "python.exe")

    proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "ml_service.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        client = httpx.Client(base_url=base, timeout=30.0)
        for _ in range(30):
            try:
                r = client.get("/health")
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("uvicorn did not start in time")

        print(f"1. Idle RSS: {get_server_rss(client):.2f} MB")

        # First call to /predict/flow
        r = client.post("/predict/flow", json={"features": [0.0] * 76, "destination_port": 80})
        assert r.status_code == 200, r.text
        print(f"2. After /predict/flow: {get_server_rss(client):.2f} MB")

        # First call to /risk/score
        r = client.post(
            "/risk/score",
            json={
                "mean_ml_confidence": 0.9982,
                "primary_threat": "DoS Hulk",
                "flow_count": 28,
                "has_rule_hit": False,
                "is_ml_threat": True,
            },
        )
        assert r.status_code == 200, r.text
        print(f"3. After /risk/score: {get_server_rss(client):.2f} MB")

        # First call to /rag/retrieve
        r = client.post("/rag/retrieve", json={"primary_threat": "PortScan", "top_k": 3})
        assert r.status_code == 200, r.text
        print(f"4. After /rag/retrieve: {get_server_rss(client):.2f} MB")

        # First call to /decision/recommend (real incident from v2)
        with open(_ROOT / "artifacts" / "backend" / "operational_incidents_v2.json", "r", encoding="utf-8") as f:
            op_data = json.load(f)
        incidents = op_data["incidents"] if isinstance(op_data, dict) else op_data
        sample_inc = incidents[0]

        r = client.post("/decision/recommend", json={"incident": sample_inc, "mode": "fallback_only"})
        assert r.status_code == 200, r.text
        print(f"5. After 1st /decision/recommend: {get_server_rss(client):.2f} MB")

        # First call to /assistant/describe (fallback mode)
        r = client.post(
            "/assistant/describe",
            json={
                "text": "Observed repeated unauthorized SSH login failures on port 22 from 172.16.0.1.",
                "mode": "fallback_only",
            },
        )
        assert r.status_code == 200, r.text
        print(f"6. After 1st /assistant/describe (fallback): {get_server_rss(client):.2f} MB")

        # First call to /explain/flow (SHAP top-5)
        r = client.post("/explain/flow", json={"features": [0.0] * 76, "destination_port": 80})
        assert r.status_code == 200, r.text
        print(f"7. After 1st /explain/flow: {get_server_rss(client):.2f} MB")

        # 100 /decision/recommend calls
        for i in range(100):
            inc = incidents[i % len(incidents)]
            r = client.post("/decision/recommend", json={"incident": inc, "mode": "fallback_only"})
            assert r.status_code == 200, r.text
        print(f"8. After 100 /decision/recommend calls: {get_server_rss(client):.2f} MB")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    # Check torch in sys.modules in a fresh subprocess
    check_code = (
        "import sys; "
        "from fastapi.testclient import TestClient; "
        "from ml_service.main import app; "
        "c = TestClient(app); "
        "c.get('/health'); "
        "c.post('/predict/flow', json={'features': [0.0]*76, 'destination_port': 80}); "
        "c.post('/risk/score', json={'mean_ml_confidence': 0.99, 'primary_threat': 'DoS Hulk', 'flow_count': 28, 'has_rule_hit': False, 'is_ml_threat': True}); "
        "c.post('/rag/retrieve', json={'primary_threat': 'PortScan', 'top_k': 3}); "
        "c.post('/decision/recommend', json={'incident': {'incident_id': 1, 'source_ip': '172.16.0.1', 'destination_ip': '192.168.10.50', 'destination_port': 80, 'duration_s': 1.0, 'flow_count': 5, 'primary_threat': 'PortScan', 'severity_tier': 'Reconnaissance', 'risk_score': 47.0, 'mean_ml_confidence': 0.99, 'has_rule_hit': False, 'sub_scores': {'c_ml_contrib': 29.7, 'sev_contrib': 2.0, 'vol_contrib': 15.3, 'rule_contrib': 0.0}}, 'mode': 'fallback_only'}); "
        "print('torch_in_sys_modules:', 'torch' in sys.modules)"
    )
    res = subprocess.run([python_exe, "-c", check_code], cwd=str(_ROOT), capture_output=True, text=True)
    print("7.", res.stdout.strip())


if __name__ == "__main__":
    main()
