"""
ml_service/tests/test_api_endpoints.py
──────────────────────────────────────
Unit and integration tests for FastAPI ML service endpoints:
- GET  /health
- POST /predict/flow
- POST /risk/score
- POST /rag/retrieve
- POST /decision/recommend
"""

import unittest
from fastapi.testclient import TestClient

from ml_service.main import app


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        """Verify health endpoint returns 200 and stays under the 500 MB memory budget."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "ml_service")
        self.assertLess(data["memory_rss_mb"], 500.0)
        self.assertTrue(data["within_memory_budget"])
        self.assertTrue(data["subsystems"]["inference"])
        self.assertTrue(data["subsystems"]["risk_scoring"])

    def test_risk_score_endpoint(self):
        """Verify risk scoring endpoint reproduces the calibrated convex combination."""
        payload = {
            "mean_ml_confidence": 0.9982,
            "primary_threat": "DoS Hulk",
            "flow_count": 28,
            "has_rule_hit": False,
            "is_ml_threat": True,
        }
        response = self.client.post("/risk/score", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(0.0 <= data["risk_score"] <= 100.0)
        self.assertEqual(data["severity_tier"], "Low / Volumetric Availability")
        self.assertEqual(data["severity_value"], 40.0)
        sub = data["sub_scores"]
        self.assertIn("c_ml_contrib", sub)
        self.assertIn("sev_contrib", sub)
        self.assertIn("vol_contrib", sub)
        self.assertIn("rule_contrib", sub)
        recomposed = (
            sub["c_ml_contrib"]
            + sub["sev_contrib"]
            + sub["vol_contrib"]
            + sub["rule_contrib"]
        )
        self.assertAlmostEqual(recomposed, data["risk_score"], places=2)

    def test_rag_retrieve_endpoint(self):
        """Verify knowledge retrieval endpoint returns mapped ATT&CK guidance."""
        payload = {
            "primary_threat": "PortScan",
            "top_k": 3,
        }
        response = self.client.post("/rag/retrieve", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["primary_threat"], "PortScan")
        self.assertGreaterEqual(len(data["chunks"]), 1)
        chunk = data["chunks"][0]
        self.assertIn("technique_id", chunk)
        self.assertIn("technique_name", chunk)
        self.assertIn("text", chunk)

    def test_decision_recommend_endpoint_fallback(self):
        """Verify decision recommendation endpoint produces valid guidance in fallback mode."""
        incident = {
            "schema_version": "1.1",
            "incident_id": 9999,
            "source_ip": "172.16.0.1",
            "destination_ip": "192.168.10.50",
            "destination_port": 80,
            "start_time": 1499252400.0,
            "end_time": 1499252700.0,
            "duration_s": 300.0,
            "flow_count": 28,
            "primary_threat": "DoS Hulk",
            "severity_tier": "Low / Volumetric Availability",
            "severity_value": 40.0,
            "mean_ml_confidence": 0.9982,
            "mean_p_attack": 0.9982,
            "has_rule_hit": False,
            "risk_score": 63.95,
            "sub_scores": {
                "c_ml_contrib": 29.95,
                "sev_contrib": 4.00,
                "vol_contrib": 30.00,
                "rule_contrib": 0.00,
            },
        }
        payload = {
            "incident": incident,
            "mode": "fallback_only",
        }
        response = self.client.post("/decision/recommend", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["incident_id"], 9999)
        self.assertIn("assessment_summary", data)
        self.assertIn("primary_hypothesis", data)
        self.assertIn("recommended_actions", data)
        self.assertGreaterEqual(len(data["recommended_actions"]), 1)

    def test_predict_flow_endpoint(self):
        """Verify predict flow endpoint returns predictions and runner-up margin caveats."""
        features = [0.0] * 76
        payload = {
            "features": features,
            "destination_port": 80,
            "row_id": 101,
        }
        response = self.client.post("/predict/flow", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["row_id"], 101)
        self.assertIn("predicted_class", data)
        self.assertIn("confidence", data)
        self.assertIn("runner_up_class", data)
        self.assertIn("margin_caveat", data)
        self.assertIn("p_attack", data)
        self.assertIn("r104_flag", data)

    def test_explain_flow_endpoint(self):
        """Verify /explain/flow returns SHAP top-5 contributions."""
        features = [0.0] * 76
        payload = {"features": features, "destination_port": 80}
        response = self.client.post("/explain/flow", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("predicted_class", data)
        self.assertIn("shap_top_5", data)
        self.assertIn("top_positive_contributions", data["shap_top_5"])
        self.assertIn("top_negative_contributions", data["shap_top_5"])


    def test_top2_evidence_bundle_serving(self):
        """Verify real top-2 wiring from incident_top2_v1.parquet at serving time."""
        # Incident 740 (FTP-Patator attack)
        inc_740 = {
            "incident_id": 740,
            "source_ip": "172.16.0.1",
            "destination_ip": "192.168.10.50",
            "destination_port": 21,
            "duration_s": 120.0,
            "flow_count": 28,
            "primary_threat": "FTP-Patator",
            "severity_tier": "Medium",
            "risk_score": 97.99,
            "mean_ml_confidence": 0.9996,
            "has_rule_hit": True,
            "sub_scores": {"c_ml_contrib": 29.99, "sev_contrib": 6.0, "vol_contrib": 30.0, "rule_contrib": 30.0},
        }
        res_740 = self.client.post("/decision/recommend", json={"incident": inc_740, "mode": "fallback_only"})
        self.assertEqual(res_740.status_code, 200)
        d_740 = res_740.json()
        bundle_740 = d_740.get("evidence_bundle", {})
        self.assertIn("PRED-1", bundle_740)
        self.assertIn("PRED-2", bundle_740)
        self.assertIn("PRED-MARGIN", bundle_740)
        self.assertEqual(bundle_740["PRED-1"]["value"], "FTP-Patator")
        self.assertEqual(bundle_740["PRED-2"]["value"], "BENIGN")
        self.assertGreater(bundle_740["PRED-MARGIN"]["value"], 0.90)

        # Rule-only incident 151 (RULE_ONLY:R104 candidate)
        inc_151 = {
            "incident_id": 151,
            "source_ip": "192.168.10.50",
            "destination_ip": "172.16.0.1",
            "destination_port": 22,
            "duration_s": 60.0,
            "flow_count": 25,
            "primary_threat": "RULE_ONLY:R104",
            "severity_tier": "Zero",
            "risk_score": 0.0,
            "mean_ml_confidence": 1.0,
            "has_rule_hit": True,
            "sub_scores": {"c_ml_contrib": 0.0, "sev_contrib": 0.0, "vol_contrib": 0.0, "rule_contrib": 0.0},
        }
        res_151 = self.client.post("/decision/recommend", json={"incident": inc_151, "mode": "fallback_only"})
        self.assertEqual(res_151.status_code, 200)
        d_151 = res_151.json()
        bundle_151 = d_151.get("evidence_bundle", {})
        self.assertIn("PRED-1", bundle_151)
        self.assertEqual(bundle_151["PRED-1"]["value"], "none (rule match only)")
        self.assertEqual(bundle_151["PRED-1"].get("label"), "ML P(attack) (below flag threshold)")
        self.assertEqual(bundle_151["PRED-1"]["probability"], 0.0)
        self.assertEqual(bundle_151["PRED-1"].get("ambiguity"), "unknown")
        self.assertEqual(bundle_151["RISK-CML"]["value"], 0.0)
        self.assertNotIn("PRED-2", bundle_151)
        self.assertNotIn("PRED-MARGIN", bundle_151)


if __name__ == "__main__":
    unittest.main()
