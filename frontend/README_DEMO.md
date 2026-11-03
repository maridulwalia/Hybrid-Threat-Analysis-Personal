# Hybrid Cyber Threat Decision Support System — Quick Demo Guide

This guide walks through starting the full multi-tier architecture and executing a 2-minute end-to-end evaluation demo.

---

## 1. Quick Start (Services Startup)

Ensure MongoDB is running locally on port `27017` (or verify connection string in `.env`).

### Terminal 1: FastAPI ML Microservice (Port 8000)
```powershell
# From repository root
.\ml_service\venv\Scripts\python.exe -m uvicorn ml_service.main:app --host 0.0.0.0 --port 8000
```
*Health verification:* http://localhost:8000/health (Peak RSS ~213 MB)

### Terminal 2: Node.js / Express Gateway (Port 4000)
```powershell
cd backend
npm run dev
```
*Health verification:* http://localhost:4000/api/health (Composite status 200)

### Terminal 3: Next.js Frontend Dashboard (Port 3000)
```powershell
cd frontend
npm run dev
```
*Dashboard access:* http://localhost:3000

---

## 2. Two-Minute Evaluation Click-Path

### Step 1: SOC Executive Overview (`/`)
- Navigate to [http://localhost:3000](http://localhost:3000).
- **Verify Live Telemetry:** Observe the live system status pill (`Operational`, green) in the header.
- **Inspect KPIs:** Review 1,644 total incidents, high-risk priority count (≥ 70), and severity breakdown.
- **Inspect Distributions:** Review the horizontal distribution charts showing plurality threat groupings (PortScan, Patator, Bot) and expert severity tiers.
- **Notice Operational Disclosure:** Observe the mandatory notice explaining that the incidents shown represent the unseen report-half test partition processed retrospectively under 300s sliding-gap sessionization.

### Step 2: Operational Incident Queue (`/incidents`)
- Click **"Incident Queue"** in the top navigation.
- **Severity Tier + Risk Score Parity (Hard Rule 1):** Note that every single row displays the semantic `Severity Tier` badge right next to the composite `Risk Score` (e.g., `High` badge next to `97.99`).
- **Test Server-Side Filtering:**
  - Select **Severity Tier** → `Reconnaissance` (filters instantly down to 1,162 PortScan incidents).
  - Select **Status** → `NEW`.
  - Type `172.16` or `0.0.0.0` into the IP Search and press Search.
  - Sort by **Highest Volume First** to observe multi-thousand flow floods.
- **Pagination:** Click Next/Previous to verify fast server-side paging across 83 pages.

### Step 3: Deep Incident Investigation (`/incidents/740`)
- Clear filters and click on **Incident #740** (or directly open [http://localhost:3000/incidents/740](http://localhost:3000/incidents/740)).
- **Telemetry Evidence:** Inspect the 1,184 constituent flows, the volume saturation indicator (`Volume saturates at N_ref=25 flows (S_vol=100.00)`), and the active `R104 PORT BRUTE FORCE` rule hit.
- **Transparent Additive Risk Decomposition:** Review the stacked bar breakdown:
  - $w_1 \cdot C_{\text{ML}} = +29.99$ (30%)
  - $w_2 \cdot \text{Sev} = +8.00$ (10%)
  - $w_3 \cdot S_{\text{vol}} = +30.00$ (30%)
  - $w_4 \cdot B_{\text{rule}} = +30.00$ (30%)
  - *Sum:* Exactly **97.99 / 100.00**.
- **Generate Decision Support:** Click **"Generate Guidance"**:
  - Observe the advisory badge: *"Decision support — advisory, not a detection result"*.
  - Observe the grounded assessment summary and recommended actions with explicit citation IDs (`INC-01`, `PRED-1`, `RISK-COMPOSITE`, etc.).
- **Triage & Feedback:** Change triage status to `IN REVIEW`, select verdict `Confirmed Attack`, type analyst notes, and click **Submit Analyst Assessment**. Note immediate persistence in MongoDB.

### Step 4: Graceful Degradation Test (Fail-Safe Verification)
- Stop the FastAPI ML service in Terminal 1 (`Ctrl + C`).
- Refresh [http://localhost:3000/incidents](http://localhost:3000/incidents).
- **Observe:** The non-blocking amber **"Degraded Mode Active"** banner appears automatically, while all 1,644 incidents and database queries continue operating without crashing.

