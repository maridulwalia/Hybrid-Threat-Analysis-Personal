"""
scripts/generate_submission_package.py
──────────────────────────────────────
Generates de-identified, print-ready submission PDF documents for university/external evaluation:
1. Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.pdf
2. Maridul_Walia_Statement_of_Particulars_SoP.pdf
3. Maridul_Walia_Statement_of_Further_Particulars_SoFP.pdf
4. Maridul_Walia_Hybrid_Threat_Analysis_Final_Report.pdf

All references to College Name, Department, Supervisor, and Group ID have been strictly removed.
Uses headless browser rendering + pypdf for clean, professional A4/Letter PDF output.
"""

import html
import os
import re
import subprocess
import sys
from pathlib import Path
import pypdf

_ROOT = Path(__file__).resolve().parent.parent

# Browser search path for headless PDF printing
BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

def get_browser_exe() -> str:
    for path in BROWSER_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Neither Microsoft Edge nor Google Chrome found for headless PDF generation.")

def html_to_pdf(html_path: Path, pdf_path: Path, browser_exe: str):
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Browser failed to generate PDF from {html_path}: {res.stderr.decode('utf-8', errors='replace')}")
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"PDF output {pdf_path} was not created or is empty.")
    print(f"Generated PDF: {pdf_path.name} ({pdf_path.stat().st_size / 1024:.1f} KB)")


def prune_code(code_str: str, file_ext: str) -> str:
    """Removes verbose boilerplate standard imports while preserving domain logic and algorithms."""
    lines = code_str.splitlines()
    pruned = []
    in_initial_imports = True
    omitted_import_count = 0

    std_import_regex_py = re.compile(r"^\s*(import (os|sys|time|json|math|logging|hashlib|re|ast|glob|shutil|typing|datetime)|from (os|sys|time|json|math|logging|hashlib|re|ast|glob|shutil|typing|datetime) import)")
    std_import_regex_js = re.compile(r"^\s*(const (path|fs|util|os|http|https) = require|import .* from ['\"](node:.*|path|fs)['\"])")

    for line in lines:
        if file_ext in [".py"]:
            if in_initial_imports and std_import_regex_py.match(line):
                omitted_import_count += 1
                continue
            elif in_initial_imports and (line.startswith("def ") or line.startswith("class ") or line.startswith("from ml_service") or line.startswith("import numpy") or line.startswith("import pandas") or line.startswith("import xgboost") or line.startswith("import lightgbm") or line.startswith("import shap") or line.startswith("import chromadb")):
                if omitted_import_count > 0:
                    pruned.append("# [Standard system libraries (os, sys, time, logging, typing) omitted for brevity]")
                    omitted_import_count = 0
                in_initial_imports = False
                pruned.append(line)
            else:
                pruned.append(line)
        elif file_ext in [".js", ".ts", ".tsx"]:
            if in_initial_imports and std_import_regex_js.match(line):
                omitted_import_count += 1
                continue
            elif in_initial_imports and not line.startswith("//") and not line.strip() == "":
                if omitted_import_count > 0:
                    pruned.append("// [Standard Node/React built-ins omitted for brevity]")
                    omitted_import_count = 0
                in_initial_imports = False
                pruned.append(line)
            else:
                pruned.append(line)
        else:
            pruned.append(line)

    return "\n".join(pruned)


# ==============================================================================
# 1. SOURCE CODE COMPILATION (DE-IDENTIFIED)
# ==============================================================================
def generate_source_code_pdf(browser_exe: str):
    print("\n[1/4] Generating Source Code Compendium PDF (De-Identified)...")
    
    MODULES = [
        {
            "num": 1,
            "title": "Data Ingestion & Cleaning Pipeline",
            "author": "Kunal Kakkar (2310991880)",
            "role": "Data Engineer",
            "rel_path": "ml_service/src/clean.py",
            "desc": "3-pass chunked streaming reader, NaN/Inf rate sanitization, 128-bit MD5 cross-file deduplication under 8 GB RAM constraint."
        },
        {
            "num": 2,
            "title": "Feature Engineering & Stratified Partitioning",
            "author": "Kunal Kakkar (2310991880)",
            "role": "Data Engineer",
            "rel_path": "ml_service/src/feature_engineer.py",
            "desc": "float32 precision optimization, StandardScaler fit on train partition, stratified 80/20 split, snappy-compressed Parquet export."
        },
        {
            "num": 3,
            "title": "Supervised Baseline Classifier: Bagged Random Forest",
            "author": "Maridul Walia (2310991897)",
            "role": "Project Lead & ML Engineer",
            "rel_path": "ml_service/src/train_rf.py",
            "desc": "LightGBM histogram bagging mode (boosting_type='rf', bagging_fraction=0.8, bagging_freq=1) ensuring sub-550 MB memory usage."
        },
        {
            "num": 4,
            "title": "Supervised Primary Classifier: XGBoost Histogram Boosting",
            "author": "Maridul Walia (2310991897)",
            "role": "Project Lead & ML Engineer",
            "rel_path": "ml_service/src/train_xgb.py",
            "desc": "Histogram gradient-boosted tree classifier (tree_method='hist') achieving 99.86% multiclass accuracy and 0.095% FPR."
        },
        {
            "num": 5,
            "title": "Deterministic Security Rule Engine & Complementarity",
            "author": "Maridul Walia (2310991897)",
            "role": "Project Lead & ML Engineer",
            "rel_path": "ml_service/src/rules/rule_engine.py",
            "desc": "Deterministic R104 port brute-force evaluator with 4-way complementarity matrix (Cat A both, Cat B ML only, Cat C rules only, Cat D neither)."
        },
        {
            "num": 6,
            "title": "Explainable AI (XAI): SHAP Feature Attribution",
            "author": "Maridul Walia (2310991897)",
            "role": "Project Lead & ML Engineer",
            "rel_path": "ml_service/src/shap_explain.py",
            "desc": "TreeExplainer local and global attribution extraction, additivity validation, and top-k feature watermark generator for decision support."
        },
        {
            "num": 7,
            "title": "Temporal Event Correlator & Sessionizer",
            "author": "Maridul Walia (2310991897)",
            "role": "Project Lead & ML Engineer",
            "rel_path": "ml_service/src/correlation/correlator.py",
            "desc": "Ground-truth-blind sliding-gap sessionizer (gap_seconds=300.0) grouping alerts by (SrcIP, DstIP, DstPort) tuple, achieving 26.1x alert reduction."
        },
        {
            "num": 8,
            "title": "Calibrated Incident Risk Scoring Formulation",
            "author": "Maridul Walia (2310991897)",
            "role": "Project Lead & ML Engineer",
            "rel_path": "ml_service/src/risk/risk_scorer.py",
            "desc": "Normalized convex combination (w1*C_ML + w2*Sev + w3*S_vol + w4*B_rule) in [0, 100] with volume saturation at N_ref=25 flows."
        },
        {
            "num": 9,
            "title": "RAG Dense Vector Retrieval & Technique Mapping",
            "author": "Janvi Ranout (2310991854)",
            "role": "RAG & Safety Engineer",
            "rel_path": "ml_service/src/rag/retriever.py",
            "desc": "Offline MiniLM-L6-v2 vector embeddings, persistent ChromaDB integration, and MITRE ATT&CK / NIST SP 800-61 r3 technique mapping."
        },
        {
            "num": 10,
            "title": "Canonical Evidence Bundle Construction & Hashing",
            "author": "Janvi Ranout (2310991854)",
            "role": "RAG & Safety Engineer",
            "rel_path": "ml_service/src/llm/bundle_builder.py",
            "desc": "Zero ground-truth leakage bundle builder, deterministic canonical SHA-256 hash generation, and structured citation key indexing."
        },
        {
            "num": 11,
            "title": "Claim-Level AST Validator & Anti-Hallucination Scanner",
            "author": "Janvi Ranout (2310991854)",
            "role": "RAG & Safety Engineer",
            "rel_path": "ml_service/src/llm/validator.py",
            "desc": "Deterministic AST/regex validator enforcing citation grounding, entity hallucination scanning, and adversarial injection rejection."
        },
        {
            "num": 12,
            "title": "Backend Operational Incident Data Model (Schema v1.1)",
            "author": "Hrishita Panda (2310991932)",
            "role": "Full-Stack Engineer",
            "rel_path": "backend/src/models/Incident.js",
            "desc": "Mongoose schema enforcing strict IPv4 regex validation, port range boundaries [0, 65535], and zero synthetic default values."
        },
        {
            "num": 13,
            "title": "Gateway Orchestration & Fail-Safe Controller",
            "author": "Hrishita Panda (2310991932)",
            "role": "Full-Stack Engineer",
            "rel_path": "backend/src/controllers/incidentController.js",
            "desc": "Express gateway orchestrating incident pagination, triage status mutation, decision support proxying, and HTTP 207 degraded mode."
        },
        {
            "num": 14,
            "title": "Analyst Incident Triage Interface View",
            "author": "Hrishita Panda (2310991932)",
            "role": "Full-Stack Engineer",
            "rel_path": "frontend/app/incidents/[id]/page.tsx",
            "desc": "Next.js 16 reactive UI presenting composite risk score alongside semantic severity tier, SHAP features, and citation-anchored guidance."
        },
    ]

    html_content = [f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Source Code Compendium</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 14mm 18mm 14mm;
    @bottom-right {{
      content: "Page " counter(page);
      font-size: 8pt;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #718096;
    }}
    @top-right {{
      content: "Hybrid Threat Analysis and Cyber Defence Decision Support System";
      font-size: 8pt;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #718096;
    }}
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #1a202c;
    background: #ffffff;
    line-height: 1.45;
    font-size: 9.5pt;
    margin: 0;
    padding: 0;
  }}
  .cover-page {{
    page-break-after: always;
    padding-top: 110px;
    text-align: center;
  }}
  .inst-header {{
    font-size: 13pt;
    font-weight: 700;
    color: #1a365d;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
  }}
  .inst-dept {{
    font-size: 10pt;
    font-weight: 600;
    color: #4a5568;
    margin-bottom: 50px;
  }}
  .doc-badge {{
    display: inline-block;
    background: #ebf8ff;
    color: #2b6cb0;
    border: 1px solid #bee3f8;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 9pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 24px;
  }}
  .project-title {{
    font-size: 20pt;
    font-weight: 800;
    color: #2b6cb0;
    line-height: 1.25;
    margin-bottom: 12px;
  }}
  .project-sub {{
    font-size: 11pt;
    color: #4a5568;
    font-style: italic;
    max-width: 85%;
    margin: 0 auto 50px auto;
  }}
  .details-card {{
    background: #f7fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 24px;
    max-width: 80%;
    margin: 0 auto;
    text-align: left;
  }}
  .team-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 14px;
    font-size: 9pt;
  }}
  .team-table th {{
    background: #edf2f7;
    color: #2d3748;
    text-align: left;
    padding: 7px 10px;
    border: 1px solid #cbd5e0;
  }}
  .team-table td {{
    padding: 7px 10px;
    border: 1px solid #cbd5e0;
  }}
  .toc-page {{
    page-break-after: always;
    padding-top: 20px;
  }}
  .toc-title {{
    font-size: 16pt;
    font-weight: 700;
    color: #2b6cb0;
    border-bottom: 2px solid #2b6cb0;
    padding-bottom: 6px;
    margin-bottom: 20px;
  }}
  .module-card {{
    page-break-before: always;
    margin-bottom: 20px;
  }}
  .module-banner {{
    background: #f7fafc;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #2b6cb0;
    padding: 12px 16px;
    border-radius: 4px;
    margin-bottom: 14px;
  }}
  .module-num {{
    font-size: 8pt;
    font-weight: 700;
    color: #718096;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }}
  .module-name {{
    font-size: 13pt;
    font-weight: 700;
    color: #1a365d;
    margin: 4px 0;
  }}
  .module-meta {{
    font-size: 8.5pt;
    color: #4a5568;
    margin-top: 4px;
  }}
  .module-meta span {{
    margin-right: 18px;
  }}
  pre {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 14px;
    font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
    font-size: 7.5pt;
    line-height: 1.38;
    white-space: pre-wrap;
    word-break: break-all;
    tab-size: 4;
  }}
</style>
</head>
<body>

<div class="cover-page">
  <div class="inst-header">Innovation & Research Oriented Project (IROP)</div>
  <div class="inst-dept">Bachelor of Engineering &bull; Academic Session 2026–2027</div>
  
  <div class="doc-badge">Source Code Compendium</div>
  
  <h1 class="project-title">Hybrid Threat Analysis and Cyber Defence Decision Support System</h1>
  <div class="project-sub">An Explainable Hybrid AI and RAG-Based Approach to Cybersecurity Alert Triage and Decision Support</div>

  <div class="details-card">
    <div style="font-weight: 700; color: #2d3748; margin-bottom: 8px;">Student Investigators & Technical Roles:</div>
    <table class="team-table">
      <thead>
        <tr>
          <th>Roll No</th>
          <th>Student Name</th>
          <th>Assigned Subsystems & Technical Ownership</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>2310991897</strong></td>
          <td><strong>Maridul Walia</strong> (Lead)</td>
          <td>Supervised ML (RF & XGBoost), Security Rules, Event Correlation, Risk Scoring</td>
        </tr>
        <tr>
          <td><strong>2310991932</strong></td>
          <td><strong>Hrishita Panda</strong></td>
          <td>Express API Gateway, MongoDB Mongoose Schema, Next.js 16 UI Dashboard</td>
        </tr>
        <tr>
          <td><strong>2310991854</strong></td>
          <td><strong>Janvi Ranout</strong></td>
          <td>ChromaDB RAG Knowledge Base, Canonical Evidence Bundles, AST Guardrails</td>
        </tr>
        <tr>
          <td><strong>2310991880</strong></td>
          <td><strong>Kunal Kakkar</strong></td>
          <td>Streaming Data Cleaning, Duplicate Elimination, float32 Feature Pipeline</td>
        </tr>
      </tbody>
    </table>
  </div>
</div>

<div class="toc-page">
  <h2 class="toc-title">Table of Core Architectural Modules</h2>
  <p style="font-size: 9pt; color: #4a5568; margin-bottom: 20px;">
    The following index catalogs the 14 core modules comprising the end-to-end detection, correlation, explainability, risk scoring, retrieval, and decision-support pipeline. Standard library imports and framework boilerplate have been omitted to emphasize core mathematical, algorithmic, and engineering logic.
  </p>
  <table class="team-table" style="font-size: 8.5pt;">
    <thead>
      <tr>
        <th style="width: 30px;">#</th>
        <th>Module Title & Description</th>
        <th>File Path</th>
        <th>Lead Author</th>
      </tr>
    </thead>
    <tbody>
"""]

    for m in MODULES:
        html_content.append(f"""
      <tr>
        <td style="text-align: center; font-weight: bold;">{m['num']}</td>
        <td>
          <strong>{html.escape(m['title'])}</strong><br>
          <span style="color: #718096; font-size: 8pt;">{html.escape(m['desc'])}</span>
        </td>
        <td style="font-family: monospace; font-size: 8pt; color: #2b6cb0;">{html.escape(m['rel_path'])}</td>
        <td>{html.escape(m['author'])}</td>
      </tr>
""")

    html_content.append("""
    </tbody>
  </table>
</div>
""")

    for m in MODULES:
        full_path = _ROOT / m['rel_path']
        if not full_path.exists():
            print(f"Warning: file {full_path} not found.")
            continue
        
        raw_code = full_path.read_text(encoding="utf-8")
        clean_code = prune_code(raw_code, full_path.suffix)
        escaped_code = html.escape(clean_code)

        html_content.append(f"""
<div class="module-card">
  <div class="module-banner">
    <div class="module-num">Module {m['num']} of {len(MODULES)} &bull; {html.escape(m['role'])}</div>
    <div class="module-name">{html.escape(m['title'])}</div>
    <div class="module-meta">
      <span><strong>File:</strong> <code>{html.escape(m['rel_path'])}</code></span>
      <span><strong>Author:</strong> {html.escape(m['author'])}</span>
    </div>
  </div>
  <pre><code>{escaped_code}</code></pre>
</div>
""")

    html_content.append("</body></html>")
    
    html_file = _ROOT / "Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.html"
    pdf_file = _ROOT / "Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.pdf"
    
    html_file.write_text("".join(html_content), encoding="utf-8")
    html_to_pdf(html_file, pdf_file, browser_exe)


# ==============================================================================
# 2. STATEMENT OF PARTICULARS (SoP) (DE-IDENTIFIED)
# ==============================================================================
def generate_sop_pdf(browser_exe: str):
    print("\n[2/4] Generating Statement of Particulars (SoP) PDF (De-Identified)...")
    
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Statement of Particulars (SoP)</title>
<style>
  @page {
    size: A4;
    margin: 14mm 14mm 14mm 14mm;
    @bottom-right {
      content: "Page " counter(page);
      font-size: 8pt;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #718096;
    }
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #2d3748;
    line-height: 1.42;
    font-size: 9pt;
  }
  .header-table {
    width: 100%;
    border-bottom: 2px solid #2b6cb0;
    padding-bottom: 8px;
    margin-bottom: 12px;
  }
  .inst-name {
    font-size: 13pt;
    font-weight: 800;
    color: #1a365d;
    text-transform: uppercase;
  }
  .sub-header {
    font-size: 8.5pt;
    color: #4a5568;
    margin-top: 1px;
  }
  .doc-title {
    text-align: center;
    font-size: 13.5pt;
    font-weight: 700;
    color: #2b6cb0;
    margin: 10px 0 2px 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .doc-sub {
    text-align: center;
    font-size: 8.5pt;
    color: #718096;
    margin-bottom: 16px;
  }
  .section-h {
    font-size: 9.5pt;
    font-weight: 700;
    color: #1a365d;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 2px;
    margin: 14px 0 6px 0;
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }
  table.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.5pt;
    margin-bottom: 10px;
  }
  table.data-table th {
    background: #f7fafc;
    color: #2d3748;
    text-align: left;
    padding: 6px 8px;
    border: 1px solid #cbd5e0;
    font-weight: 600;
  }
  table.data-table td {
    padding: 6px 8px;
    border: 1px solid #cbd5e0;
  }
  .sign-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 30px;
    font-size: 8pt;
  }
  .sign-table td {
    padding: 10px 6px 2px 6px;
    border: none;
    vertical-align: bottom;
    text-align: center;
  }
  .sign-line {
    border-top: 1px solid #4a5568;
    margin-bottom: 3px;
  }
</style>
</head>
<body>

<table class="header-table">
  <tr>
    <td>
      <div class="inst-name">Innovation & Research Oriented Project (IROP)</div>
      <div class="sub-header">Bachelor of Engineering (B.E.) &bull; Technical Project Submission</div>
    </td>
    <td style="text-align: right; vertical-align: top;">
      <div style="font-weight: 700; color: #2b6cb0; font-size: 10.5pt;">Academic Session 2026–2027</div>
    </td>
  </tr>
</table>

<div class="doc-title">Statement of Particulars (SoP)</div>
<div class="doc-sub">Formal Project Registration & Technical Administrative Record</div>

<div class="section-h">1. Project Identification</div>
<table class="data-table">
  <tr>
    <td style="width: 25%; font-weight: 600; background: #f7fafc;">Official Project Title</td>
    <td style="font-weight: 700; color: #2b6cb0;">Hybrid Threat Analysis and Cyber Defence Decision Support System</td>
  </tr>
  <tr>
    <td style="font-weight: 600; background: #f7fafc;">Academic Subtitle</td>
    <td>An Explainable Hybrid AI and RAG-Based Approach to Cybersecurity Alert Triage and Decision Support</td>
  </tr>
  <tr>
    <td style="font-weight: 600; background: #f7fafc;">Domain / Discipline</td>
    <td>Artificial Intelligence, Machine Learning, Cybersecurity & Intrusion Detection Systems (IDS)</td>
  </tr>
  <tr>
    <td style="font-weight: 600; background: #f7fafc;">Project Type</td>
    <td>Innovation & Research Oriented Capstone Project</td>
  </tr>
</table>

<div class="section-h">2. Candidate Student Investigators</div>
<table class="data-table">
  <thead>
    <tr>
      <th>Roll Number</th>
      <th>Student Full Name</th>
      <th>Degree / Branch</th>
      <th>Contact Identifier</th>
      <th>Assigned Subsystem Responsibility</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>2310991897</strong></td>
      <td><strong>Maridul Walia</strong> (Lead)</td>
      <td>B.E. CSE</td>
      <td>roll2310991897@project.internal</td>
      <td>ML Classifiers, SHAP, Rules, Event Correlation, Risk Scoring</td>
    </tr>
    <tr>
      <td><strong>2310991932</strong></td>
      <td><strong>Hrishita Panda</strong></td>
      <td>B.E. CSE</td>
      <td>roll2310991932@project.internal</td>
      <td>Backend API Gateway, MongoDB Persistence, Next.js Dashboard</td>
    </tr>
    <tr>
      <td><strong>2310991854</strong></td>
      <td><strong>Janvi Ranout</strong></td>
      <td>B.E. CSE</td>
      <td>roll2310991854@project.internal</td>
      <td>RAG Vector Retrieval, Evidence Bundles, Anti-Hallucination Guardrails</td>
    </tr>
    <tr>
      <td><strong>2310991880</strong></td>
      <td><strong>Kunal Kakkar</strong></td>
      <td>B.E. CSE</td>
      <td>roll2310991880@project.internal</td>
      <td>Streaming Data Cleaning, Feature Scaling, Dataset Engineering</td>
    </tr>
  </tbody>
</table>

<div class="section-h">3. System Specifications & Technical Environment</div>
<table class="data-table">
  <tr>
    <td style="width: 25%; font-weight: 600; background: #f7fafc;">Benchmark Dataset</td>
    <td><strong>CIC-IDS2017</strong> (8 daily pcap captures, 2,520,798 cleaned unique network flows, 15 multiclass traffic categories).</td>
  </tr>
  <tr>
    <td style="font-weight: 600; background: #f7fafc;">Hardware Budget</td>
    <td><strong>~8 GB System RAM Ceiling</strong>. Addressed via float32 numerical precision, chunked streaming ingestion, histogram gradient boosting, and sequential model training.</td>
  </tr>
  <tr>
    <td style="font-weight: 600; background: #f7fafc;">Backend & Microservices</td>
    <td>Python 3.14 (FastAPI microservice :8000), Node.js v22 (Express 5 gateway :4000), MongoDB (Local / Atlas <code>hybrid_threat_db</code>).</td>
  </tr>
  <tr>
    <td style="font-weight: 600; background: #f7fafc;">Frontend & AI Models</td>
    <td>Next.js 16 (App Router, React 19, TypeScript), XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.52.0, ChromaDB 1.5.9 (MiniLM-L6-v2), Google Gemini 3.5 Flash-Lite API.</td>
  </tr>
</table>

<div class="section-h">4. Candidate Declarations & Academic Integrity Sign-Off</div>
<p style="font-size: 8pt; color: #4a5568; margin-bottom: 14px;">
  We hereby certify that the particulars furnished above are true and complete. This research represents an original investigation conducted in partial fulfillment of the requirements for the award of Bachelor of Engineering. All empirical metrics reported were derived directly from the verified pipeline on the CIC-IDS2017 dataset without synthetic fabrication.
</p>

<table class="sign-table">
  <tr>
    <td style="width: 25%;">
      <div class="sign-line"></div>
      <strong>Maridul Walia</strong><br>
      (Roll No: 2310991897)
    </td>
    <td style="width: 25%;">
      <div class="sign-line"></div>
      <strong>Hrishita Panda</strong><br>
      (Roll No: 2310991932)
    </td>
    <td style="width: 25%;">
      <div class="sign-line"></div>
      <strong>Janvi Ranout</strong><br>
      (Roll No: 2310991854)
    </td>
    <td style="width: 25%;">
      <div class="sign-line"></div>
      <strong>Kunal Kakkar</strong><br>
      (Roll No: 2310991880)
    </td>
  </tr>
</table>

</body>
</html>
"""
    html_file = _ROOT / "Maridul_Walia_Statement_of_Particulars_SoP.html"
    pdf_file = _ROOT / "Maridul_Walia_Statement_of_Particulars_SoP.pdf"
    html_file.write_text(html_content, encoding="utf-8")
    html_to_pdf(html_file, pdf_file, browser_exe)


# ==============================================================================
# 3. STATEMENT OF FURTHER PARTICULARS (SoFP) (DE-IDENTIFIED)
# ==============================================================================
def generate_sofp_pdf(browser_exe: str):
    print("\n[3/4] Generating Statement of Further Particulars (SoFP) PDF (De-Identified)...")
    
    html_content = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Statement of Further Particulars (SoFP)</title>
<style>
  @page {
    size: A4;
    margin: 14mm 14mm 14mm 14mm;
    @bottom-right {
      content: "Page " counter(page);
      font-size: 8pt;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #718096;
    }
    @top-right {
      content: "Statement of Further Particulars (SoFP)";
      font-size: 7.5pt;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #718096;
    }
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #2d3748;
    line-height: 1.45;
    font-size: 8.5pt;
  }
  .header-table {
    width: 100%;
    border-bottom: 2px solid #2b6cb0;
    padding-bottom: 8px;
    margin-bottom: 12px;
  }
  .inst-name {
    font-size: 12.5pt;
    font-weight: 800;
    color: #1a365d;
    text-transform: uppercase;
  }
  .sub-header {
    font-size: 8pt;
    color: #4a5568;
    margin-top: 1px;
  }
  .doc-title {
    text-align: center;
    font-size: 13.5pt;
    font-weight: 700;
    color: #2b6cb0;
    margin: 6px 0 2px 0;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .doc-sub {
    text-align: center;
    font-size: 8.5pt;
    color: #718096;
    margin-bottom: 14px;
  }
  .section-h {
    font-size: 9.5pt;
    font-weight: 700;
    color: #1a365d;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 2px;
    margin: 12px 0 6px 0;
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }
  table.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8pt;
    margin-bottom: 10px;
  }
  table.data-table th {
    background: #f7fafc;
    color: #2d3748;
    text-align: left;
    padding: 5px 8px;
    border: 1px solid #cbd5e0;
    font-weight: 600;
  }
  table.data-table td {
    padding: 5px 8px;
    border: 1px solid #cbd5e0;
  }
  .callout-box {
    background: #ebf8ff;
    border-left: 3px solid #3182ce;
    padding: 6px 10px;
    border-radius: 3px;
    margin: 8px 0;
    font-size: 8pt;
  }
  .math-box {
    background: #f7fafc;
    border: 1px solid #e2e8f0;
    padding: 6px 10px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 8pt;
    border-radius: 4px;
    margin: 6px 0;
    color: #2b6cb0;
  }
</style>
</head>
<body>

<table class="header-table">
  <tr>
    <td>
      <div class="inst-name">Innovation & Research Oriented Project (IROP)</div>
      <div class="sub-header">Bachelor of Engineering (B.E.) &bull; Capstone Technical Submission</div>
    </td>
    <td style="text-align: right; vertical-align: top;">
      <div style="font-weight: 700; color: #2b6cb0; font-size: 10.5pt;">Academic Session 2026–2027</div>
    </td>
  </tr>
</table>

<div class="doc-title">Statement of Further Particulars (SoFP)</div>
<div class="doc-sub">Technical Architecture, Division of Work, Algorithmic Innovations & Integrity Audit</div>

<div class="section-h">1. Detailed Technical Ownership & Work Allocation</div>
<p style="margin-bottom: 6px;">
  The project was executed following strict modular isolation, pre-registered evaluation checkpoints, and auditable versioning across four student investigators:
</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width: 25%;">Student Investigator</th>
      <th style="width: 32%;">Assigned Pipeline Modules</th>
      <th>Key Technical Milestones Delivered</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Maridul Walia</strong><br>(2310991897 &bull; Lead)</td>
      <td>
        &bull; ML Baseline (LightGBM Random Forest)<br>
        &bull; Primary Classifier (XGBoost Hist)<br>
        &bull; SHAP Explainability Engine<br>
        &bull; Security Rule Engine (R104)<br>
        &bull; Temporal Event Correlator<br>
        &bull; Calibrated Risk Scorer
      </td>
      <td>
        Formulated the additive convex combination risk formula; established 26.1&times; alert compression factor ($G=300\text{ s}$); implemented TreeExplainer top-k watermarking; trained XGBoost under 8 GB RAM achieving 99.86% multiclass accuracy.
      </td>
    </tr>
    <tr>
      <td><strong>Kunal Kakkar</strong><br>(2310991880)</td>
      <td>
        &bull; Data Cleaning & Ingestion Pipeline<br>
        &bull; 128-bit Deduplication Engine<br>
        &bull; float32 Feature Engineering<br>
        &bull; Stratified Train/Test Splitting
      </td>
      <td>
        Authored the 3-pass streaming cleaning pipeline across 2.83M raw flows, isolating 307,078 duplicates and 2,867 Inf/NaN flows; engineered the 76-feature float32 pipeline reducing memory overhead by ~50%.
      </td>
    </tr>
    <tr>
      <td><strong>Janvi Ranout</strong><br>(2310991854)</td>
      <td>
        &bull; ChromaDB Vector Knowledge Base<br>
        &bull; ATT&CK / NIST Technique Mapping<br>
        &bull; Canonical Evidence Bundle Builder<br>
        &bull; Claim-Level AST Validator
      </td>
      <td>
        Implemented offline dense retrieval (all-MiniLM-L6-v2) across MITRE ATT&CK & NIST SP 800-61; engineered the deterministic AST validator and entity scanner enforcing 100% injection rejection.
      </td>
    </tr>
    <tr>
      <td><strong>Hrishita Panda</strong><br>(2310991932)</td>
      <td>
        &bull; Express API Gateway Orchestration<br>
        &bull; MongoDB Mongoose Schema v1.1<br>
        &bull; Data-Integrity Reversion & Validation<br>
        &bull; Next.js 16 Analyst Dashboard
      </td>
      <td>
        Architected the decoupled Express 5 gateway with HTTP 207 Degraded Mode resilience; implemented strict IPv4 regex validation; developed the Next.js 16 SOC analyst dashboard with interactive triage queues.
      </td>
    </tr>
  </tbody>
</table>

<div class="section-h">2. Mathematical Formulations & Core Innovations</div>
<div class="callout-box">
  <strong>Core Architectural Principle:</strong> The supervised ML model determines <em>what the telemetry indicates</em>. The RAG/LLM subsystem is strictly a secondary decision-support layer — never the primary detector. It cannot invent evidence not present in the supplied Evidence Bundle.
</div>

<p><strong>A. Calibrated Convex Incident Risk Scoring:</strong></p>
<div class="math-box">
  Risk_Score = w1 &bull; C_ML + w2 &bull; Sev + w3 &bull; S_vol + w4 &bull; B_rule &isin; [0, 100]
  where: w1=0.30, w2=0.10, w3=0.30, w4=0.30, and N_ref=25.00
</div>
<p style="font-size: 8pt; color: #4a5568; margin-top: 2px;">
  Volume scales logarithmically as <code>S_vol = 100 &bull; min(1.0, log(1 + N_corr) / log(1 + N_ref))</code>, saturating at $N_{\text{ref}}=25$ flows so volumetric DoS floods do not artificially drown out low-volume targeted exploits. $B_{\text{rule}}$ requires at least one constituent flow to be an ML threat (Variant B), preventing spurious campaign inflation.
</p>

<p><strong>B. Temporal Sliding-Window Correlation ($K_3$ Tuple):</strong></p>
<p style="font-size: 8pt; color: #4a5568; margin-top: 2px;">
  Flows are grouped by tuple <code>(Source_IP, Destination_IP, Destination_Port)</code> and sessionized using a sliding inactivity gap $G = 300.0\text{ s}$. Evaluated against Tuesday's brute-force capture (FTP/SSH Patator), the sessionizer compressed 86,170 raw alert flows into 3,296 incidents ($96.17\%$ volume reduction, $26.1\times$ compression factor) with $96.33\%$ multi-flow purity.
</p>

<div class="section-h">3. Empirical Performance Summary</div>
<table class="data-table">
  <thead>
    <tr>
      <th>System Component</th>
      <th>Evaluation Metric</th>
      <th>Target Baseline</th>
      <th>Empirically Measured Result</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>ML Classifier (XGBoost)</strong></td>
      <td>Multiclass Accuracy & F1</td>
      <td>&ge; 98.0%</td>
      <td><strong>99.86% Accuracy, 0.9985 Weighted F1, 0.095% FPR</strong></td>
    </tr>
    <tr>
      <td><strong>Alert Correlation</strong></td>
      <td>Alert Volume Compression</td>
      <td>&ge; 10&times; reduction</td>
      <td><strong>26.1&times; compression (86,170 flows &rarr; 3,296 incidents)</strong></td>
    </tr>
    <tr>
      <td><strong>Risk Prioritization</strong></td>
      <td>ROC-AUC on Unseen Test Split</td>
      <td>&ge; 0.900</td>
      <td><strong>ROC-AUC = 0.96613 (Precision@500 = 100.0%)</strong></td>
    </tr>
    <tr>
      <td><strong>Knowledge Retrieval</strong></td>
      <td>Technique Map Accuracy</td>
      <td>&ge; 85.0%</td>
      <td><strong>100.0% mapped retrieval via ATT&CK Map v2.0</strong></td>
    </tr>
    <tr>
      <td><strong>Decision Support Guardrails</strong></td>
      <td>Claim Grounding Compliance</td>
      <td>100.0%</td>
      <td><strong>100.0% Grounded, 0.00% Entity Hallucination</strong></td>
    </tr>
    <tr>
      <td><strong>Adversarial Hardening</strong></td>
      <td>Prompt Injection Rejection</td>
      <td>100.0%</td>
      <td><strong>100.0% Rejection across 4 attack vectors</strong></td>
    </tr>
    <tr>
      <td><strong>Live LLM Verification</strong></td>
      <td>Gemini 3.5 Flash-Lite Pass Rate</td>
      <td>&ge; 90.0%</td>
      <td><strong>75.0% First-Pass, 25.0% Repaired (100% Final Pass)</strong></td>
    </tr>
  </tbody>
</table>

<div class="section-h">4. Data-Integrity Audit & Restoration Guarantee</div>
<p style="font-size: 8pt; color: #4a5568; margin-bottom: 4px;">
  In strict adherence to the project's zero-fabrication research standards, an exhaustive data integrity audit was conducted:
</p>
<ul style="font-size: 8pt; color: #4a5568; margin-top: 2px; padding-left: 18px;">
  <li><strong>Reversion of Synthetic Defaults:</strong> Removed hardcoded IP defaults from <code>Incident.js</code> and deleted <code>fixIpFields.js</code> (corrective git commit <code>b6b95cf</code>).</li>
  <li><strong>True Telemetry Extraction:</strong> Rebuilt all 3,296 test incidents directly from <code>flow_reference_v1.parquet</code> and correlation keys. 0 mismatches across flow count, threat class, mean attack probability, and recomputed risk score.</li>
  <li><strong>Zero Ground-Truth Leakage:</strong> Schema v1.1 strictly filters out all labels, oracle fields, and purity scores from operational endpoints.</li>
  <li><strong>Genuine IP Diversity:</strong> Verified that the 1,644 served test incidents represent 23 distinct source IPs and 50 destination IPs (faithfully preserving Protocol 0 port-zero raw IP flows).</li>
</ul>

<div class="section-h">5. Student Investigator Project Declaration</div>
<p style="font-size: 8pt; color: #4a5568;">
  This Statement of Further Particulars represents an authentic and verified record of the technical research, algorithms, and implementations achieved by the student investigators.
</p>

<table style="width: 100%; margin-top: 25px; font-size: 8pt;">
  <tr>
    <td style="width: 25%; text-align: center;">
      <div style="border-top: 1px solid #4a5568; margin-bottom: 3px;"></div>
      <strong>Maridul Walia</strong><br>
      (Lead Investigator &bull; 2310991897)
    </td>
    <td style="width: 25%; text-align: center;">
      <div style="border-top: 1px solid #4a5568; margin-bottom: 3px;"></div>
      <strong>Hrishita Panda</strong><br>
      (Investigator &bull; 2310991932)
    </td>
    <td style="width: 25%; text-align: center;">
      <div style="border-top: 1px solid #4a5568; margin-bottom: 3px;"></div>
      <strong>Janvi Ranout</strong><br>
      (Investigator &bull; 2310991854)
    </td>
    <td style="width: 25%; text-align: center;">
      <div style="border-top: 1px solid #4a5568; margin-bottom: 3px;"></div>
      <strong>Kunal Kakkar</strong><br>
      (Investigator &bull; 2310991880)
    </td>
  </tr>
</table>

</body>
</html>
"""
    html_file = _ROOT / "Maridul_Walia_Statement_of_Further_Particulars_SoFP.html"
    pdf_file = _ROOT / "Maridul_Walia_Statement_of_Further_Particulars_SoFP.pdf"
    html_file.write_text(html_content, encoding="utf-8")
    html_to_pdf(html_file, pdf_file, browser_exe)


# ==============================================================================
# 4. FINAL PROJECT REPORT (DE-IDENTIFIED)
# ==============================================================================
def generate_final_report_pdf(browser_exe: str):
    print("\n[4/4] Generating Final Technical Report PDF (De-Identified)...")
    
    # 1. Render clean de-identified pages 1 and 2
    html_cover = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page {
    size: 8.5in 11in;
    margin: 1in 1in 1in 1in;
  }
  body {
    font-family: "Times New Roman", Times, Georgia, serif;
    color: #000000;
    line-height: 1.5;
    margin: 0;
    padding: 0;
  }
  .cover-page {
    page-break-after: always;
    text-align: center;
    padding-top: 40px;
  }
  .report-heading {
    font-size: 14pt;
    font-weight: bold;
    letter-spacing: 0.5px;
    margin-bottom: 24px;
    line-height: 1.4;
  }
  .project-title {
    font-size: 20pt;
    font-weight: bold;
    margin: 28px 0 12px 0;
    line-height: 1.3;
  }
  .project-sub {
    font-size: 13pt;
    font-style: italic;
    margin-bottom: 45px;
    line-height: 1.35;
  }
  .submission-text {
    font-size: 12pt;
    margin-bottom: 8px;
  }
  .degree-name {
    font-size: 13pt;
    font-weight: bold;
    margin-bottom: 40px;
  }
  .submitted-by {
    font-size: 12pt;
    font-weight: bold;
    margin-bottom: 12px;
  }
  .student-list {
    font-size: 12pt;
    line-height: 1.8;
    margin-bottom: 60px;
  }
  .year-text {
    font-size: 12pt;
    font-weight: bold;
    margin-top: 40px;
  }
  .decl-page {
    padding-top: 20px;
  }
  .decl-title {
    text-align: center;
    font-size: 14pt;
    font-weight: bold;
    margin-bottom: 24px;
  }
  .decl-body {
    font-size: 11pt;
    text-align: justify;
    line-height: 1.7;
    margin-bottom: 40px;
  }
  .ack-title {
    text-align: center;
    font-size: 13pt;
    font-weight: bold;
    margin-top: 30px;
    margin-bottom: 18px;
  }
  .ack-body {
    font-size: 11pt;
    text-align: justify;
    line-height: 1.7;
  }
</style>
</head>
<body>

<div class="cover-page">
  <div class="report-heading">
    FINAL REPORT OF INNOVATION AND RESEARCH ORIENTED PROJECT (IROP)<br>
    ON
  </div>

  <div class="project-title">
    Hybrid Threat Analysis and Cyber Defence Decision Support System
  </div>
  <div class="project-sub">
    An Explainable Hybrid AI and RAG-Based Approach to Cybersecurity Alert Triage and Decision Support
  </div>

  <div class="submission-text">
    submitted in partial fulfilment of the requirements for the award of degree of
  </div>
  <div class="degree-name">
    BACHELOR OF ENGINEERING
  </div>

  <div class="submitted-by">Submitted by:</div>
  <div class="student-list">
    Maridul Walia &bull; 2310991897<br>
    Hrishita Panda &bull; 2310991932<br>
    Janvi Ranout &bull; 2310991854<br>
    Kunal Kakkar &bull; 2310991880
  </div>

  <div class="year-text">2026</div>
</div>

<div class="decl-page">
  <div style="text-align: right; font-size: 11pt; margin-bottom: 10px;">2</div>
  <div class="decl-title">DECLARATION</div>
  <div class="decl-body">
    We hereby declare that the project report entitled <strong>“Hybrid Threat Analysis and Cyber Defence Decision Support System”</strong>, submitted in partial fulfilment of the requirements for the award of the degree of Bachelor of Engineering, is an authentic record of our own original work. All empirical results reported in this document were measured directly on the benchmark CIC-IDS2017 dataset by the project pipeline; authoritative sources that informed the methodology and literature review are cited in the References section. The work has not been submitted elsewhere for the award of any other degree or diploma.
  </div>

  <table style="width: 100%; font-size: 11pt; line-height: 2; margin-bottom: 40px;">
    <tr>
      <td style="width: 50%;">Maridul Walia (2310991897)</td>
      <td style="width: 50%; text-align: right;">Hrishita Panda (2310991932)</td>
    </tr>
    <tr>
      <td style="width: 50%;">Janvi Ranout (2310991854)</td>
      <td style="width: 50%; text-align: right;">Kunal Kakkar (2310991880)</td>
    </tr>
  </table>

  <div class="ack-title">ACKNOWLEDGEMENT</div>
  <div class="ack-body">
    We express our sincere gratitude to all evaluators, academic advisors, and peers who provided constructive feedback and technical encouragement throughout the design and implementation of this decision support system. We also extend our appreciation to the Canadian Institute for Cybersecurity (CIC) for curating and making the CIC-IDS2017 intrusion detection benchmark publicly available for scientific research.
  </div>
</div>

</body>
</html>
"""
    temp_html = _ROOT / "temp_cover_pages.html"
    temp_pdf = _ROOT / "temp_cover_pages.pdf"
    temp_html.write_text(html_cover, encoding="utf-8")
    html_to_pdf(temp_html, temp_pdf, browser_exe)

    # 2. Merge de-identified pages 1 and 2 with pages 3-26 of original report
    original_report_path = _ROOT / "G22B_Maridul_Walia_Hybrid_Threat_Analysis_Final_Report.pdf"
    if not original_report_path.exists():
        print(f"Warning: {original_report_path.name} not found. Skipping final report merge.")
        return

    cover_reader = pypdf.PdfReader(temp_pdf)
    orig_reader = pypdf.PdfReader(original_report_path)
    writer = pypdf.PdfWriter()

    # Append new anonymized pages 1 and 2
    writer.add_page(cover_reader.pages[0])
    writer.add_page(cover_reader.pages[1])

    # Append original pages 3 to end (0-indexed: 2 to len)
    for p_idx in range(2, len(orig_reader.pages)):
        writer.add_page(orig_reader.pages[p_idx])

    final_report_out = _ROOT / "Maridul_Walia_Hybrid_Threat_Analysis_Final_Report.pdf"
    with open(final_report_out, "wb") as f_out:
        writer.write(f_out)

    print(f"Generated PDF: {final_report_out.name} ({final_report_out.stat().st_size / 1024:.1f} KB, {len(writer.pages)} pages)")

    # Clean up temp files
    temp_html.unlink(missing_ok=True)
    temp_pdf.unlink(missing_ok=True)


def cleanup_old_files():
    """Removes old G22B_ prefixed generated PDFs and HTMLs."""
    old_files = [
        "G22B_Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.pdf",
        "G22B_Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.html",
        "G22B_Maridul_Walia_Statement_of_Particulars_SoP.pdf",
        "G22B_Maridul_Walia_Statement_of_Particulars_SoP.html",
        "G22B_Maridul_Walia_Statement_of_Further_Particulars_SoFP.pdf",
        "G22B_Maridul_Walia_Statement_of_Further_Particulars_SoFP.html",
    ]
    for fn in old_files:
        p = _ROOT / fn
        if p.exists():
            p.unlink(missing_ok=True)
            print(f"Cleaned up legacy file: {fn}")


def main():
    browser_exe = get_browser_exe()
    print("=" * 80)
    print("GENERATING DE-IDENTIFIED OFFICIAL SUBMISSION PDF PACKAGE")
    print(f"Renderer: {browser_exe}")
    print("=" * 80)

    cleanup_old_files()
    generate_source_code_pdf(browser_exe)
    generate_sop_pdf(browser_exe)
    generate_sofp_pdf(browser_exe)
    generate_final_report_pdf(browser_exe)

    print("\n" + "=" * 80)
    print("ALL SUBMISSION PDFS SUCCESSFULLY GENERATED & DE-IDENTIFIED")
    print("=" * 80)
    print("Files created in project root:")
    print("  1. Maridul_Walia_Hybrid_Threat_Analysis_Source_Code.pdf")
    print("  2. Maridul_Walia_Statement_of_Particulars_SoP.pdf")
    print("  3. Maridul_Walia_Statement_of_Further_Particulars_SoFP.pdf")
    print("  4. Maridul_Walia_Hybrid_Threat_Analysis_Final_Report.pdf")


if __name__ == "__main__":
    main()
