"""
scripts/step0_audit_and_rebuild_rag_provenance.py
───────────────────────────────────────────────────
Step 0.2: Audits knowledge provenance in ChromaDB `rag_knowledge_c512` against
the raw sources (ATT&CK enterprise-attack-20.0.json, NIST SP 800-61r3.pdf,
NVD CVE-2014-0160, OWASP Top 10 2021) and rebuilds a strictly verbatim serving
collection `rag_knowledge_c512_v2` + `artifacts/rag/chunks_c512_v2.json`
with zero hand-written text.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.paths import Paths


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def load_raw_blobs(raw_dir: Path) -> Dict[str, str]:
    # 1. MITRE ATT&CK
    with open(raw_dir / "enterprise-attack-20.0.json", "r", encoding="utf-8") as f:
        stix = json.load(f)
    mitre_parts = []
    for obj in stix.get("objects", []):
        desc = obj.get("description")
        if desc:
            mitre_parts.append(_norm_ws(desc))
    mitre_blob = "\n".join(mitre_parts)

    # 2. NIST SP 800-61r3
    reader = PdfReader(str(raw_dir / "NIST.SP.800-61r3.pdf"))
    nist_pages = [_norm_ws(p.extract_text() or "") for p in reader.pages]
    nist_blob = " ".join(nist_pages)

    # 3. NVD CVE-2014-0160
    with open(raw_dir / "nvd_cve_2014_0160.json", "r", encoding="utf-8") as f:
        nvd = json.load(f)
    nvd_desc = nvd["vulnerabilities"][0]["cve"]["descriptions"][0]["value"]
    nvd_blob = _norm_ws(nvd_desc)

    # 4. OWASP Top 10 2021
    owasp_parts = []
    for p in sorted((raw_dir / "owasp_top10_2021").glob("*.md")):
        owasp_parts.append(_norm_ws(p.read_text(encoding="utf-8")))
    owasp_blob = "\n".join(owasp_parts)

    return {
        "MITRE ATT&CK v20.0": mitre_blob,
        "NIST SP 800-61r3": nist_blob,
        "NVD API 2.0": nvd_blob,
        "OWASP Top 10 (2021)": owasp_blob,
    }


def audit_collection(coll_name: str, raw_blobs: Dict[str, str]) -> Tuple[int, int, Dict[str, List[int]]]:
    client = chromadb.PersistentClient(
        path=str(Paths.ARTIFACTS_DIR / "rag" / "chroma_db"),
        settings=Settings(anonymized_telemetry=False),
    )
    coll = client.get_collection(coll_name)
    res = coll.get(include=["metadatas", "documents"])

    verbatim = 0
    non_verbatim = 0
    by_src: Dict[str, List[int]] = {}
    for meta, doc in zip(res["metadatas"], res["documents"]):
        src = meta.get("source", "unknown")
        blob = raw_blobs.get(src, "")
        ok = _norm_ws(doc) in blob if blob else False
        by_src.setdefault(src, [0, 0])
        if ok:
            verbatim += 1
            by_src[src][0] += 1
        else:
            non_verbatim += 1
            by_src[src][1] += 1
    return verbatim, non_verbatim, by_src


def sliding_window_verbatim(raw_text: str, chunk_size: int = 512, overlap: int = 100) -> List[str]:
    """Splits raw_text on whitespace boundaries so every chunk is a verbatim substring
    (under whitespace normalization) of raw_text."""
    words = raw_text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        w = words[i : i + chunk_size]
        if not w:
            break
        chunks.append(" ".join(w))
        if i + chunk_size >= len(words):
            break
    return chunks


def build_verbatim_sections(raw_dir: Path) -> List[dict]:
    sections: List[dict] = []

    # 1. MITRE ATT&CK v20.0 (only raw description strings — no injected prefixes!)
    with open(raw_dir / "enterprise-attack-20.0.json", "r", encoding="utf-8") as f:
        stix = json.load(f)
    objects = stix.get("objects", [])

    tech_mitigations: Dict[str, List[str]] = {}
    tech_detections: Dict[str, List[str]] = {}
    for obj in objects:
        if obj.get("type") == "relationship":
            rel_type = obj.get("relationship_type")
            tgt_ref = obj.get("target_ref", "")
            rel_desc = (obj.get("description") or "").strip()
            if not rel_desc or not tgt_ref.startswith("attack-pattern--"):
                continue
            if rel_type == "mitigates":
                tech_mitigations.setdefault(tgt_ref, []).append(rel_desc)
            elif rel_type == "detects":
                tech_detections.setdefault(tgt_ref, []).append(rel_desc)

    for obj in objects:
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked", False) or obj.get("x_mitre_deprecated", False):
            continue
        ext_refs = obj.get("external_references", [])
        mitre_ref = [r for r in ext_refs if r.get("source_name") in ["mitre-attack", "mitre-enterprise-attack"]]
        if not mitre_ref:
            continue
        tech_id = mitre_ref[0].get("external_id")
        tech_name = obj.get("name", "")
        tech_stix_id = obj.get("id")
        tactics = [
            p.get("phase_name", "")
            for p in obj.get("kill_chain_phases", [])
            if p.get("kill_chain_name") == "mitre-attack"
        ]
        tactic_str = ", ".join(tactics) if tactics else "Enterprise"

        desc_text = (obj.get("description") or "").strip()
        if desc_text:
            sections.append({
                "source": "MITRE ATT&CK v20.0",
                "technique_id": tech_id,
                "technique_name": tech_name,
                "tactics": tactic_str,
                "section_type": "description",
                "title": f"{tech_id}: {tech_name} ({tactic_str})",
                "texts": [desc_text],
            })
        if tech_mitigations.get(tech_stix_id):
            sections.append({
                "source": "MITRE ATT&CK v20.0",
                "technique_id": tech_id,
                "technique_name": tech_name,
                "tactics": tactic_str,
                "section_type": "mitigation",
                "title": f"{tech_id}: {tech_name} - Mitigations",
                "texts": tech_mitigations[tech_stix_id],
            })
        if tech_detections.get(tech_stix_id):
            sections.append({
                "source": "MITRE ATT&CK v20.0",
                "technique_id": tech_id,
                "technique_name": tech_name,
                "tactics": tactic_str,
                "section_type": "detection",
                "title": f"{tech_id}: {tech_name} - Detection Analytics",
                "texts": tech_detections[tech_stix_id],
            })

    # 2. NIST SP 800-61r3 (verbatim per-page extracted text, no injected headers)
    reader = PdfReader(str(raw_dir / "NIST.SP.800-61r3.pdf"))
    sec_map = [
        ("NIST-CSF-OVERVIEW", "Executive Summary & Community Profile Framework", 1, 8, "framework_overview"),
        ("NIST-CSF-DE", "Detect Function (DE): Continuous Anomaly & Threat Detection", 9, 22, "detection"),
        ("NIST-CSF-RS", "Respond Function (RS): Incident Analysis (RS.AN) & Incident Mitigation (RS.MI)", 23, 38, "incident_response"),
        ("NIST-CSF-RC", "Recover Function (RC): Recovery, Eradication & Post-Incident Activity", 39, 48, "recovery"),
    ]
    for tech_id, title, start_p, end_p, sec_type in sec_map:
        combined = " ".join((reader.pages[p - 1].extract_text() or "") for p in range(start_p, min(end_p, len(reader.pages)) + 1)).strip()
        if combined:
            sections.append({
                "source": "NIST SP 800-61r3",
                "technique_id": tech_id,
                "technique_name": title,
                "tactics": "Incident Management",
                "section_type": sec_type,
                "title": f"NIST SP 800-61r3: {title} (Pages {start_p}-{end_p})",
                "texts": [combined],
            })

    # 3. NVD CVE-2014-0160 (verbatim description only — NO hand-written remediation!)
    with open(raw_dir / "nvd_cve_2014_0160.json", "r", encoding="utf-8") as f:
        nvd = json.load(f)
    nvd_desc = nvd["vulnerabilities"][0]["cve"]["descriptions"][0]["value"].strip()
    sections.append({
        "source": "NVD API 2.0",
        "technique_id": "CVE-2014-0160",
        "technique_name": "OpenSSL Heartbleed Vulnerability (CVE-2014-0160)",
        "tactics": "Exploitation of Public-Facing Application",
        "section_type": "vulnerability_advisory",
        "title": "NVD CVE-2014-0160: OpenSSL TLS Heartbeat Information Disclosure",
        "texts": [nvd_desc],
    })

    # 4. OWASP Top 10 2021 (verbatim markdown content, no injected header)
    owasp_mapping = {
        "A01_2021-Broken_Access_Control.md": ("OWASP-2021-A01", "A01:2021 Broken Access Control"),
        "A02_2021-Cryptographic_Failures.md": ("OWASP-2021-A02", "A02:2021 Cryptographic Failures"),
        "A03_2021-Injection.md": ("OWASP-2021-A03", "A03:2021 Injection (SQL / XSS / Command Injection)"),
        "A05_2021-Security_Misconfiguration.md": ("OWASP-2021-A05", "A05:2021 Security Misconfiguration"),
        "A07_2021-Identification_and_Authentication_Failures.md": ("OWASP-2021-A07", "A07:2021 Identification and Authentication Failures"),
    }
    owasp_dir = raw_dir / "owasp_top10_2021"
    for fn, (tech_id, name) in owasp_mapping.items():
        p = owasp_dir / fn
        if p.exists():
            sections.append({
                "source": "OWASP Top 10 (2021)",
                "technique_id": tech_id,
                "technique_name": name,
                "tactics": "Web Application Security",
                "section_type": "web_vulnerability",
                "title": name,
                "texts": [p.read_text(encoding="utf-8").strip()],
            })

    return sections


def main() -> None:
    print("=" * 80)
    print("STEP 0.2: KNOWLEDGE PROVENANCE AUDIT & VERBATIM REBUILD")
    print("=" * 80)

    raw_dir = Paths.ARTIFACTS_DIR / "rag" / "raw"
    raw_blobs = load_raw_blobs(raw_dir)

    v_before, nv_before, by_src_before = audit_collection("rag_knowledge_c512", raw_blobs)
    print(f"[BEFORE] rag_knowledge_c512: verbatim={v_before}, non_verbatim={nv_before}")
    print(f"         by_source={by_src_before}")

    # Rebuild strictly verbatim chunks
    sections = build_verbatim_sections(raw_dir)
    chunks = []
    for sec in sections:
        c_idx = 0
        for raw_txt in sec["texts"]:
            for sub_txt in sliding_window_verbatim(raw_txt, chunk_size=512, overlap=100):
                cid = f"C512V_{sec['technique_id']}_{sec['section_type']}_{c_idx}"
                chunks.append({
                    "chunk_id": cid,
                    "grid_id": "C512_VERBATIM",
                    "source": sec["source"],
                    "technique_id": sec["technique_id"],
                    "technique_name": sec["technique_name"],
                    "tactics": sec["tactics"],
                    "section_type": sec["section_type"],
                    "title": sec["title"],
                    "chunk_index": c_idx,
                    "word_count": len(sub_txt.split()),
                    "text": sub_txt,
                })
                c_idx += 1

    # Assert 100% verbatim BEFORE indexing
    for c in chunks:
        blob = raw_blobs[c["source"]]
        assert _norm_ws(c["text"]) in blob, f"Non-verbatim chunk generated: {c['chunk_id']}"
    print(f"[BUILD] Generated {len(chunks)} strictly verbatim chunks (0 non-verbatim).")

    out_json = Paths.ARTIFACTS_DIR / "rag" / "chunks_c512_v2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"grid_id": "C512_VERBATIM", "total_chunks": len(chunks), "chunks": chunks}, f, indent=2)
    print(f"[SAVE] Wrote {out_json}")

    # Index into Chroma collection `rag_knowledge_c512_v2` (metadata-only / zero-torch lookup,
    # or copy embeddings? Wait: RAGRetriever.retrieve_mapped_metadata uses coll.get() with NO embeddings!
    # Let's still store dummy/zero or omit embeddings? Chroma requires embeddings or embedding_function if not provided.
    # Let's check if Chroma allows adding documents with dummy embeddings or if we should embed?
    # Wait: Step 1.4 says "NO embeddings, NO torch" for get(), and if someone ever queries /rag/retrieve free-text,
    # let's check whether we need embeddings. Using a tiny deterministic or real embedding? No, if we don't need torch in serving,
    # we can index with SentenceTransformer ONCE during this offline build script if needed, OR dummy vectors if metadata-only.
    # Actually, SentenceTransformer on 2,000 chunks takes ~5-10 seconds offline! Let's check if embeddings are fast.
    # Wait: let's check if we even need embeddings or if we can use SentenceTransformer offline right here so `rag_knowledge_c512_v2`
    # supports BOTH coll.get() and coll.query() cleanly!)
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(1)
    from sentence_transformers import SentenceTransformer

    model_path = Paths.MODELS_DIR / "embeddings" / "all-MiniLM-L6-v2"
    model = SentenceTransformer(str(model_path), device="cpu")
    texts = [c["text"] for c in chunks]
    print("[INDEX] Computing embeddings offline for rag_knowledge_c512_v2...")
    embs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).tolist()

    client = chromadb.PersistentClient(
        path=str(Paths.ARTIFACTS_DIR / "rag" / "chroma_db"),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        client.delete_collection("rag_knowledge_c512_v2")
    except Exception:
        pass
    coll_v2 = client.create_collection(name="rag_knowledge_c512_v2", metadata={"hnsw:space": "cosine"})

    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        coll_v2.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embs[i : i + batch_size],
            metadatas=[
                {
                    "source": c["source"],
                    "technique_id": c["technique_id"],
                    "technique_name": c["technique_name"],
                    "section_type": c["section_type"],
                    "title": c["title"],
                }
                for c in batch
            ],
        )

    v_after, nv_after, by_src_after = audit_collection("rag_knowledge_c512_v2", raw_blobs)
    print(f"[AFTER] rag_knowledge_c512_v2: verbatim={v_after}, non_verbatim={nv_after}")
    print(f"        by_source={by_src_after}")
    assert nv_after == 0, f"Expected 0 non-verbatim chunks, got {nv_after}"


if __name__ == "__main__":
    main()
