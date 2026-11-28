import json
import numpy as np
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

rag_dir = Path("artifacts/rag")
queries_path = rag_dir / "rag_evaluation_queries_v1.json"
with open(queries_path, "r", encoding="utf-8") as f:
    data = json.load(f)

dev_threats = [q for q in data["queries"] if q["split"] == "dev" and q["label"] != "BENIGN"]

with open(rag_dir / "label_technique_map_v2.json", "r", encoding="utf-8") as f:
    lmap_v2 = json.load(f)["mappings"]

client = chromadb.PersistentClient(path=str(rag_dir / "chroma_db"))
coll_v2 = client.get_collection("rag_knowledge_c512_v2")
model = SentenceTransformer(str(Path("models/embeddings/all-MiniLM-L6-v2")), device="cpu")

results = []
for q in dev_threats:
    lbl = q["label"]
    gold_set = set(q["gold"])
    q_type = q["type"]
    
    if lbl in lmap_v2 and lbl != "RULE_ONLY:R104":
        tids = [lmap_v2[lbl]["primary_technique_id"]] + lmap_v2[lbl].get("candidate_technique_ids", [])
        v = model.encode([q["text"]], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        res = coll_v2.query(query_embeddings=[v], n_results=5, where={"technique_id": {"$in": tids}})
    else:
        v = model.encode([q["text"]], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        res = coll_v2.query(query_embeddings=[v], n_results=5)
        
    hit_metas = res["metadatas"][0] if res["metadatas"] else []
    first_rank = None
    for idx, m in enumerate(hit_metas):
        tid = m["technique_id"]
        if (tid in gold_set) or any(tid.startswith(g) or g.startswith(tid) for g in gold_set):
            first_rank = idx + 1
            break
            
    r1 = (first_rank == 1)
    r5 = (first_rank is not None and first_rank <= 5)
    rr = 1.0 / first_rank if first_rank else 0.0
    results.append({"id": q["id"], "type": q_type, "r1": r1, "r5": r5, "rr": rr})

n = len(results)
print(f"=== DEV-ONLY MAPPED-LOOKUP CHECK ON rag_knowledge_c512_v2 (n={n}) ===")
r1_count = sum(1 for r in results if r["r1"])
r5_count = sum(1 for r in results if r["r5"])
mrr_val = float(np.mean([r["rr"] for r in results]))
print(f"Recall@1: {r1_count/n:.4f} ({r1_count}/{n})")
print(f"Recall@5: {r5_count/n:.4f} ({r5_count}/{n})")
print(f"MRR: {mrr_val:.4f}")

# Breakdown by type
by_type = {}
for r in results:
    by_type.setdefault(r["type"], []).append(r)
print("\nBy Query Type:")
for t, rows in by_type.items():
    nt = len(rows)
    t_r1 = sum(1 for r in rows if r["r1"])
    t_r5 = sum(1 for r in rows if r["r5"])
    t_mrr = float(np.mean([r["rr"] for r in rows]))
    print(f"  {t} (n={nt}): Recall@1={t_r1/nt:.4f} ({t_r1}/{nt}), Recall@5={t_r5/nt:.4f} ({t_r5}/{nt}), MRR={t_mrr:.4f}")
