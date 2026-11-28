"""
scripts/reproduce_all.py
────────────────────────
Fully reproducible verification suite (no external API calls, < 5 minutes total):
  1. Preflight hash audit on the latest manifest (artifacts/MANIFEST_sha256_v14.txt).
  2. Claims verification via ml_service/scripts/claims_check.py (all empirical claims).
  3. Python backend test discovery (ml_service/tests).
  4. Node.js Express integration tests (backend/src/tests/*.test.js).
  5. Results Register regeneration & bit-for-bit diff check against committed artifacts.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

def run_step(step_idx: int, title: str, cmd: list[str]) -> bool:
    print(f"\n[{step_idx}/5] RUNNING: {title}...")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(_ROOT), capture_output=True, text=True)
    dur = time.time() - t0
    if res.returncode == 0:
        print(f"  --> PASS [{title}] ({dur:.2f}s)")
        return True
    else:
        print(f"  --> FAIL [{title}] ({dur:.2f}s):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        return False

def verify_register_diff() -> bool:
    print("\n[5/5] RUNNING: Results Register Regeneration & Diff Verification...")
    t0 = time.time()
    
    # Read existing committed copies
    json_path = _ROOT / "artifacts" / "eval" / "results_register_v1.json"
    md_path = _ROOT / "artifacts" / "eval" / "results_register_v1.md"
    
    if not json_path.exists() or not md_path.exists():
        print("  --> FAIL: Pre-existing results_register_v1 files missing!")
        return False
        
    old_json = json_path.read_text(encoding="utf-8")
    old_md = md_path.read_text(encoding="utf-8")
    
    # Run script
    py_exe = str(_ROOT / "ml_service" / "venv" / "Scripts" / "python.exe")
    res = subprocess.run([py_exe, "scripts/build_results_register.py"], cwd=str(_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print(f"  --> FAIL: build_results_register.py failed:\n{res.stderr}")
        return False
        
    new_json = json_path.read_text(encoding="utf-8")
    new_md = md_path.read_text(encoding="utf-8")
    
    if old_json != new_json:
        print("  --> FAIL: results_register_v1.json diff detected after regeneration!")
        return False
    if old_md != new_md:
        print("  --> FAIL: results_register_v1.md diff detected after regeneration!")
        return False
        
    dur = time.time() - t0
    print(f"  --> PASS [Results Register Regeneration & Zero-Diff Verification] ({dur:.2f}s)")
    return True

def main():
    print("=" * 80)
    print("STARTING FULL REPRODUCIBILITY AUDIT (PHASE 14-LITE)")
    print("Zero API calls. Verification runtime target < 5 minutes.")
    print("=" * 80)
    
    start_time = time.time()
    py_exe = str(_ROOT / "ml_service" / "venv" / "Scripts" / "python.exe")
    
    steps = [
        (1, "Preflight Hash Verification (MANIFEST_sha256_v14.txt)", [py_exe, "ml_service/scripts/reference_audit/preflight_check.py", "MANIFEST_sha256_v14.txt"]),
        (2, "Automated Empirical Claims Check (claims_check.py)", [py_exe, "ml_service/scripts/claims_check.py"]),
        (3, "Python Backend Test Discovery (ml_service/tests)", [py_exe, "-m", "unittest", "discover", "-s", "ml_service/tests", "-p", "test_*.py"]),
        (4, "Node.js Express Integration Suite (backend/src/tests)", ["node", "--test", "backend/src/tests/abuse_controls.test.js", "backend/src/tests/health.test.js", "backend/src/tests/incidents.test.js", "backend/src/tests/resilience.test.js", "backend/src/tests/stats.test.js"]),
    ]
    
    all_ok = True
    for idx, title, cmd in steps:
        ok = run_step(idx, title, cmd)
        if not ok:
            all_ok = False
            break
            
    if all_ok:
        reg_ok = verify_register_diff()
        if not reg_ok:
            all_ok = False
            
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"AUDIT SUMMARY: {'ALL 5 REPRODUCIBILITY STEPS PASSED' if all_ok else 'REPRODUCIBILITY AUDIT FAILED'}")
    print(f"Total Execution Time: {elapsed:.2f}s ({elapsed/60:.2f} min) [< 300s target]")
    print("=" * 80)
    
    if not all_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
