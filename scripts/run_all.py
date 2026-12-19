"""Reproduce the whole project in order. Run: PYTHONPATH=. python scripts/run_all.py [--skip-llm]
--skip-llm runs Part D with the deterministic stub (fast)."""
import os
import subprocess
import sys
import time

STEPS = ["data/generate_data.py", "scripts/partA_clean_and_audit.py", "scripts/partB_eta.py",
         "scripts/partB_cancel.py", "scripts/partB_neural.py", "scripts/partC_customer_intelligence.py",
         "scripts/partD_build_index.py", "scripts/partD_support_assistant.py", "tests/test_build_features.py",
         "tests/api_checks.py", "mlops/pipeline_gates.py", "scripts/partE_report.py", "scripts/make_verification_log.py"]
env = dict(os.environ, PYTHONPATH=".", PYTHONIOENCODING="utf-8")
if "--skip-llm" in sys.argv:
    env["ZOMATO_STUB_LLM"] = "1"
for i, s in enumerate(STEPS, 1):
    t0 = time.time()
    r = subprocess.run([sys.executable, s], env=env, capture_output=True, text=True, encoding="utf-8")
    last = [l for l in r.stdout.splitlines() if l.strip()][-1:] or ["(no output)"]
    print(f"{i:>2}. {s:<42} exit {r.returncode}  {time.time()-t0:6.1f}s  {last[0][:90]}")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(r.returncode)
print("Full reproduction finished: all steps exited 0")
