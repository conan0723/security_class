#!/usr/bin/env bash
# Smoke test for the evaluation pipeline.
# Verifies end-to-end plumbing using synthetic data — no real SSCD checkpoint
# and no real CLIP weights required.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== AST syntax check ==="
python3 - <<'PY'
import ast
for f in [
    "src/evaluation/sscd.py",
    "src/evaluation/clip_score.py",
    "src/evaluation/attack_success.py",
    "src/evaluation/run_eval.py",
    "tests/test_eval_smoke.py",
]:
    ast.parse(open(f).read())
    print(f"  OK {f}")
PY

echo
echo "=== Smoke test ==="
python3 -m pytest tests/test_eval_smoke.py -v
