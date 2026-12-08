#!/usr/bin/env bash
# Runs the whole assignment end to end. Usage: ./run_all.sh [automl_seconds]   (default 120)
set -euo pipefail
cd "$(dirname "$0")"
BUDGET="${1:-120}"
PY=.venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1

rm -rf data feature_repo/data mlflow.db mlruns outputs/part_a outputs/part_b   # fresh start

echo "== Part A: Feast features, 4 experiments, comparison"; $PY part_a.py
echo "== Part B: FLAML + H2O AutoML (budget ${BUDGET}s)";    $PY part_b.py --budget "$BUDGET" > /dev/null
echo "Done. Results in outputs/part_a and outputs/part_b. Browse runs: .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001"
