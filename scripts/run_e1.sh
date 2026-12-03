#!/usr/bin/env bash
# E1 — 3 variants in parallel, seeds sequential (CPU budget). Usage: bash scripts/run_e1.sh [steps]
set -u
STEPS=${1:-8000000}
PY=${PY:-.venv/Scripts/python}
for v in mappo ippo central; do
  ( for s in 0 1; do
      $PY scripts/train.py agent=$v seed=$s budget.total_agent_steps=$STEPS > reports/raw/train_${v}_s${s}.log 2>&1
    done ) &
done
wait
echo "E1 training done"
