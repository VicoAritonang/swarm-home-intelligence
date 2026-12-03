#!/usr/bin/env bash
# Build and start the HomeSwarm Docker sandbox.
#   bash scripts/sandbox/up.sh [--speed 30] [--policy auto|rbc] [--ckpt reports/raw/train/mappo_s0/checkpoint.npz]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
[ -x .venv/Scripts/python ] && PY=.venv/Scripts/python
[ -x .venv/bin/python ] && PY=.venv/bin/python
SPEED=30; POLICY=auto; CKPT=""; SCENARIO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --speed) SPEED=$2; shift 2;;
    --policy) POLICY=$2; shift 2;;
    --ckpt) CKPT=$2; shift 2;;
    --scenario) SCENARIO=$2; shift 2;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done
export PYTHONUTF8=1
$PY scripts/sandbox/gen_compose.py --speed "$SPEED" --policy "$POLICY" --scenario "$SCENARIO"
if [ -n "$CKPT" ]; then
  $PY scripts/sandbox/publish_policy.py --ckpt "$CKPT" --version "$(date +%Y%m%d.%H%M%S)"
fi
mkdir -p deploy/compose/.sandbox/models deploy/compose/.sandbox/keys/trusted
docker build -q -f deploy/docker/runtime.Dockerfile -t homeswarm-runtime:latest .
docker build -q -f deploy/docker/sim.Dockerfile -t homeswarm-sim:latest .
docker compose -f deploy/compose/sandbox.yml up -d
echo "dashboard: http://localhost:8080"
