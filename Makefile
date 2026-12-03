# HomeSwarm — common entry points (docs/16 §14: one command per result)
PY ?= .venv/Scripts/python
export PYTHONUTF8=1

.PHONY: setup data test lint bench e0 e1 e7 e8 e10 e13 twin report sandbox-up sandbox-down chaos tower lab

setup:
	uv venv --python 3.12 && uv pip install -e ".[sim,runtime,dev]" && uv pip install torch scikit-learn --index-url https://download.pytorch.org/whl/cpu
data:
	cd scripts/data && ../../$(PY) download_casas.py && ../../$(PY) download_weather.py && ../../$(PY) download_others.py
	$(PY) scripts/fit_occupants.py
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check homeswarm tests scripts dashboard && $(PY) -m mypy homeswarm/core
bench:
	$(PY) scripts/benchmark_sim.py
e0:
	$(PY) scripts/run_eval.py --eid e0 --policies rbc_ha rbc_sched random noop
e1:
	bash scripts/run_e1.sh 8000000
	$(PY) scripts/run_eval.py --eid e1 --policies rbc_ha ckpt:reports/raw/train/mappo_s0/checkpoint.npz ckpt:reports/raw/train/mappo_s1/checkpoint.npz ckpt:reports/raw/train/ippo_s0/checkpoint.npz ckpt:reports/raw/train/ippo_s1/checkpoint.npz ckpt:reports/raw/train/central_s0/checkpoint.npz ckpt:reports/raw/train/central_s1/checkpoint.npz
e7:
	$(PY) scripts/run_e7.py
e8:
	$(PY) scripts/run_e8.py --ckpt reports/raw/train/mappo_s0/checkpoint.npz
e10:
	$(PY) scripts/run_e10.py
e13:
	$(PY) scripts/run_e13.py
twin:
	$(PY) scripts/run_twin_sysid.py
report:
	$(PY) scripts/make_report.py
sandbox-up:
	bash scripts/sandbox/up.sh --speed 30 --ckpt reports/raw/train/mappo_s0/checkpoint.npz
sandbox-down:
	docker compose -f deploy/compose/sandbox.yml down
chaos:
	$(PY) scripts/sandbox/chaos.py suite
reproduce:
	$(MAKE) e$(EID)

# --- TowerSwarm (docs/20-23) -------------------------------------------------------------------
tower:
	$(PY) scripts/tower/train_comfortnet.py
	$(PY) scripts/tower/run_eval.py --eid et0
	$(PY) scripts/tower/train_marl.py --variant mfmappo --seed 0 --steps 40e6
	$(PY) scripts/tower/train_marl.py --variant ippo --seed 0 --steps 40e6
	for v in hive hive_dec; do for s in 0 1 2; do $(PY) scripts/tower/train_marl.py --variant $$v --seed $$s --steps 40e6; done; done
	$(PY) scripts/tower/run_eval.py --eid et2 --all-ckpts --consensus
	$(PY) scripts/tower/collect_telemetry.py --split train --buildings 32 --days 4
	$(PY) scripts/tower/collect_telemetry.py --split test_iid --buildings 16 --days 4
	$(PY) scripts/tower/train_fdd.py && $(PY) scripts/tower/run_ops_value.py && $(PY) scripts/tower/train_crowdcast.py
	$(PY) scripts/tower/run_robustness.py && $(PY) scripts/tower/run_sensitivity.py && $(PY) scripts/tower/bench.py
	$(PY) scripts/tower/make_report.py && $(PY) scripts/tower/export_lab.py
lab:
	$(PY) -m uvicorn lab.app:app --port 8090
