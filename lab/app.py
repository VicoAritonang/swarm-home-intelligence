"""TowerSwarm Lab — web UI for the learning process and the simulated benefit (docs/23).

    python -m uvicorn lab.app:app --port 8090        # → http://localhost:8090
    docker compose -f deploy/compose/lab.yml up       # same, in a container

Static data (episodes, learning curves, KPIs, FDD tickets, ComfortNet, catalog) is exported by
``scripts/tower/export_lab.py`` into ``lab/data``. ``POST /api/whatif`` runs TowerSwarm-Sim live on the
reference tower (JAX; first call per policy compiles for ~15–30 s). ``/api/jobs/*`` drives the experiment
queue (training runs + post-processing, see ``lab/jobs.py``) — bind to localhost only.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
LAB = Path(__file__).resolve().parent
app = FastAPI(title="TowerSwarm Lab")
_lock = threading.Lock()
_cache: dict[str, Any] = {}


class WhatIf(BaseModel):
    policy: str = Field("smart_rbc", pattern="^(bms_schedule|smart_rbc|mfmappo|ippo|hive|hive_dec|hive_dec_nomsg|hive_dec_isolated)$")
    k_wbp: float = Field(1.5, ge=1.0, le=3.0)
    opt_in: float = Field(0.4, ge=0.0, le=1.0)
    pv_kwp: float = Field(120.0, ge=0.0, le=600.0)
    bess_kwh: float = Field(200.0, ge=0.0, le=1000.0)
    days: int = Field(1, ge=1, le=3)
    seed: int = Field(0, ge=0, le=99)


def _sim():
    if "env" not in _cache:
        import jax  # noqa: F401  (heavy import only when the what-if tab is used)

        from homeswarm.tower import building_gen, marl, runner
        from homeswarm.tower.env import TowerEnv

        _cache.update(env=TowerEnv(), bg=building_gen, runner=runner, marl=marl, fns={})
    return _cache


def _policy(name: str):
    c = _sim()
    if name in ("bms_schedule", "smart_rbc"):
        return c["runner"].rbc_policy(name)
    from homeswarm.tower import policies

    best = policies.best_per_variant(ROOT)
    if name not in best:
        raise HTTPException(404, f"belum ada checkpoint terlatih untuk {name}")
    return policies.load(f"ckpt:{ROOT / best[name]}")[1]


@app.post("/api/whatif")
def whatif(q: WhatIf) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    with _lock:
        c = _sim()
        bg, runner = c["bg"], c["runner"]
        p = bg.reference(split="test_iid", days=q.days, seed=q.seed)
        rng = np.random.default_rng(q.seed)
        units = np.asarray(p.zmask[: bg.S.MAX_UNITS])
        opt = units & (rng.random(units.shape) < q.opt_in)
        amask = np.asarray(p.amask).copy()
        amask[: bg.S.MAX_UNITS] = opt
        p = p._replace(opt_in=opt, amask=amask, has_unit_sensor=np.asarray(p.has_unit_sensor) | opt,
                       k_wbp=np.float32(q.k_wbp), pv_kwp=np.float32(q.pv_kwp), bess_kwh=np.float32(q.bess_kwh),
                       bess_kw=np.float32(q.bess_kwh / 2.0))
        steps = q.days * bg.S.STEPS_PER_DAY
        key = (q.policy, steps)
        if key not in c["fns"]:
            c["fns"][key] = runner.make_rollout(_policy(q.policy), c["env"], steps, trace=True)
        pb = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], p)
        tr = jax.device_get(c["fns"][key](pb, jax.random.split(jax.random.PRNGKey(q.seed), 1)))
        k = runner.kpis(tr, steps)
        hourly = {name: np.asarray(tr[src])[0].reshape(-1, 12).mean(1).round(2).tolist()
                  for name, src in (("p_grid", "p_grid"), ("pv", "pv_kw"), ("price", "price"), ("soc", "soc"),
                                    ("t_out", "t_out"), ("wait_s", "wait_s"))}
        return {"query": q.model_dump(), "kpi": {m: float(v[0]) for m, v in k.items()}, "hourly": hourly}


# ---------------------------------------------------------------------------------- experiment jobs
_jobs: Any = None


def jobs():
    global _jobs
    if _jobs is None:
        from lab.jobs import JobManager

        _jobs = JobManager()
    return _jobs


class Submit(BaseModel):
    jobs: list[str] = Field(..., max_length=64)
    steps: float = Field(40e6, ge=1e5, le=500e6)
    parallel: int = Field(2, ge=1, le=4)
    quick: bool = False


class JobRef(BaseModel):
    id: str | None = Field(None, max_length=64)


@app.get("/api/jobs")
def jobs_state() -> dict[str, Any]:
    return jobs().snapshot()


@app.post("/api/jobs/submit")
def jobs_submit(q: Submit) -> dict[str, Any]:
    return {"added": jobs().submit(q.jobs, q.steps, q.parallel, q.quick)}


@app.post("/api/jobs/cancel")
def jobs_cancel(q: JobRef) -> dict[str, Any]:
    jobs().cancel(q.id)
    return {"ok": True}


@app.post("/api/jobs/pause")
def jobs_pause() -> dict[str, Any]:
    jobs().set_paused(True)
    return {"ok": True}


@app.post("/api/jobs/resume")
def jobs_resume() -> dict[str, Any]:
    jobs().set_paused(False)
    return {"ok": True}


@app.post("/api/jobs/clear")
def jobs_clear() -> dict[str, Any]:
    jobs().clear_finished()
    return {"ok": True}


@app.get("/api/jobs/log")
def jobs_log(id: str, tail: int = 200) -> dict[str, Any]:
    return {"id": id, "log": jobs().log_tail(id, max(10, min(tail, 2000)))}


@app.get("/api/jobs/curves")
def jobs_curves() -> dict[str, Any]:
    from lab.jobs import JobManager

    return JobManager.curves()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "data": sorted(p.name for p in (LAB / "data").glob("*.json"))}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(LAB / "static" / "index.html")


app.mount("/data", StaticFiles(directory=LAB / "data", check_dir=False), name="data")
app.mount("/static", StaticFiles(directory=LAB / "static"), name="static")


if __name__ == "__main__":
    import uvicorn

    print(json.dumps({"url": "http://localhost:8090"}))
    uvicorn.run(app, host="0.0.0.0", port=8090)
