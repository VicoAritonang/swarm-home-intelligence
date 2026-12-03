"""Simulator throughput + validation checks for the report (TowerSwarm-Sim §1 of TOWER_RESULTS.md).

    python scripts/tower/bench.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.tower import building_gen as bg
from homeswarm.tower import runner
from homeswarm.tower import spec as S
from homeswarm.tower.env import TowerEnv

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    env = TowerEnv()
    out: dict = {"cpu": platform.processor(), "backend": jax.default_backend(), "throughput": []}
    for n in (8, 32):
        pb = jax.tree_util.tree_map(jnp.asarray, bg.batch("train", n, days=1))
        fn = runner.make_rollout(runner.rbc_policy("smart_rbc"), env, S.STEPS_PER_DAY)
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        jax.block_until_ready(fn(pb, keys))
        t = time.time()
        jax.block_until_ready(fn(pb, keys))
        dt = time.time() - t
        agents = float(np.asarray(pb.amask).sum(1).mean())
        out["throughput"].append({"buildings": n, "building_steps_s": n * S.STEPS_PER_DAY / dt,
                                  "agent_steps_s": n * S.STEPS_PER_DAY * agents / dt, "agents_per_building": agents})
        print(out["throughput"][-1], flush=True)
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/tower", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True)
    out["tests"] = {"returncode": r.returncode, "summary": r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""}
    (ROOT / "reports" / "raw" / "tower" / "bench.json").write_text(json.dumps(out, indent=1))
    print(out["tests"])


if __name__ == "__main__":
    main()
