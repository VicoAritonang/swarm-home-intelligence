"""Experiment job runner behind the Lab's "Eksperimen" tab (docs/24 §6).

Only *registered* jobs can run (no arbitrary commands): training runs per (variant, seed) and the
post-processing chain. Training jobs run up to ``parallel`` at a time; post-processing jobs wait for every
training job submitted before them (barrier) and run one at a time. State is persisted in
``reports/raw/tower/jobs/state.json`` so a restarted server shows history; jobs that were running when the
server stopped are marked ``interrupted`` and the queue starts paused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "reports" / "raw" / "tower" / "jobs"
TRAIN = ROOT / "reports" / "raw" / "tower" / "train"
VARIANTS = {
    "mfmappo": ("MF-MAPPO", "kebijakan datar bersama, critic mean-field (CTDE)", 75),
    "ippo": ("IPPO", "kebijakan datar bersama, critic lokal (ablasi critic)", 75),
    "hive": ("Hive (parameter bersama)", "swarm spesies perangkat + pesan area, satu salinan parameter", 90),
    "hive_dec": ("Hive terdesentralisasi", "swarm learning: parameter per node edge + gossip + federasi peran", 115),
    "hive_dec_nomsg": ("Hive dec tanpa pesan", "ablasi: tanpa komunikasi pesan antar-area", 100),
    "hive_dec_isolated": ("Hive dec terisolasi", "ablasi: node belajar sendiri, tanpa gossip/federasi", 110),
}
SEEDS = (0, 1, 2)
# post-processing chain: id → (title, argv, est. minutes, requirements)
POST = {
    "comfort": ("ET1 ComfortNet (ASHRAE DB II)", ["scripts/tower/train_comfortnet.py"], 30, ("data/raw/ashrae_db2",)),
    "telemetry": ("Telemetri BMS (train+test)", ["@telemetry"], 15, ()),
    "fdd": ("ET3 FDD", ["scripts/tower/train_fdd.py"], 25, ("torch", "data/processed/tower_telemetry_train.npz")),
    "opsvalue": ("ET4 nilai operasional FDD", ["scripts/tower/run_ops_value.py"], 10, ("data/processed/fdd_test_probs.npz",)),
    "crowdcast": ("ET5 CrowdCast", ["scripts/tower/train_crowdcast.py"], 10, ("torch", "data/processed/tower_telemetry_train.npz")),
    "eval": ("ET2 evaluasi semua run (32 gedung × 7 hari)", ["scripts/tower/run_eval.py", "--eid", "et2", "--all-ckpts", "--consensus"], 45, ()),
    "robust": ("ET6/ET7 ketahanan & atribusi", ["scripts/tower/run_robustness.py"], 25, ()),
    "sensitivity": ("ET8 sensitivitas asumsi", ["scripts/tower/run_sensitivity.py"], 30, ()),
    "bench": ("Validasi simulator (throughput + tes)", ["scripts/tower/bench.py"], 5, ()),
    "report": ("Laporan + data Lab", ["@report"], 5, ()),
}
PRESETS = {
    "mahal": {"title": "Paket mahal (multi-seed + swarm + ablasi)",
              "jobs": [f"train:{v}:s{s}" for v in ("mfmappo", "ippo") for s in (1, 2)]
              + [f"train:{v}:s{s}" for v in ("hive", "hive_dec") for s in SEEDS]
              + ["train:hive_dec_nomsg:s0", "train:hive_dec_isolated:s0", "eval", "robust", "sensitivity", "bench", "report"]},
    "swarm": {"title": "Swarm saja (Hive dec 3 seed)", "jobs": [f"train:hive_dec:s{s}" for s in SEEDS] + ["eval", "robust", "report"]},
    "uji": {"title": "Uji cepat (Hive dec 2 juta step)", "jobs": ["train:hive_dec:s0", "eval", "report"], "steps": 2e6, "tag": ""},
    "pasca": {"title": "Hanya pasca-proses (eval → laporan)", "jobs": ["eval", "robust", "sensitivity", "bench", "report"]},
}


def ram_gib() -> float:
    """Physical RAM (0 if unknown)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MemStatus()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError, AttributeError):
        return 0.0


def max_parallel() -> int:
    """Training runs that fit in RAM: a hive_dec run peaks at ~3 GiB working set / ~4 GiB committed; keep ~4 GiB for
    Windows, the Lab server and a browser. 16 GB (Ryzen 5700G PC, also with iGPU memory reserved) -> 2."""
    ram = ram_gib()
    return 4 if ram <= 0 else max(1, min(4, int((ram - 4) // 4)))


def _available(reqs) -> tuple[bool, str]:
    for r in reqs:
        if r == "torch":
            if importlib.util.find_spec("torch") is None:
                return False, "butuh PyTorch (jalankan di .venv, bukan container)"
        elif not (ROOT / r).exists():
            return False, f"butuh {r}"
    return True, ""


def run_dir(variant: str, seed: int) -> Path:
    return TRAIN / f"{variant}_s{seed}"


class JobManager:
    def __init__(self) -> None:
        JOBS.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.procs: dict[str, subprocess.Popen] = {}
        self.state: dict[str, Any] = {"queue": [], "paused": False, "parallel": 2}
        f = JOBS / "state.json"
        if f.exists():
            try:
                self.state = json.loads(f.read_text())
            except json.JSONDecodeError:
                pass
        for j in self.state["queue"]:
            if j["status"] == "running":
                j["status"] = "interrupted"
                self.state["paused"] = True
        if any(j["status"] == "queued" for j in self.state["queue"]):
            self.state["paused"] = True
        self._save()
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ catalogue
    def templates(self) -> list[dict]:
        out = []
        for v, (title, desc, est) in VARIANTS.items():
            for s in SEEDS:
                d = run_dir(v, s)
                out.append({"id": f"train:{v}:s{s}", "kind": "train", "variant": v, "seed": s, "title": f"{title} · seed {s}",
                            "desc": desc, "est_min_40m": est, "done": (d / "best.npz").exists() and (d / "checkpoint.npz").exists(),
                            "available": True, "reason": ""})
        for k, (title, _argv, est, reqs) in POST.items():
            ok, why = _available(reqs)
            out.append({"id": k, "kind": "post", "title": title, "est_min": est, "available": ok, "reason": why, "done": False})
        return out

    def _argv(self, job: dict) -> list[list[str]]:
        py = sys.executable
        if job["kind"] == "train":
            return [[py, "scripts/tower/train_marl.py", "--variant", job["variant"], "--seed", str(job["seed"]),
                     "--steps", str(job["steps"])]]
        argv = POST[job["id"]][1]
        if argv == ["@telemetry"]:
            return [[py, "scripts/tower/collect_telemetry.py", "--split", "train", "--buildings", "32", "--days", "4"],
                    [py, "scripts/tower/collect_telemetry.py", "--split", "test_iid", "--buildings", "16", "--days", "4"]]
        if argv == ["@report"]:
            return [[py, "scripts/tower/make_report.py"], [py, "scripts/tower/export_lab.py"]]
        if job["id"] == "eval" and job.get("quick"):
            argv = [*argv, "--buildings", "8", "--days", "2"]
        return [[py, *argv]]

    # ------------------------------------------------------------------ API
    def snapshot(self) -> dict:
        with self.lock:
            q = [dict(j) for j in self.state["queue"]]
        for j in q:
            if j["kind"] == "train":
                j.update(self._train_progress(j))
            if j["status"] == "running" and j.get("started"):
                j["elapsed_s"] = time.time() - j["started"]
        return {"queue": q, "paused": self.state["paused"], "parallel": self.state["parallel"],
                "templates": self.templates(), "presets": PRESETS, "cpus": os.cpu_count(), "python": sys.executable,
                "ram_gib": round(ram_gib(), 1), "max_parallel": max_parallel()}

    def submit(self, ids: list[str], steps: float, parallel: int, quick: bool = False) -> list[str]:
        valid = {t["id"]: t for t in self.templates()}
        added = []
        with self.lock:
            active = {j["id"] for j in self.state["queue"] if j["status"] in ("queued", "running")}
            barrier = []
            for jid in ids:
                if jid not in valid or jid in active:
                    continue
                t = valid[jid]
                if not t["available"]:
                    continue
                job = {"id": jid, "kind": t["kind"], "title": t["title"], "status": "queued", "submitted": time.time(),
                       "steps": float(steps), "quick": quick, "log": f"{jid.replace(':', '_')}.log"}
                if t["kind"] == "train":
                    job.update(variant=t["variant"], seed=t["seed"])
                    est = t["est_min_40m"] * steps / 40e6
                    barrier.append(jid)
                else:
                    est = t["est_min"] * (0.25 if quick else 1.0)
                    job["after"] = list(barrier) + [a for a in added if not a.startswith("train:")]
                job["est_min"] = round(est, 1)
                self.state["queue"].append(job)
                added.append(jid)
            self.state["parallel"] = max(1, min(int(parallel), max_parallel()))
            self.state["paused"] = False
            self._save()
        return added

    def cancel(self, jid: str | None = None) -> None:
        with self.lock:
            for j in self.state["queue"]:
                if (jid is None or j["id"] == jid) and j["status"] in ("queued", "running"):
                    if j["status"] == "running" and j["id"] in self.procs:
                        self.procs[j["id"]].terminate()
                    j["status"] = "cancelled"
                    j["ended"] = time.time()
            self._save()

    def set_paused(self, paused: bool) -> None:
        with self.lock:
            self.state["paused"] = paused
            if not paused:
                for j in self.state["queue"]:
                    if j["status"] == "interrupted":
                        j["status"] = "queued"
            self._save()

    def clear_finished(self) -> None:
        with self.lock:
            self.state["queue"] = [j for j in self.state["queue"] if j["status"] in ("queued", "running")]
            self._save()

    def log_tail(self, jid: str, n: int = 200) -> str:
        with self.lock:
            job = next((j for j in reversed(self.state["queue"]) if j["id"] == jid), None)
        if not job:
            return ""
        f = JOBS / job["log"]
        if not f.exists():
            return ""
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(ln for ln in lines[-n:] if "Warning" not in ln)

    # ------------------------------------------------------------------ progress
    @staticmethod
    def _train_progress(job: dict) -> dict:
        log = run_dir(job["variant"], job["seed"]) / "log.jsonl"
        if not log.exists() or job["status"] == "queued":
            return {"progress": 0.0}
        last, val = None, None
        for ln in log.read_text(errors="replace").splitlines():
            if ln.startswith('{"update'):
                r = json.loads(ln)
                last = r
                if "val_return_day" in r:
                    val = r
        if last is None:
            return {"progress": 0.0}
        prog = min(1.0, last["agent_steps"] / max(job["steps"], 1.0))
        out = {"progress": prog, "agent_steps": last["agent_steps"], "wall_s": last["wall_s"]}
        if val:
            out.update(val_return=val["val_return_day"], val_ref=val["val_ref_return_day"], val_cost=val["val_cost_day"])
        if prog > 0.01:
            out["eta_s"] = last["wall_s"] * (1 - prog) / prog
        return out

    @staticmethod
    def curves() -> dict:
        res = {}
        if not TRAIN.exists():
            return res
        for log in sorted(TRAIN.glob("*_s*/log.jsonl")):
            if "smoke" in log.parent.name:
                continue
            ev = [json.loads(x) for x in log.read_text(errors="replace").splitlines()
                  if x.startswith('{"update') and "val_return_day" in x]
            if ev:
                res[log.parent.name] = {"steps": [r["agent_steps"] / 1e6 for r in ev], "val_return": [r["val_return_day"] for r in ev],
                                        "ref": ev[0]["val_ref_return_day"],
                                        "consensus": [r.get("consensus_dist", 0.0) for r in ev]}
        return res

    # ------------------------------------------------------------------ worker
    def _save(self) -> None:
        (JOBS / "state.json").write_text(json.dumps(self.state, indent=1))

    def _deps_done(self, job: dict) -> bool | None:
        """True = ready, False = wait, None = a dependency failed/cancelled (skip)."""
        st = {j["id"]: j["status"] for j in self.state["queue"]}
        for d in job.get("after", []):
            s = st.get(d)
            if s in ("queued", "running", "interrupted"):
                return False
        return True

    def _loop(self) -> None:
        while True:
            time.sleep(2.0)
            with self.lock:
                for jid, pr in list(self.procs.items()):
                    rc = pr.poll()
                    if rc is None:
                        continue
                    job = next(j for j in reversed(self.state["queue"]) if j["id"] == jid and j["status"] in ("running", "cancelled"))
                    steps_left = job.get("_pending", [])
                    if rc == 0 and steps_left and job["status"] == "running":
                        self.procs[jid] = self._spawn(job, steps_left[0])
                        job["_pending"] = steps_left[1:]
                        continue
                    if job["status"] == "running":
                        job["status"] = "done" if rc == 0 else "failed"
                        job["returncode"] = rc
                    job["ended"] = time.time()
                    del self.procs[jid]
                    self._save()
                if self.state["paused"]:
                    continue
                running = [j for j in self.state["queue"] if j["status"] == "running"]
                n_train = sum(j["kind"] == "train" for j in running)
                n_post = sum(j["kind"] == "post" for j in running)
                for job in self.state["queue"]:
                    if job["status"] != "queued":
                        continue
                    if job["kind"] == "train" and n_train < self.state["parallel"] and n_post == 0:
                        self._start(job)
                        n_train += 1
                    elif job["kind"] == "post" and n_post == 0 and n_train == 0 and self._deps_done(job):
                        self._start(job)
                        n_post += 1
                        break

    def _spawn(self, job: dict, argv: list[str]) -> subprocess.Popen:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cpu"}
        fh = open(JOBS / job["log"], "a", encoding="utf-8")  # noqa: SIM115 — owned by the child process
        fh.write(f"\n$ {' '.join(argv[1:])}\n")
        fh.flush()
        return subprocess.Popen(argv, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)

    def _start(self, job: dict) -> None:
        cmds = self._argv(job)
        (JOBS / job["log"]).write_text("", encoding="utf-8")
        job["status"] = "running"
        job["started"] = time.time()
        job["_pending"] = cmds[1:]
        self.procs[job["id"]] = self._spawn(job, cmds[0])
        self._save()
