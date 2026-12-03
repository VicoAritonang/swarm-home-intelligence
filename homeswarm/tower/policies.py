"""Load any TowerSwarm checkpoint (flat MF-MAPPO/IPPO or Hive) as a runner policy ``(key, obs, st, p) → actions``."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from homeswarm.tower import hive_train, marl, rbc, runner


def kind_of(path: str | Path) -> str:
    z = np.load(path)
    return json.loads(bytes(z["__meta__"]).decode()).get("kind", "tower")


def run_name(path: str | Path) -> str:
    """reports/raw/tower/train/hive_dec_s2/best.npz → 'hive_dec_s2'."""
    return Path(path).parent.name


def variant_seed(name: str) -> tuple[str, int]:
    m = re.match(r"(.+?)_s(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def load(spec: str, mode: str = "deploy"):
    """spec = 'smart_rbc' | 'bms_schedule' | 'noop' | 'ckpt:<path>' (mode: deploy | consensus for Hive)."""
    if not spec.startswith("ckpt:"):
        return spec, runner.rbc_policy(spec)
    path = spec[5:]
    if kind_of(path) == "hive":
        pols = hive_train.policies_from_checkpoint(path)
        pol = pols.get(mode, pols["deploy"])
        return run_name(path) + ("" if mode == "deploy" or mode not in pols else f"_{mode}"), pol
    _, params, norms = marl.load_checkpoint(path)
    return run_name(path), marl.greedy_policy(params, norms)


def find_checkpoints(root: Path, which: str = "best.npz") -> list[Path]:
    """All finished training runs (smoke runs excluded), sorted by variant then seed."""
    runs = [p for p in (root / "reports" / "raw" / "tower" / "train").glob(f"*_s*/{which}") if "smoke" not in p.parent.name]
    return sorted(runs, key=lambda p: variant_seed(p.parent.name))


def best_per_variant(root: Path) -> dict[str, str]:
    """{variant: checkpoint path (relative to root)} — best seed per learned variant according to ET2, else the
    first finished run of each variant."""
    summ = root / "reports" / "raw" / "tower" / "et2" / "summary.json"
    out: dict[str, str] = {}
    if summ.exists():
        s = json.loads(summ.read_text())
        for v, info in s.get("variants", {}).items():
            if v in ("bms_schedule", "smart_rbc", "noop") or v.endswith("_consensus"):
                continue
            best = min(info["runs"], key=lambda n: s["policies"][n]["monetised_rel_iqm_ci"][0])
            ck = root / "reports" / "raw" / "tower" / "train" / best / "best.npz"
            if ck.exists():
                out[v] = str(ck.relative_to(root))
    if not out:
        for ck in find_checkpoints(root):
            v, _ = variant_seed(ck.parent.name)
            out.setdefault(v, str(ck.relative_to(root)))
    return out


__all__ = ["load", "find_checkpoints", "run_name", "variant_seed", "kind_of", "rbc"]
