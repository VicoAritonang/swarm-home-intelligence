"""Generate golden vectors for the firmware host test from the Python estimators (single source of truth)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from homeswarm.core import estimators as est

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    p = 0.3
    for _ in range(500):
        pir, mmw = bool(rng.random() < 0.3), bool(rng.random() < 0.4)
        hp, hm, door = bool(rng.random() < 0.8), bool(rng.random() < 0.6), bool(rng.random() < 0.05)
        energy = float(rng.uniform(0, 3.5))
        p_new = float(est.presence_update(np, np.float32(p), np.bool_(pir), np.bool_(mmw), np.bool_(hp),
                                          np.bool_(hm), np.bool_(door)))
        n = est.n_est_from(np, np.array([p_new], np.float32), np.array([energy], np.float32))[0]
        rows.append([p, int(pir), int(mmw), int(hp), int(hm), int(door), energy, p_new, *n.tolist()])
        p = p_new if (hp or hm) else 0.3
    out = ROOT / "firmware" / "sensor-node" / "test" / "golden_presence.csv"
    np.savetxt(out, np.asarray(rows), delimiter=",", fmt="%.7g")
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
