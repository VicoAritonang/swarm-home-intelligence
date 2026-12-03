"""CASAS → windowed features for activity recognition M2 (docs/08 §2, docs/13 §2).

Window = 60 s (stride configurable): event counts per binary sensor, ON-ratio, minutes since
the last event of each sensor (log), temperature sensors' mean, time-of-day sin/cos. Label =
HomeSwarm activity at the window end. Split is *temporal* (first 80 % of days train, last 20 %
test) to avoid autocorrelation leakage (docs/13 §3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from homeswarm.core.constants import N_ACT_CLASSES
from homeswarm.data import casas

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "processed"


@dataclass
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    day: np.ndarray
    sensors: list[str]


def build(home: str = "aruba", window_s: int = 60, stride_s: int = 60, max_days: int | None = None) -> WindowSet:
    cache = CACHE / f"casas_{home}_w{window_s}_s{stride_s}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return WindowSet(z["x"], z["y"], z["day"], z["sensors"].tolist())
    ev, iv = casas.parse(ROOT / "data" / "raw" / "casas" / f"{home}.txt")
    binary = sorted({s for s, v in zip(ev.sensor, ev.value, strict=True) if v in ("ON", "OFF", "OPEN", "CLOSE")})
    temps = sorted({s for s in ev.sensor if s.startswith("T")})
    idx = {s: i for i, s in enumerate(binary)}
    t_end = float(ev.t_min[-1])
    if max_days:
        t_end = min(t_end, max_days * 1440.0)
    w = window_s / 60.0
    st = stride_s / 60.0
    starts = np.arange(0.0, t_end - w, st)
    n_b = len(binary)
    counts = np.zeros((len(starts), n_b), np.float32)
    on = np.zeros((len(starts), n_b), np.float32)
    since = np.full((len(starts), n_b), 1e4, np.float32)
    temp = np.full(len(starts), np.nan, np.float32)
    last = np.full(n_b, -1e4)
    order = np.argsort(ev.t_min, kind="stable")
    t_sorted, s_sorted, v_sorted = ev.t_min[order], ev.sensor[order], ev.value[order]
    j = 0
    last_temp = np.nan
    for k, s0 in enumerate(starts):
        e = s0 + w
        while j < len(t_sorted) and t_sorted[j] < e:
            s = s_sorted[j]
            if s in idx:
                i = idx[s]
                if t_sorted[j] >= s0:
                    counts[k, i] += 1
                    on[k, i] += v_sorted[j] in ("ON", "OPEN")
                last[i] = t_sorted[j]
            elif s in temps:
                try:
                    last_temp = float(v_sorted[j])
                except ValueError:
                    pass
            j += 1
        since[k] = np.minimum(e - last, 1e4)
        temp[k] = last_temp
    # labels: activity at window end
    iv_arr = np.asarray(iv, dtype=float)
    ends = starts + w
    pos = np.searchsorted(iv_arr[:, 0], ends, side="right") - 1
    valid = (pos >= 0) & (ends <= iv_arr[np.maximum(pos, 0), 1])
    y = np.where(valid, iv_arr[np.maximum(pos, 0), 2], -1).astype(np.int64)
    tod = (ends % 1440) / 1440.0
    x = np.concatenate([
        np.log1p(counts), on / np.maximum(counts, 1), np.log1p(since) / 10.0,
        np.nan_to_num((temp[:, None] - 25.0) / 5.0), np.sin(2 * np.pi * tod)[:, None], np.cos(2 * np.pi * tod)[:, None],
    ], 1).astype(np.float32)
    keep = y >= 0
    ws = WindowSet(x[keep], y[keep], (ends[keep] // 1440).astype(np.int32), binary)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=ws.x, y=ws.y, day=ws.day, sensors=np.asarray(binary))
    return ws


def temporal_split(ws: WindowSet, frac: float = 0.8):
    cut = np.quantile(ws.day, frac)
    tr = ws.day < cut
    return (ws.x[tr], ws.y[tr]), (ws.x[~tr], ws.y[~tr])


def dirichlet_partition(y: np.ndarray, n_clients: int, alpha: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Non-IID label-skew partition (docs/16 §6c)."""
    parts: list[list[int]] = [[] for _ in range(n_clients)]
    for c in range(N_ACT_CLASSES):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        props = rng.dirichlet(np.full(n_clients, alpha))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].extend(chunk.tolist())
    return [np.asarray(sorted(p)) for p in parts]
