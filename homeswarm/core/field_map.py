"""Home Field Map — stigmergic shared map as a state-based CRDT (docs/02 §3).

Design
------
The replicated state is a *map of LWW-registers keyed by (zone, field, source)*: every node
only ever writes its own register per (zone, field). Merge is the per-key maximum by HLC,
which is commutative, associative and idempotent (a join-semilattice), so replicas converge
after any partition heals.

"Confidence-weighted fusion" of near-simultaneous writes from different sources and the
pheromone-like decay ``confidence(t) = c0 · exp(-λ (t - ts))`` are applied at *read time*
(:meth:`FieldMap.read`). Keeping fusion out of the merge is what keeps the CRDT laws intact.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from homeswarm.core.hlc import HLC, HLClock

Value = float | tuple[float, ...]
Key = tuple[str, str, str]  # (zone, field, source)

# Default half-lives per field in seconds (E9 sweeps these).
DEFAULT_HALF_LIFE_S: dict[str, float] = {
    "occupancy_prob": 120.0,
    "n_people_est": 120.0,
    "activity_probs": 300.0,
    "temp": 900.0,
    "rh": 900.0,
    "lux_ambient": 120.0,
    "next_zone_prob": 300.0,
    "comfort_debt": 600.0,
    "anomaly_score": 600.0,
    "device_states": 1800.0,
    "intent": 120.0,
    "ac_state": 600.0,
}


def decay_rate(half_life_s: float) -> float:
    return math.log(2.0) / max(half_life_s, 1e-9)


@dataclass(frozen=True)
class Cell:
    value: Value
    confidence: float
    ts: HLC
    source: str

    def to_wire(self) -> list[object]:
        v: object = list(self.value) if isinstance(self.value, tuple) else self.value
        return [v, self.confidence, list(self.ts.to_tuple()), self.source]

    @staticmethod
    def from_wire(w: list[object]) -> Cell:
        v = w[0]
        value: Value = tuple(float(x) for x in v) if isinstance(v, list) else float(v)  # type: ignore[arg-type]
        return Cell(value, float(w[1]), HLC.from_tuple(w[2]), str(w[3]))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Reading:
    value: Value
    confidence: float  # after decay & fusion
    age_s: float  # age of the freshest contributing write
    n_sources: int


def _order_key(c: Cell) -> tuple[HLC, float, str]:
    # HLC first; content tie-break makes merge a total order even if two writes ever share an HLC
    # (cannot happen for a well-behaved single writer, but found by property tests — keeps the
    # semilattice laws unconditional).
    return (c.ts, c.confidence, repr(c.value))


def _wins(a: Cell, b: Cell) -> bool:
    """True if ``a`` should replace ``b`` (LWW by HLC, deterministic tie-break)."""
    return _order_key(a) > _order_key(b)


@dataclass
class FieldMap:
    node: str
    clock: HLClock
    half_life_s: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_HALF_LIFE_S))
    fusion_window_s: float = 5.0
    cells: dict[Key, Cell] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    # -- writes ------------------------------------------------------------------
    def write(self, zone: str, fld: str, value: Value, confidence: float = 1.0) -> dict[Key, Cell]:
        """Local write; returns the delta to gossip."""
        with self._lock:
            cell = Cell(value, max(0.0, min(1.0, confidence)), self.clock.now(), self.node)
            key = (zone, fld, self.node)
            self.cells[key] = cell
        return {key: cell}

    # -- CRDT merge --------------------------------------------------------------
    def merge(self, delta: Mapping[Key, Cell]) -> int:
        """Join remote state/delta. Returns number of registers that changed."""
        changed = 0
        with self._lock:
            for key, cell in delta.items():
                cur = self.cells.get(key)
                if cur is None or _wins(cell, cur):
                    self.cells[key] = cell
                    self.clock.update(cell.ts)
                    changed += 1
        return changed

    def state(self) -> dict[Key, Cell]:
        with self._lock:
            return dict(self.cells)

    def delta_since(self, wall_ms: int) -> dict[Key, Cell]:
        with self._lock:
            return {k: c for k, c in self.cells.items() if c.ts.wall_ms >= wall_ms}

    # -- reads (decay + fusion) --------------------------------------------------
    def read(self, zone: str, fld: str, now_ms: int | None = None) -> Reading | None:
        now = self.clock.physical_ms() if now_ms is None else now_ms
        lam = decay_rate(self.half_life_s.get(fld, 300.0))
        with self._lock:
            cands = [c for (z, f, _s), c in self.cells.items() if z == zone and f == fld]
        if not cands:
            return None
        newest = max(c.ts.wall_ms for c in cands)
        # sources written within the fusion window of the newest write are fused, older ones ignored
        window = [c for c in cands if newest - c.ts.wall_ms <= self.fusion_window_s * 1000]
        weights = [c.confidence * math.exp(-lam * max(0.0, (now - c.ts.wall_ms) / 1000.0)) for c in window]
        wsum = sum(weights)
        age_s = max(0.0, (now - newest) / 1000.0)
        if wsum <= 0.0:
            return Reading(window[0].value, 0.0, age_s, len(window))
        first = window[0].value
        if isinstance(first, tuple):
            n = len(first)
            acc = [0.0] * n
            for c, w in zip(window, weights, strict=True):
                vec = c.value if isinstance(c.value, tuple) and len(c.value) == n else first
                for i in range(n):
                    acc[i] += w * vec[i]
            fused: Value = tuple(a / wsum for a in acc)
        else:
            scal = [float(c.value) if not isinstance(c.value, tuple) else float(c.value[0]) for c in window]
            fused = sum(w * v for v, w in zip(scal, weights, strict=True)) / wsum
        conf = 1.0 - math.prod(1.0 - min(w, 0.999) for w in weights)
        return Reading(fused, conf, age_s, len(window))

    def zones(self) -> list[str]:
        return sorted({z for (z, _f, _s) in self.state()})

    def snapshot(self, now_ms: int | None = None) -> dict[str, dict[str, Reading]]:
        out: dict[str, dict[str, Reading]] = {}
        for z, f, _s in list(self.state()):
            if z in out and f in out[z]:
                continue
            r = self.read(z, f, now_ms)
            if r is not None:
                out.setdefault(z, {})[f] = r
        return out


# --- wire format -----------------------------------------------------------------
def delta_to_wire(delta: Mapping[Key, Cell]) -> list[list[object]]:
    return [[k[0], k[1], k[2], c.to_wire()] for k, c in delta.items()]


def delta_from_wire(rows: Iterable[list[object]]) -> dict[Key, Cell]:
    return {(str(r[0]), str(r[1]), str(r[2])): Cell.from_wire(r[3]) for r in rows}  # type: ignore[arg-type]
