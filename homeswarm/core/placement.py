"""Agent placement with weighted rendezvous hashing (HRW) + failover (docs/02 §5).

Every peer computes the same owner for every agent without a coordinator:
``owner(agent) = argmax_peer  -capacity(peer) / ln(h(agent, peer))``  (weighted HRW).
When an owner's heartbeat disappears for longer than ``detect_s``, the next peer in HRW
order takes over after ``takeover_s``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping


def _unit_hash(agent: str, peer: str) -> float:
    h = hashlib.sha256(f"{agent}|{peer}".encode()).digest()
    x = int.from_bytes(h[:8], "big")
    return (x + 1) / (2**64 + 2)  # strictly in (0, 1)


def hrw_score(agent: str, peer: str, capacity: float = 1.0) -> float:
    return -capacity / math.log(_unit_hash(agent, peer))


def rank(agent: str, capacities: Mapping[str, float]) -> list[str]:
    """Peers in failover order for ``agent`` (first = preferred owner)."""
    return sorted(capacities, key=lambda p: (hrw_score(agent, p, capacities[p]), p), reverse=True)


def owner(agent: str, capacities: Mapping[str, float], alive: Iterable[str] | None = None) -> str | None:
    alive_set = set(capacities) if alive is None else set(alive)
    for p in rank(agent, capacities):
        if p in alive_set:
            return p
    return None


def assign(
    agents: Iterable[str], capacities: Mapping[str, float], alive: Iterable[str] | None = None
) -> dict[str, str | None]:
    alive_list = list(capacities) if alive is None else list(alive)
    return {a: owner(a, capacities, alive_list) for a in agents}


def centralized(agents: Iterable[str], peer: str) -> dict[str, str | None]:
    """Baseline for E8: every agent on one peer, no takeover."""
    return {a: peer for a in agents}
