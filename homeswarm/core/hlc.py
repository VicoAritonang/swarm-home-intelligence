"""Hybrid Logical Clock (Kulkarni et al. 2014) used to order CRDT writes (docs/02 §3)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class HLC:
    """Timestamp ordered by (wall_ms, logical, node). ``node`` breaks ties deterministically."""

    wall_ms: int
    logical: int
    node: str

    def to_tuple(self) -> tuple[int, int, str]:
        return (self.wall_ms, self.logical, self.node)

    @staticmethod
    def from_tuple(t: tuple[int, int, str] | list[object]) -> HLC:
        return HLC(int(t[0]), int(t[1]), str(t[2]))  # type: ignore[call-overload]

    def __str__(self) -> str:
        return f"{self.wall_ms}.{self.logical}@{self.node}"


def _wall_ms() -> int:
    return time.time_ns() // 1_000_000


class HLClock:
    """Per-node clock. ``now()`` for local events, ``update(remote)`` on receive."""

    def __init__(self, node: str, physical: Callable[[], int] = _wall_ms) -> None:
        self.node = node
        self._physical = physical
        self._last = HLC(0, 0, node)

    def now(self) -> HLC:
        pt = self._physical()
        if pt > self._last.wall_ms:
            self._last = HLC(pt, 0, self.node)
        else:
            self._last = HLC(self._last.wall_ms, self._last.logical + 1, self.node)
        return self._last

    def update(self, remote: HLC) -> HLC:
        pt = self._physical()
        wall = max(pt, self._last.wall_ms, remote.wall_ms)
        if wall == self._last.wall_ms and wall == remote.wall_ms:
            logical = max(self._last.logical, remote.logical) + 1
        elif wall == self._last.wall_ms:
            logical = self._last.logical + 1
        elif wall == remote.wall_ms:
            logical = remote.logical + 1
        else:
            logical = 0
        self._last = HLC(wall, logical, self.node)
        return self._last

    def physical_ms(self) -> int:
        return self._physical()
