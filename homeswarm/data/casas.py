"""CASAS raw → bronze parser (docs/13 §2): sensor events + labelled activity intervals.

Line format::

    2010-11-04 00:03:50.209589 M003 ON Sleeping begin
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from homeswarm.core.constants import ACT

ROOT = Path(__file__).resolve().parents[2]
LABEL_MAP = yaml.safe_load((ROOT / "configs" / "data" / "label_map.yaml").read_text(encoding="utf-8"))


@dataclass
class Events:
    t_min: np.ndarray  # float minutes since dataset start (local midnight of day 0)
    sensor: np.ndarray  # str
    value: np.ndarray  # str
    t0: datetime


def _parse_ts(date: str, time: str) -> datetime:
    if "." not in time:
        time += ".0"
    return datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M:%S.%f")


def parse(path: str | Path, max_lines: int | None = None):
    """Returns (events, intervals) with intervals = [(start_min, end_min, act_idx)]."""
    times, sensors, values = [], [], []
    open_acts: dict[str, float] = {}
    intervals: list[tuple[float, float, int, str]] = []
    t0 = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                ts = _parse_ts(parts[0], parts[1])
            except ValueError:
                continue
            if t0 is None:
                t0 = ts.replace(hour=0, minute=0, second=0, microsecond=0)
            tm = (ts - t0).total_seconds() / 60.0
            times.append(tm)
            sensors.append(parts[2])
            values.append(parts[3])
            if len(parts) >= 6 and parts[-1] in ("begin", "end"):
                label = parts[4]
                if parts[-1] == "begin":
                    open_acts[label] = tm
                elif label in open_acts:
                    s = open_acts.pop(label)
                    hs = LABEL_MAP["casas"].get(label)
                    if hs is not None and tm > s:
                        intervals.append((s, tm, ACT[hs], label))
    ev = Events(np.asarray(times), np.asarray(sensors), np.asarray(values), t0)
    return ev, _fill_gaps(sorted(intervals))


def _fill_gaps(iv: list[tuple[float, float, int, str]]) -> list[tuple[float, float, int]]:
    """Unlabelled time at home → idle_other; time between Leave_Home and Enter_Home → away."""
    out: list[tuple[float, float, int]] = []
    away = False
    for s, e, a, raw in iv:
        if out and s - out[-1][1] > 1.0:
            out.append((out[-1][1], s, ACT["away"] if away else ACT["idle_other"]))
        out.append((s, e, a))
        if raw.startswith("Leave_Home"):
            away = True
        elif raw.startswith("Enter_Home") or a != ACT["enter_leave"]:
            away = False
    return _merge(out)


def _merge(iv: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    out: list[tuple[float, float, int]] = []
    for s, e, a in iv:
        if out and out[-1][2] == a and s - out[-1][1] <= 1.0:
            out[-1] = (out[-1][0], max(e, out[-1][1]), a)
        elif out and s < out[-1][1]:  # overlapping labels: keep the earlier, clip
            if e > out[-1][1]:
                out.append((out[-1][1], e, a))
        else:
            out.append((s, e, a))
    return out
