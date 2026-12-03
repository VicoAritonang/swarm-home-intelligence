"""CRDT laws for the Home Field Map (docs/07 §3: commutative, associative, idempotent)."""

from __future__ import annotations

import itertools

from hypothesis import given, settings
from hypothesis import strategies as st

from homeswarm.core.field_map import Cell, FieldMap, delta_from_wire, delta_to_wire
from homeswarm.core.hlc import HLC, HLClock

zones = st.sampled_from(["Z1", "Z2", "Z3"])
fields = st.sampled_from(["occupancy_prob", "temp", "intent"])
nodes = st.sampled_from(["peer_a", "peer_b", "peer_c", "node-a"])
cells = st.builds(
    lambda z, f, n, v, c, w, lg: ((z, f, n), Cell(v, c, HLC(w, lg, n), n)),
    zones, fields, nodes, st.floats(-50, 50, allow_nan=False), st.floats(0, 1), st.integers(0, 10_000),
    st.integers(0, 5),
)
states = st.lists(cells, max_size=12).map(dict)


def fresh(node="x"):
    return FieldMap(node, HLClock(node, physical=lambda: 0))


def merged(*parts):
    fm = fresh()
    for p in parts:
        fm.merge(p)
    return fm.state()


@settings(max_examples=200)
@given(states, states)
def test_merge_commutative(a, b):
    assert merged(a, b) == merged(b, a)


@settings(max_examples=200)
@given(states, states, states)
def test_merge_associative(a, b, c):
    ab = merged(a, b)
    bc = merged(b, c)
    assert merged(ab, c) == merged(a, bc)


@settings(max_examples=200)
@given(states)
def test_merge_idempotent(a):
    assert merged(a, a) == merged(a)


@settings(max_examples=100)
@given(st.lists(st.tuples(st.integers(0, 2), zones, fields, st.floats(0, 1)), min_size=1, max_size=30),
       st.permutations(range(3)))
def test_convergence_after_partition(writes, order):
    """Replicas that see the same set of deltas in any order converge (eventual consistency)."""
    t = {"now": 1000}
    peers = [FieldMap(f"p{i}", HLClock(f"p{i}", physical=lambda: t["now"])) for i in range(3)]
    deltas = []
    for i, z, f, v in writes:
        t["now"] += 1
        deltas.append(peers[i].write(z, f, v))
    # partition healed: everyone receives all deltas, in different orders
    for k, p in enumerate(peers):
        seq = deltas if order[k] % 2 == 0 else list(reversed(deltas))
        for d in seq:
            p.merge(d)
    assert peers[0].state() == peers[1].state() == peers[2].state()


def test_decay_and_fusion():
    t = {"now": 0}
    a = FieldMap("a", HLClock("a", physical=lambda: t["now"]), half_life_s={"occupancy_prob": 60.0})
    b = FieldMap("b", HLClock("b", physical=lambda: t["now"]), half_life_s={"occupancy_prob": 60.0})
    a.merge(b.write("Z1", "occupancy_prob", 1.0, 0.9))
    t["now"] = 1000  # 1 s later — inside the fusion window
    a.write("Z1", "occupancy_prob", 0.0, 0.9)
    r = a.read("Z1", "occupancy_prob", now_ms=1000)
    assert r is not None and r.n_sources == 2 and 0.4 < float(r.value) < 0.6  # fused
    old = a.read("Z1", "occupancy_prob", now_ms=1000 + 60_000)
    assert old is not None and old.confidence < r.confidence  # pheromone evaporation


def test_wire_roundtrip():
    fm = fresh("n")
    fm.clock = HLClock("n", physical=lambda: 5)
    d = fm.write("Z2", "activity_probs", (0.1, 0.9), 0.7)
    assert delta_from_wire(delta_to_wire(d)) == d


def test_hlc_monotonic_and_causal():
    t = {"now": 100}
    c1, c2 = HLClock("a", physical=lambda: t["now"]), HLClock("b", physical=lambda: 50)
    stamps = [c1.now() for _ in range(5)]
    assert all(x < y for x, y in itertools.pairwise(stamps))
    recv = c2.update(stamps[-1])  # receiver with a slow physical clock still orders after the send
    assert recv > stamps[-1]
