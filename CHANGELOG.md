# Changelog

## TowerSwarm-Sim (apartment tower, docs/21–22)

### 0.2.0 (learners & tooling; physics unchanged)
- **Hive** swarm architecture (`homeswarm/tower/hive.py`): 9 device-species heads, learned 16-d area messages over the
  lossy Building Field Map (neighbour / floor / tower pooling, dropout, dead peers silenced), local critics.
- **Swarm learning** (`hive_train.py`, mode `dec`): per-edge-peer parameter copies, per-copy normalisation /
  clipping / Adam, ring gossip inside a tower, role federation across towers, DIAL-style message gradients; ablations
  `hive_dec_nomsg`, `hive_dec_isolated`, shared-parameter `hive`.
- Multi-seed evaluation (variants pooled, stratified bootstrap, probability of improvement), ET8 sensitivity, bench,
  verdict table in the report; Lab "Eksperimen" tab with a whitelisted job runner (Start / pause / cancel, live curves).
- `INSTALL.cmd` also installs a fresh git clone (online mode, same pins via `requirements/win-cpu.lock.txt`); the Lab caps
  parallel training runs by RAM (~4 GB committed per hive_dec run → 2 on a 16 GB PC); `.gitattributes` keeps LF for
  Dockerfiles / shell scripts.

### 0.1.0
- New JAX simulator `homeswarm/tower`: 256 padded zone slots (200 units + 55 public + plant agent), 5-min step,
  2R2C per zone with an edge list (party walls, corridor doors, slabs), resident population with trips through
  the building, lift queueing, CO₂/CO mass balance with DCV, presence-lighting coverage model, PV/BESS/water
  tank/pumps/pool/EV/lifts, five equipment fault types with ground-truth labels, edge-peer crash fallback and a
  lossy stigmergic Building Field Map.
- Occupant dissatisfaction from **ComfortNet** trained on the ASHRAE Global Thermal Comfort DB II (personalised
  per unit by shifting with the residents' preferred set-point).
- Monetised multi-objective reward (energy at B-3 TOU tariff + priced comfort/IAQ/visual/override/lift/EV/...).
- Calibration fixes during development: reference-building jitter returned 1.0 for absolute ranges (AC capacity
  1 W/m²) → midpoint; lift queue saturated (1 passenger per round trip) → 3 per round trip; team peak penalty was
  applied once per agent (×~100) → shared equally; hall/gym ventilation sized for ≈7.5 L/s per person.

## HomeSwarm-Sim

Semver per docs/15 §14: every physics/reward/user-model behaviour change bumps the minor version;
results always state the sim version they were produced with.

### 1.1.0
- **User model:** a sleeping occupant no longer overrides the lights while an awake occupant is in
  the same zone. Found while debugging E1 (MAPPO > RBC gate, docs/14 §3): v1.0.0 produced an
  on/off override ping-pong between a sleeper and an awake room-mate that no controller could
  avoid, inflating `Override/day` for every policy (RBC and MAPPO alike).
- Obs: outdoor RH added as the 18th global feature (docs/15 §6.1 listed 17 scalars for 18 dims).

### 1.0.0
- First implementation of docs/15: 2R2C multi-zone thermal + humidity, daylight/lamp model,
  semi-Markov occupants fitted on CASAS Aruba, user/override model, sensors + faults, network
  model (HRW placement, crashes, partitions, loss, CRDT replicas), shield masks, reward & KPIs.
