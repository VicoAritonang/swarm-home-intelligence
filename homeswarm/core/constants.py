"""Taxonomies, padding sizes and action tables shared by sim and runtime (docs/15 §1, §6)."""

from __future__ import annotations

from typing import Final

# --- padding (docs/15 §1) -------------------------------------------------
MAX_ZONES: Final = 8
MAX_DEV_PER_ZONE: Final = 6
MAX_OCC: Final = 4
MAX_NEIGHBORS: Final = 4
MAX_PEERS: Final = 3

# --- activity taxonomy (docs/11 M2, K = 10) -------------------------------
ACTIVITIES: Final = (
    "sleep",
    "hygiene",
    "toilet",
    "cook",
    "eat",
    "work_study",
    "relax_tv",
    "enter_leave",
    "idle_other",
    "away",
)
N_ACT_CLASSES: Final = len(ACTIVITIES)
ACT = {name: i for i, name in enumerate(ACTIVITIES)}

# --- zones ------------------------------------------------------------------
ZONE_TYPES: Final = ("living", "bedroom", "kitchen", "corridor", "bathroom")
ZT = {name: i for i, name in enumerate(ZONE_TYPES)}

# Which zone type an activity happens in (docs/15 §5.1: "cook → kitchen").
ACTIVITY_ZONE_TYPE: Final = {
    "sleep": "bedroom",
    "hygiene": "bathroom",
    "toilet": "bathroom",
    "cook": "kitchen",
    "eat": "living",
    "work_study": "bedroom",
    "relax_tv": "living",
    "enter_leave": "living",
    "idle_other": "living",
    "away": None,
}

# --- lux targets per activity (docs/15 §4) ---------------------------------
# (target_lux, tol_low_factor, tol_high_factor)
LUX_TARGET: Final = {
    "sleep": (0.0, 0.0, 0.0),  # special-cased: discomfort = max(0, lux - 5) / 5
    "hygiene": (150.0, 0.6, 2.0),
    "toilet": (150.0, 0.6, 2.0),
    "cook": (250.0, 0.7, 1.6),
    "eat": (150.0, 0.6, 1.8),
    "work_study": (300.0, 0.7, 1.6),
    "relax_tv": (80.0, 0.5, 2.0),
    "enter_leave": (80.0, 0.5, 3.0),
    "idle_other": (120.0, 0.5, 2.5),
    "away": (0.0, 0.0, 0.0),
}

# --- personas (docs/15 §5.2) -------------------------------------------------
PERSONAS: Final = ("office", "wfh", "student", "elderly", "family_kid")
PERSONA_WEIGHTS: Final = (0.35, 0.2, 0.15, 0.15, 0.15)

# --- device classes & action tables (docs/15 §6.2) --------------------------
DEVICE_CLASSES: Final = ("none", "lamp", "curtain", "ac", "fan", "plug")
DC = {name: i for i, name in enumerate(DEVICE_CLASSES)}
N_DEVICE_CLASSES: Final = len(DEVICE_CLASSES)

LAMP_BRI_PCT: Final = (0, 10, 25, 50, 75, 100)
LAMP_CCT_K: Final = (2700, 4000, 6000)
CURTAIN_POS_PCT: Final = (0, 25, 50, 75, 100)  # percent *closed*
AC_SETPOINTS_C: Final = (22, 23, 24, 25, 26, 27, 28)

# Per-slot categorical head. Index 0 is always no-op.
#   lamp:    1..18 = bri_idx * 3 + cct_idx + 1
#   curtain: 1..5  = position index + 1
#   ac:      1 = off, 2..8 = on @ setpoint 22..28 (fan auto; docs/15 §6.2 allows a reduced head)
#   fan:     1 = off, 2 = on
#   plug:    monitor-only (no-op) — e.g. TV / rice cooker power metering
N_ACTIONS: Final = 1 + len(LAMP_BRI_PCT) * len(LAMP_CCT_K)  # 19 = widest head
ACTIONS_PER_CLASS: Final = {
    "none": 1,
    "lamp": 19,
    "curtain": 1 + len(CURTAIN_POS_PCT),
    "ac": 2 + len(AC_SETPOINTS_C),
    "fan": 3,
    "plug": 1,
}

# --- operating modes (obs "mode (5)") ----------------------------------------
MODES: Final = ("normal", "sleep", "away", "eco", "comfort")

# --- objective weights w (dim 6) for preference-conditioned policies --------
OBJECTIVES: Final = ("thermal", "visual", "energy", "switching", "override", "anticipation")
DEFAULT_W: Final = (1.0, 0.5, 1.0, 0.02, 2.0, 0.5)

# --- observation sizes (docs/15 §6.1) ----------------------------------------
GLOBAL_DIM: Final = 18
ZONE_DIM: Final = 30
NEIGH_DIM: Final = 7
DEV_DIM: Final = 13
OBS_DIM: Final = GLOBAL_DIM + ZONE_DIM + MAX_NEIGHBORS * NEIGH_DIM + MAX_DEV_PER_ZONE * DEV_DIM
