"""Named offsets into the flat Room-Agent observation (see ``obs_builder``)."""

from __future__ import annotations

from homeswarm.core.constants import DEV_DIM, GLOBAL_DIM, MAX_NEIGHBORS, NEIGH_DIM, ZONE_DIM

G = 0
SIN_H, COS_H, SIN_D, COS_D, WEEKEND, TARIFF, PRICE, TOUT, GHI, TOUT_FC, GHI_FC, RH_OUT = range(12)
W = 12  # 6 objective weights

Z0 = GLOBAL_DIM
TEMP = Z0 + 0
RH = Z0 + 1
LUX = Z0 + 2
PRESENCE = Z0 + 3
N_EST = Z0 + 4  # 4
ACT_P = Z0 + 8  # 10
OCC_FC = Z0 + 18  # 3
DEBT = Z0 + 21
TPREF = Z0 + 22
LUX_TGT = Z0 + 23
MIN_OV = Z0 + 24
MODE = Z0 + 25  # 5

N0 = GLOBAL_DIM + ZONE_DIM
D0 = N0 + MAX_NEIGHBORS * NEIGH_DIM


def dev(slot: int, field: int) -> int:
    """field: 0..5 class one-hot, 6 on, 7 level, 8 aux, 9 reserved, 10 available, 11 since, 12 power."""
    return D0 + slot * DEV_DIM + field


DEV_ON, DEV_LEVEL, DEV_AUX, DEV_AVAIL, DEV_SINCE, DEV_POWER = 6, 7, 8, 10, 11, 12
