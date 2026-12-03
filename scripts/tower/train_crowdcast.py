"""T2 CrowdCast — occupancy forecasting for public zones + experiment ET5 (docs/22 §T2).

Predict the people count of a public zone 30 and 60 minutes ahead from the last hour of sensed counts,
time of day / weekend, zone type and the function-hall booking calendar. Used by agents for pre-cooling
(hall before an event, gym before the evening peak) and for lift pre-positioning.

Baselines: persistence (last value) and the per-zone hour-of-day "habit" profile learned from the first
two days of the same building (what the M4-baseline in the obs does). Model: small MLP shared by all
buildings, trained centrally and with FedAvg (clients = buildings). Evaluated on days 3–4 of unseen test
towers: MAE (people) and AUC of "zone will be occupied" (≥1 person) at +30 min.

    python scripts/tower/train_crowdcast.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from homeswarm.tower import spec as S

ROOT = Path(__file__).resolve().parents[2]
HIST = 12
HORIZONS = (6, 12)
torch.set_num_threads(4)


def features(split: str):
    z = np.load(ROOT / "data" / "processed" / f"tower_telemetry_{split}.npz")
    feats = list(z["features"])
    pe = np.log1p(np.maximum(z["X"][..., feats.index("people_est")].astype(np.float32), 0))  # [B, T, P]
    truth = z["people"].astype(np.float32)
    B, T, P = pe.shape
    t = np.arange(T)
    mod = (t * 5) % 1440
    dow = (z["start_dow"][:, None] + (t * 5) // 1440) % 7  # [B, T]
    tod = np.stack([np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440)], -1)
    ev = np.zeros((B, T, 3), np.float32)  # hall: active, starts within 60 min, attendees (log)
    for b in range(B):
        for s, e, n in zip(z["event_start"][b], z["event_end"][b], z["event_n"][b], strict=True):
            if s < 0:
                continue
            ev[b, s:e, 0] = 1
            ev[b, max(0, s - 12): s, 1] = 1
            ev[b, max(0, s - 12): e, 2] = np.log1p(n) / 5
    zt = np.eye(S.N_ZT, dtype=np.float32)[z["ztype"]]
    hall = z["ztype"] == S.TZ["hall"]
    return pe, truth, tod, dow, ev, zt, hall, z["zmask"]


def samples(pe, truth, tod, dow, ev, zt, hall, zmask, t_range):
    B, T, P = pe.shape
    X, Y = [], []
    for b in range(B):
        for p_ in range(P):
            if not zmask[b, p_]:
                continue
            ts = np.arange(max(HIST, t_range[0]), min(T - max(HORIZONS), t_range[1]))
            hist = np.stack([pe[b, ts - k, p_] for k in range(HIST)], -1)
            evf = ev[b, ts] * hall[b, p_]
            x = np.concatenate([hist, tod[ts], (dow[b, ts] >= 5)[:, None].astype(np.float32), evf,
                                np.repeat(zt[b, p_][None], len(ts), 0)], -1)
            y = np.stack([truth[b, ts + h, p_] for h in HORIZONS], -1)
            X.append(x)
            Y.append(y)
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, len(HORIZONS)))

    def forward(self, x):
        return self.f(x)  # predicts log1p(people)


def fit(m, X, Y, epochs, lr=2e-3, bs=512, seed=0):
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    Xt, Yt = torch.tensor(X), torch.tensor(np.log1p(Y))
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            j = perm[i: i + bs]
            opt.zero_grad()
            nn.functional.smooth_l1_loss(m(Xt[j]), Yt[j]).backward()
            opt.step()
    return m


def score(pred, Y):
    out = {}
    for i, h in enumerate(HORIZONS):
        occ = (Y[:, i] >= 1).astype(int)
        out[f"mae_{h * 5}min"] = float(np.mean(np.abs(pred[:, i] - Y[:, i])))
        out[f"auc_occ_{h * 5}min"] = float(roc_auc_score(occ, pred[:, i])) if 0 < occ.mean() < 1 else None
    return out


def main() -> None:
    torch.manual_seed(0)
    tr = features("train")
    te = features("test_iid")
    Xtr, Ytr = samples(*tr, (0, 10**6))
    Xte, Yte = samples(*te, (2 * S.STEPS_PER_DAY, 10**6))
    print("samples", Xtr.shape, Xte.shape)
    res = {}
    # persistence
    last = np.expm1(Xte[:, 0])
    res["persistence"] = score(np.stack([last] * len(HORIZONS), -1), Yte)
    # habit: per (building, zone, hour) mean of the first two days of the same test building
    pe, truth, *_ , zmask = te
    B, T, P = truth.shape
    habit = np.zeros((B, P, 24))
    for h in range(24):
        sl = [t for t in range(2 * S.STEPS_PER_DAY) if (t * 5 // 60) % 24 == h]
        habit[:, :, h] = np.expm1(pe[:, sl]).mean(1)
    preds = []
    for b in range(B):
        for p_ in range(P):
            if not zmask[b, p_]:
                continue
            ts = np.arange(max(HIST, 2 * S.STEPS_PER_DAY), T - max(HORIZONS))
            preds.append(np.stack([habit[b, p_, ((ts + hh) * 5 // 60) % 24] for hh in HORIZONS], -1))
    res["habit"] = score(np.concatenate(preds), Yte)
    # central MLP
    m = fit(Net(Xtr.shape[1]), Xtr, Ytr, 4)
    with torch.no_grad():
        res["mlp_central"] = score(np.expm1(m(torch.tensor(Xte)).numpy()).clip(0), Yte)
    # FedAvg over buildings
    nb = tr[0].shape[0]
    per_b = []
    for b in range(nb):
        sub = tuple(x if i == 2 else x[b: b + 1] for i, x in enumerate(tr))  # tod has no building axis
        per_b.append(samples(*sub, (0, 10**6)))
    g = Net(Xtr.shape[1])
    rng = np.random.default_rng(0)
    for _ in range(15):
        ch = rng.choice(nb, size=nb // 2, replace=False)
        sts, ws = [], []
        for c in ch:
            sts.append(fit(copy.deepcopy(g), *per_b[c], 1, seed=int(rng.integers(1 << 30))).state_dict())
            ws.append(len(per_b[c][0]))
        w = np.asarray(ws) / sum(ws)
        g.load_state_dict({k: sum(wi * s[k] for wi, s in zip(w, sts, strict=True)) for k in sts[0]})
    with torch.no_grad():
        res["mlp_fedavg"] = score(np.expm1(g(torch.tensor(Xte)).numpy()).clip(0), Yte)
    for k, v in res.items():
        print(k, v)
    (ROOT / "reports" / "raw" / "tower" / "et5_crowdcast.json").write_text(json.dumps(res, indent=1))
    torch.save(g.state_dict(), ROOT / "data" / "processed" / "crowdcast_fedavg.pt")


if __name__ == "__main__":
    main()
