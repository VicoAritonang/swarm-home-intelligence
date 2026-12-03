"""T3 FDD — fault detection & diagnosis from BMS telemetry + experiment ET3 (docs/22 §T3).

Input: 6-hour windows (72 × 5 min) of one public zone's logged signals (sensed temperature, set-point,
AC state and metered power, lighting command/power/lux, ventilation command, CO₂, people count, weather)
+ the zone type. Output: {normal, filter_clog, refrigerant_leak, sensor_drift, damper_stuck, lamp_failure}.

Training regimes (clients = buildings; a building's BMS data stays in the building):
  central  — all buildings pooled (upper bound, needs data sharing)
  fedavg   — FedAvg over buildings
  local    — each building trains alone (no collaboration), evaluated on the test towers

Metrics on unseen test towers: window macro-F1 / per-class recall, false alarms per zone-day, fault
detection rate and detection delay. The alarm rule (P(fault) > τ for k consecutive steps) is calibrated
on the *training* towers to ≤ 0.1 false alarms per zone-day — an FDD that cries wolf is useless to a
facility manager. Results feed the operations analysis (ET4: work orders, MTTD, avoided waste).

    python scripts/tower/train_fdd.py
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from torch import nn

from homeswarm.tower import spec as S

ROOT = Path(__file__).resolve().parents[2]
W = 72
FA_TARGET = 0.1  # false alarms per zone-day the alarm rule is calibrated to (on train towers)
torch.set_num_threads(4)


class FDDNet(nn.Module):
    """1D-CNN, ~14k params — fits an ESP32-S3 / edge peer after int8 quantisation."""

    def __init__(self, n_feat: int, n_type: int, n_cls: int = S.N_FAULTS):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_feat, 32, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(32, 32, 5, padding=2, stride=3), nn.ReLU(),
                                  nn.Conv1d(32, 32, 5, padding=2, stride=2), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64 + n_type, 64), nn.ReLU(), nn.Linear(64, n_cls))

    def forward(self, x, zt):
        h = self.conv(x.transpose(1, 2))
        h = torch.cat([h.mean(-1), h.amax(-1), zt], -1)
        return self.head(h)


def load(split: str):
    z = np.load(ROOT / "data" / "processed" / f"tower_telemetry_{split}.npz")
    X = z["X"].astype(np.float32)
    # engineered, physics-aware channels (what an FDD engineer would compute in the BMS)
    feats = list(z["features"])
    t_err = X[..., feats.index("t_sens")] - np.where(X[..., feats.index("ac_on")] > 0, X[..., feats.index("ac_sp")],
                                                     X[..., feats.index("t_sens")])
    lamp_gap = X[..., feats.index("lamp_kw_per_kw")] - X[..., feats.index("lvl_cmd")]
    X = np.concatenate([X, t_err[..., None], lamp_gap[..., None]], -1)
    X[..., feats.index("co2")] /= 1000.0
    X[..., feats.index("people_est")] = np.log1p(np.maximum(X[..., feats.index("people_est")], 0))
    X[..., feats.index("ghi")] /= 1000.0
    for k in ("t_sens", "ac_sp", "t_out"):
        X[..., feats.index(k)] = (X[..., feats.index(k)] - 26.0) / 4.0
    zt = np.eye(S.N_ZT, dtype=np.float32)[z["ztype"]]  # [B, P, nZT]
    zt = np.concatenate([zt, z["has_ac"][..., None].astype(np.float32)], -1)
    return X, z["Y"].astype(np.int64), zt, z["zmask"]


def windows(X, Y, zmask, stride, rng, normal_keep=0.25):
    B, T, P, _ = X.shape
    idx = []
    for b in range(B):
        for p_ in range(P):
            if not zmask[b, p_]:
                continue
            for t in range(W, T, stride):
                if Y[b, t, p_] == 0 and rng.random() > normal_keep:
                    continue
                idx.append((b, t, p_))
    return np.asarray(idx)


def batch_of(X, Y, ZT, idx):
    b, t, p_ = idx[:, 0], idx[:, 1], idx[:, 2]
    tt = t[:, None] + np.arange(-W + 1, 1)[None, :]
    x = X[b[:, None], tt, p_[:, None]]
    return torch.tensor(x), torch.tensor(ZT[b, p_]), torch.tensor(Y[b, t, p_])


def train_model(model, X, Y, ZT, idx, epochs, lr=2e-3, bs=256, seed=0, class_w=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    lossf = nn.CrossEntropyLoss(weight=class_w)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(idx))
        for i in range(0, len(perm), bs):
            x, zt, y = batch_of(X, Y, ZT, idx[perm[i: i + bs]])
            opt.zero_grad()
            lossf(model(x, zt), y).backward()
            opt.step()
    return model


@torch.no_grad()
def predict_all(model, X, ZT, zmask):
    """Sliding prediction for every zone & step ≥ W → probs [B, T, P, C] (NaN before W)."""
    model.eval()
    B, T, P, _ = X.shape
    out = np.full((B, T, P, S.N_FAULTS), np.nan, np.float32)
    for b in range(B):
        for p_ in range(P):
            if not zmask[b, p_]:
                continue
            ts = np.arange(W, T)
            x = np.stack([X[b, t - W + 1: t + 1, p_] for t in ts])
            zt = np.repeat(ZT[b, p_][None], len(ts), 0)
            out[b, ts, p_] = torch.softmax(model(torch.tensor(x), torch.tensor(zt)), -1).numpy()
    return out


def evaluate(probs, Y, zmask, tau=0.5, k=3, event_only=False):
    B, T, P, _ = probs.shape
    valid = ~np.isnan(probs[..., 0]) & zmask[:, None, :]
    pred = np.nan_to_num(probs).argmax(-1)
    res = {"tau": tau, "k": k}
    if not event_only:
        yt, yp = Y[valid], pred[valid]
        res.update({"macro_f1": float(f1_score(yt, yp, average="macro")),
                    "recall": dict(zip(S.FAULTS, recall_score(yt, yp, average=None, labels=range(S.N_FAULTS),
                                                              zero_division=0).tolist(), strict=True))})
    # event level: alarm when P(fault) = 1 − P(normal) > τ for k consecutive steps
    delays, detected, n_faults, false_alarms, normal_zone_days = [], 0, 0, 0, 0.0
    diag_ok = []
    alarm = (1.0 - np.nan_to_num(probs[..., 0], nan=1.0) > tau) & valid
    run = np.zeros_like(alarm, dtype=np.int32)
    for t in range(1, T):
        run[:, t] = np.where(alarm[:, t], run[:, t - 1] + 1, 0)
    fired = run >= k
    for b in range(B):
        for p_ in range(P):
            if not zmask[b, p_]:
                continue
            lab = Y[b, :, p_]
            if (lab > 0).any():
                n_faults += 1
                t0 = int(np.argmax(lab > 0))
                hits = np.nonzero(fired[b, t0:, p_])[0]
                if len(hits):
                    detected += 1
                    delays.append(hits[0] * 5 / 60.0)
                    t_hit = t0 + hits[0]
                    diag_ok.append(int(np.nan_to_num(probs[b, t_hit, p_, 1:]).argmax() + 1 == lab[t_hit:].max()))
                false_alarms += int((np.diff(fired[b, :t0, p_].astype(int)) == 1).sum())
                normal_zone_days += t0 * 5 / 1440
            else:
                false_alarms += int((np.diff(fired[b, :, p_].astype(int)) == 1).sum())
                normal_zone_days += T * 5 / 1440
    res.update({"faults": n_faults, "detection_rate": detected / max(n_faults, 1),
                "delay_h_median": float(np.median(delays)) if delays else None,
                "delay_h_mean": float(np.mean(delays)) if delays else None,
                "false_alarms_per_zone_day": false_alarms / max(normal_zone_days, 1e-6),
                "diagnosis_acc": float(np.mean(diag_ok)) if diag_ok else None})
    return res


def calibrate(probs, Y, zmask):
    """Pick (τ, k) on training towers: max detection rate s.t. false alarms ≤ FA_TARGET per zone-day."""
    best, curve = None, []
    for k in (6, 12, 24):
        for tau in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
            r = evaluate(probs, Y, zmask, tau, k, event_only=True)
            curve.append({key: r[key] for key in ("tau", "k", "detection_rate", "false_alarms_per_zone_day",
                                                  "delay_h_median")})
            if r["false_alarms_per_zone_day"] <= FA_TARGET and (best is None or r["detection_rate"] > best[2]):
                best = (tau, k, r["detection_rate"])
    return (best or (0.99, 24, 0.0))[:2], curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    Xtr, Ytr, ZTtr, Mtr = load("train")
    Xte, Yte, ZTte, Mte = load("test_iid")
    n_feat, n_type = Xtr.shape[-1], ZTtr.shape[-1]
    idx_tr = windows(Xtr, Ytr, Mtr, 3, rng)
    cnt = np.bincount(Ytr[idx_tr[:, 0], idx_tr[:, 1], idx_tr[:, 2]], minlength=S.N_FAULTS)
    cw = torch.tensor((cnt.sum() / np.maximum(cnt, 1) / S.N_FAULTS) ** 0.5, dtype=torch.float32)
    print("train windows", len(idx_tr), "class counts", cnt.tolist())
    out = ROOT / "reports" / "raw" / "tower"
    res = {}
    # central
    m = train_model(FDDNet(n_feat, n_type), Xtr, Ytr, ZTtr, idx_tr, args.epochs, seed=args.seed, class_w=cw)
    cal_b = slice(0, 8)  # calibrate the alarm rule on 8 training towers
    (tau, k), curve = calibrate(predict_all(m, Xtr[cal_b], ZTtr[cal_b], Mtr[cal_b]), Ytr[cal_b], Mtr[cal_b])
    pte = predict_all(m, Xte, ZTte, Mte)
    res["central"] = evaluate(pte, Yte, Mte, tau, k)
    res["central"]["raw_argmax_rule"] = evaluate(pte, Yte, Mte, 0.5, 3, event_only=True)
    res["central"]["calibration_curve_train"] = curve
    np.savez_compressed(ROOT / "data" / "processed" / "fdd_test_probs.npz", probs=pte.astype(np.float16), Y=Yte,
                        zmask=Mte, tau=tau, k=k)
    torch.save(m.state_dict(), ROOT / "data" / "processed" / "fdd_central.pt")
    print("central", json.dumps(res["central"]))
    # fedavg over buildings
    clients = [idx_tr[idx_tr[:, 0] == b] for b in range(Xtr.shape[0])]
    glob = FDDNet(n_feat, n_type)
    n_par = sum(p.numel() for p in glob.parameters())
    for r in range(args.rounds):
        chosen = rng.choice(len(clients), size=max(2, len(clients) // 2), replace=False)
        states, ws = [], []
        for c in chosen:
            loc = train_model(copy.deepcopy(glob), Xtr, Ytr, ZTtr, clients[c], 1, seed=int(rng.integers(1 << 30)), class_w=cw)
            states.append(loc.state_dict())
            ws.append(len(clients[c]))
        w = np.asarray(ws, float) / sum(ws)
        glob.load_state_dict({k: sum(wi * s[k] for wi, s in zip(w, states, strict=True)) for k in states[0]})
        if r % 5 == 0:
            print(f"  fedavg round {r}", flush=True)
    (tau_f, k_f), _ = calibrate(predict_all(glob, Xtr[cal_b], ZTtr[cal_b], Mtr[cal_b]), Ytr[cal_b], Mtr[cal_b])
    res["fedavg"] = evaluate(predict_all(glob, Xte, ZTte, Mte), Yte, Mte, tau_f, k_f)
    res["fedavg"]["upload_mb"] = args.rounds * (len(clients) // 2) * n_par * 4 / 1e6
    torch.save(glob.state_dict(), ROOT / "data" / "processed" / "fdd_fedavg.pt")
    print("fedavg", json.dumps(res["fedavg"]))
    # local-only (4 random buildings)
    locs = []
    for c in rng.choice(len(clients), size=4, replace=False):
        mloc = train_model(FDDNet(n_feat, n_type), Xtr, Ytr, ZTtr, clients[c], args.epochs * 3, seed=args.seed, class_w=cw)
        own = slice(int(c), int(c) + 1)
        (tau_l, k_l), _ = calibrate(predict_all(mloc, Xtr[own], ZTtr[own], Mtr[own]), Ytr[own], Mtr[own])
        locs.append(evaluate(predict_all(mloc, Xte, ZTte, Mte), Yte, Mte, tau_l, k_l))
    res["local"] = {k: float(np.mean([r_[k] for r_ in locs if r_[k] is not None])) for k in
                    ("macro_f1", "detection_rate", "delay_h_median", "false_alarms_per_zone_day")}
    print("local", json.dumps(res["local"]))
    res["params"] = n_par
    res["train_windows"] = int(len(idx_tr))
    (out / "et3_fdd.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
