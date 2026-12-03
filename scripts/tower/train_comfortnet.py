"""T1 ComfortNet + experiment ET1 (docs/22 §ET1): learn thermal comfort from real field votes.

Data: ASHRAE Global Thermal Comfort Database II v2.1 (Zenodo 4993952, CC-BY-4.0), downloaded to
``data/raw/ashrae_db2``. Split is *by building* (a new apartment tower is a new building):
70 % train / 15 % val / 15 % test buildings, stratified so test contains tropical multifamily
buildings.

Compared on the held-out buildings:
  * PMV (Fanger, the column shipped in the DB; ISO 7730 standard practice) → P(dissat) = PPD
  * ComfortNet centralised (all training buildings pooled)
  * ComfortNet FedAvg (clients = training buildings; raw votes never leave a building)
  * Local-only (one model per building, averaged over buildings)  — the "no collaboration" baseline

Writes data/processed/comfortnet.npz (used by TowerSwarm-Sim) and reports/raw/tower/et1_comfort.json.

    python scripts/tower/train_comfortnet.py [--rounds 60]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

from homeswarm.agents import networks as nn
from homeswarm.tower import comfort

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "ashrae_db2"
OUT = ROOT / "reports" / "raw" / "tower"


def load_frame() -> pd.DataFrame:
    m = pd.read_csv(RAW / "db_measurements_v2.1.0.csv.gz", low_memory=False)
    md = pd.read_csv(RAW / "db_metadata.csv")
    d = m.merge(md[["building_id", "country", "climate", "building_type", "cooling_type"]], on="building_id")
    d["t_out"] = d["t_out"].fillna(d["t_out_isd"])
    d = d[d.thermal_sensation.notna() & d.ta.notna() & d.cooling_type.notna()].copy()
    # imputation with physically sensible defaults (documented in docs/21 §4.1)
    d["rh"] = d["rh"].fillna(d.groupby("building_id")["rh"].transform("median")).fillna(55.0)
    d["vel"] = d["vel"].fillna(0.1).clip(0.0, 3.0)
    d["met"] = d["met"].fillna(1.2).clip(0.7, 4.0)
    d["clo"] = d["clo"].fillna(0.55).clip(0.0, 2.0)
    d["t_out"] = d["t_out"].fillna(d.groupby("building_id")["t_out"].transform("median"))
    d = d[d.t_out.notna()]
    d["ac_mode"] = (d.cooling_type == "air conditioned").astype(float) + 0.5 * (d.cooling_type == "mixed mode")
    d["residential"] = (d.building_type == "multifamily housing").astype(float)
    d["tsv"] = np.clip(np.round(d.thermal_sensation), -3, 3).astype(int) + 3
    pref = d.thermal_preference.map({"cooler": 0, "no change": 1, "warmer": 2})
    d["pref"] = pref.fillna(-1).astype(int)
    d["tropical"] = d.climate.str.contains("tropical", na=False)
    return d.reset_index(drop=True)


def split_buildings(d: pd.DataFrame, seed: int = 0):
    rng = np.random.default_rng(seed)
    b = d.groupby("building_id").agg(n=("tsv", "size"), trop=("tropical", "first"),
                                     res=("residential", "first")).reset_index()
    b["stratum"] = b.trop.astype(int) * 2 + b.res.astype(int)
    tr, va, te = [], [], []
    for _, g in b.groupby("stratum"):
        ids = g.building_id.to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        te += list(ids[: int(round(0.15 * n))])
        va += list(ids[int(round(0.15 * n)): int(round(0.30 * n))])
        tr += list(ids[int(round(0.30 * n)):])
    return set(tr), set(va), set(te)


def arrays(d: pd.DataFrame):
    x = d[list(comfort.FEATURES)].to_numpy(np.float32)
    return x, d.tsv.to_numpy(np.int32), d.pref.to_numpy(np.int32)


def init_params(key, mu, sd, hidden=(64, 64)):
    p = nn.init_mlp(key, (len(comfort.FEATURES), *hidden), comfort.TSV_CLASSES + comfort.PREF_CLASSES, 0.01)
    return {"mu": jnp.asarray(mu), "sd": jnp.asarray(sd), "layers": p["layers"], "head": p["head"]}


def loss_fn(params, x, y_tsv, y_pref):
    tl, pl = comfort.forward(params, x)
    l1 = optax.softmax_cross_entropy_with_integer_labels(tl, y_tsv).mean()
    valid = y_pref >= 0
    l2 = optax.softmax_cross_entropy_with_integer_labels(pl, jnp.maximum(y_pref, 0))
    l2 = (l2 * valid).sum() / jnp.maximum(valid.sum(), 1)
    return l1 + 0.5 * l2


def trainable(p):
    return {"layers": p["layers"], "head": p["head"]}


def merge(p, t):
    return {**p, **t}


def make_sgd(lr):
    tx = optax.adam(lr)

    @jax.jit
    def step(params, opt, x, yt, yp):
        g = jax.grad(lambda t: loss_fn(merge(params, t), x, yt, yp))(trainable(params))
        upd, opt = tx.update(g, opt)
        return merge(params, optax.apply_updates(trainable(params), upd)), opt

    return tx, step


def fit(params, x, yt, yp, epochs, lr=2e-3, batch=512, seed=0):
    tx, step = make_sgd(lr)
    opt = tx.init(trainable(params))
    rng = np.random.default_rng(seed)
    n = len(x)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i: i + batch]
            params, opt = step(params, opt, x[idx], yt[idx], yp[idx])
    return params


def evaluate(params, x, yt, d_test: pd.DataFrame) -> dict:
    pr = comfort.predict(params, jnp.asarray(x))
    pd_ = np.asarray(pr["p_dissat"])
    tsv_hat = np.asarray(pr["tsv"])
    y_dis = (np.abs(yt - 3) >= 2).astype(int)
    out = {"auc_dissat": float(roc_auc_score(y_dis, pd_)), "mae_tsv": float(mean_absolute_error(yt - 3, tsv_hat)),
           "brier_dissat": float(np.mean((pd_ - y_dis) ** 2)), "dissat_rate": float(y_dis.mean())}
    for name, mask in (("tropical", d_test.tropical.to_numpy()), ("tropical_res", (d_test.tropical & (d_test.residential > 0)).to_numpy())):
        if mask.sum() > 50 and len(np.unique(y_dis[mask])) == 2:
            out[f"auc_dissat_{name}"] = float(roc_auc_score(y_dis[mask], pd_[mask]))
            out[f"mae_tsv_{name}"] = float(mean_absolute_error(yt[mask] - 3, tsv_hat[mask]))
            out[f"n_{name}"] = int(mask.sum())
    return out


def pmv_baseline(d_test: pd.DataFrame) -> dict:
    m = d_test.pmv.notna() & d_test.ppd.notna()
    y = (np.abs(d_test.tsv[m] - 3) >= 2).astype(int).to_numpy()
    out = {"n": int(m.sum()), "auc_dissat": float(roc_auc_score(y, d_test.ppd[m])),
           "mae_tsv": float(mean_absolute_error(d_test.tsv[m] - 3, np.clip(d_test.pmv[m], -3, 3))),
           "brier_dissat": float(np.mean((d_test.ppd[m] / 100 - y) ** 2))}
    t = m & d_test.tropical & (d_test.residential > 0)
    if t.sum() > 50:
        yt = (np.abs(d_test.tsv[t] - 3) >= 2).astype(int).to_numpy()
        out["auc_dissat_tropical_res"] = float(roc_auc_score(yt, d_test.ppd[t]))
        out["mae_tsv_tropical_res"] = float(mean_absolute_error(d_test.tsv[t] - 3, np.clip(d_test.pmv[t], -3, 3)))
        out["n_tropical_res"] = int(t.sum())
    return out


def fedavg(p0, clients, rounds, frac=0.25, local_epochs=2, lr=2e-3, seed=0, log=print):
    rng = np.random.default_rng(seed)
    params = p0
    bytes_up = 0
    n_par = sum(int(np.prod(v.shape)) for v in jax.tree_util.tree_leaves(trainable(p0)))
    for r in range(rounds):
        k = max(2, int(frac * len(clients)))
        chosen = rng.choice(len(clients), size=k, replace=False)
        ws, ups = [], []
        for c in chosen:
            x, yt, yp = clients[c]
            loc = fit(params, x, yt, yp, local_epochs, lr=lr, batch=64, seed=int(rng.integers(1 << 30)))
            ups.append(trainable(loc))
            ws.append(len(x))
            bytes_up += n_par * 4
        w = np.asarray(ws, float) / sum(ws)
        avg = jax.tree_util.tree_map(lambda *xs: sum(wi * xi for wi, xi in zip(w, xs, strict=True)), *ups)
        params = merge(params, avg)
        if r % 10 == 0:
            log(f"  fedavg round {r}/{rounds}")
    return params, bytes_up


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="re-evaluate the saved model on the PMV rows")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_frame()
    tr_b, va_b, te_b = split_buildings(d, args.seed)
    dtr, dva, dte = (d[d.building_id.isin(s)] for s in (tr_b, va_b, te_b))
    print(f"rows train={len(dtr)} val={len(dva)} test={len(dte)}; buildings {len(tr_b)}/{len(va_b)}/{len(te_b)}")
    xtr, ytr, ptr = arrays(dtr)
    xva, yva, _ = arrays(dva)
    xte, yte, _ = arrays(dte)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    key = jax.random.PRNGKey(args.seed)
    res: dict = {"data": {"source": "ASHRAE Global Thermal Comfort DB II v2.1 (Zenodo 4993952)",
                          "rows": {"train": len(dtr), "val": len(dva), "test": len(dte)},
                          "buildings": {"train": len(tr_b), "val": len(va_b), "test": len(te_b)},
                          "features": list(comfort.FEATURES)}}
    res["pmv_ppd"] = pmv_baseline(dte)
    print("PMV/PPD baseline:", res["pmv_ppd"])
    pmv_rows = dte[dte.pmv.notna() & dte.ppd.notna()]
    if args.eval_only:
        prev = json.loads((OUT / "et1_comfort.json").read_text())
        xp, yp_, _ = arrays(pmv_rows)
        prev["central_on_pmv_rows"] = evaluate(comfort.load(), xp, yp_, pmv_rows)
        prev["pmv_ppd"] = res["pmv_ppd"]
        (OUT / "et1_comfort.json").write_text(json.dumps(prev, indent=1))
        print("central on PMV rows:", prev["central_on_pmv_rows"])
        return

    # centralised (pooled) — the upper bound; model-select epochs on val buildings
    best, best_auc, p = None, -1.0, init_params(key, mu, sd)
    for ep in range(args.epochs):
        p = fit(p, xtr, ytr, ptr, 1, seed=args.seed + ep)
        auc = evaluate(p, xva, yva, dva)["auc_dissat"]
        if auc > best_auc:
            best, best_auc = p, auc
    res["central"] = evaluate(best, xte, yte, dte)
    print("central:", res["central"])
    xp, yp_, _ = arrays(pmv_rows)
    res["central_on_pmv_rows"] = evaluate(best, xp, yp_, pmv_rows)  # fair comparison with PMV
    comfort.save(best, meta={"split_seed": args.seed, "val_auc": best_auc, "test": res["central"],
                             "source": "ASHRAE DB II v2.1"})

    # federated — clients are buildings (votes never leave the building)
    clients = []
    for _, g in dtr.groupby("building_id"):
        if len(g) >= 20:
            clients.append(arrays(g))
    t1 = time.time()
    pf, nbytes = fedavg(init_params(key, mu, sd), clients, args.rounds, seed=args.seed)
    res["fedavg"] = {**evaluate(pf, xte, yte, dte), "clients": len(clients), "rounds": args.rounds,
                     "upload_mb": nbytes / 1e6, "wall_s": round(time.time() - t1, 1)}
    print("fedavg:", res["fedavg"])

    # local-only: each building trains alone; evaluate a sample of local models on the test buildings
    rng = np.random.default_rng(args.seed)
    big = [c for c in clients if len(c[0]) >= 200]
    sample = [big[i] for i in rng.choice(len(big), size=min(12, len(big)), replace=False)]
    locs = [evaluate(fit(init_params(key, mu, sd), *c, epochs=20, batch=64), xte, yte, dte) for c in sample]
    res["local_only"] = {k: float(np.mean([r[k] for r in locs if k in r])) for k in ("auc_dissat", "mae_tsv", "brier_dissat")}
    res["local_only"]["models"] = len(locs)
    print("local-only:", res["local_only"])
    res["wall_s"] = round(time.time() - t0, 1)
    (OUT / "et1_comfort.json").write_text(json.dumps(res, indent=1))
    print("saved", comfort.MODEL_PATH)


if __name__ == "__main__":
    main()
