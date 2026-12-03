"""E7 — aggregation strategies for activity recognition on CASAS Aruba (docs/05 E7, docs/16 §6).

Clients = Dirichlet(α) label-skew partitions of the temporal training split (non-IID).
Variants: local-only, centralised (upper bound), FedAvg, FedProx, gossip (ring / random-k2),
gossip + int8, plus 20 % churn for FedAvg and gossip. Reports macro-F1 on the held-out last
20 % of days, bytes exchanged, rounds to target.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from homeswarm.perception import datasets
from homeswarm.perception import fl as F
from homeswarm.perception.models import Student, Teacher, n_params

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


def macro_f1(model, x, y) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(-1).numpy()
    model.train()
    return float(f1_score(y.numpy(), pred, average="macro", labels=np.unique(y.numpy())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--clients", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--arch", default="student", choices=["student", "teacher"])
    args = ap.parse_args()
    out = ROOT / "reports" / "raw" / "e7"
    out.mkdir(parents=True, exist_ok=True)
    ws = datasets.build("aruba")
    (xtr, ytr), (xte, yte) = datasets.temporal_split(ws)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    Xte, Yte = torch.tensor(xte), torch.tensor(yte)
    print(f"windows train={len(xtr)} test={len(xte)} features={xtr.shape[1]} classes={np.unique(ytr).tolist()}")
    make = (lambda: Student(xtr.shape[1])) if args.arch == "student" else (lambda: Teacher(xtr.shape[1]))
    print("params:", n_params(make()))
    results: dict[str, list[dict]] = {}
    lr, batch, epochs = 1e-3, 256, 1

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        parts = datasets.dirichlet_partition(ytr, args.clients, args.alpha, rng)
        clients = [(torch.tensor(xtr[p]), torch.tensor(ytr[p])) for p in parts]
        sizes = [len(p) for p in parts]
        gen = torch.Generator().manual_seed(seed)
        init = make()

        def local(m, x, y, g, mu_prox=0.0):
            F.local_train(m, x, y, epochs, lr, batch, prox_mu=mu_prox, global_state=g, gen=gen)

        def record(name, curve, nbytes):
            results.setdefault(name, []).append({"seed": seed, "f1_curve": curve, "final_f1": curve[-1],
                                                 "bytes": nbytes})
            print(f"seed {seed} {name:>22s} F1={curve[-1]:.3f}  bytes={nbytes / 1e6:.1f} MB", flush=True)

        # centralised upper bound
        m = copy.deepcopy(init)
        X, Y = torch.tensor(xtr), torch.tensor(ytr)
        curve = []
        for _ in range(args.rounds):
            F.local_train(m, X, Y, 1, lr, batch, gen=gen)
            curve.append(macro_f1(m, Xte, Yte))
        record("central", curve, 0)
        # local only: each client alone, mean F1 on the shared test set
        curves = []
        for x, y in clients:
            m = copy.deepcopy(init)
            c = []
            for _ in range(args.rounds):
                F.local_train(m, x, y, 1, lr, batch, gen=gen)
                c.append(macro_f1(m, Xte, Yte))
            curves.append(c)
        record("local_only", np.mean(curves, 0).tolist(), 0)
        # FedAvg / FedProx (+ churn)
        for name, mu_p, churn in (("fedavg", 0.0, 0.0), ("fedprox_mu0.01", 0.01, 0.0), ("fedavg_churn20", 0.0, 0.2)):
            g = copy.deepcopy(init)
            curve, tot = [], 0
            for _ in range(args.rounds):
                part = (rng.random(args.clients) >= churn).tolist()
                g, b = F.fedavg_round(g, clients, lambda m, x, y, gs, mp=mu_p: local(m, x, y, gs, mp), part)
                tot += b
                curve.append(macro_f1(g, Xte, Yte))
            record(name, curve, tot)
        # gossip (serverless)
        n = args.clients
        topo = {"ring": lambda i: [(i - 1) % n, (i + 1) % n],
                "random_k2": lambda i: [j for j in range(n) if j != i]}
        for name, t, int8, churn in (("gossip_ring", "ring", False, 0.0), ("gossip_random", "random_k2", False, 0.0),
                                     ("gossip_random_int8", "random_k2", True, 0.0),
                                     ("gossip_random_churn20", "random_k2", False, 0.2)):
            models = [copy.deepcopy(init) for _ in range(n)]
            curve, tot = [], 0
            for _ in range(args.rounds):
                part = (rng.random(n) >= churn).tolist()
                for (x, y), mdl, on in zip(clients, models, part, strict=True):
                    if on:
                        local(mdl, x, y, None)
                tot += F.gossip_round(models, sizes, topo[t], rng, int8, part)
                curve.append(float(np.mean([macro_f1(mdl, Xte, Yte) for mdl in models])))
            record(name, curve, tot)
    summary = {}
    for name, rows in results.items():
        f = np.array([r["final_f1"] for r in rows])
        target = 0.9 * np.mean([r["final_f1"] for r in results["central"]])
        rtt = [next((i + 1 for i, v in enumerate(r["f1_curve"]) if v >= target), None) for r in rows]
        summary[name] = {"f1_mean": round(float(f.mean()), 4), "f1_sd": round(float(f.std()), 4),
                         "MB": round(float(np.mean([r["bytes"] for r in rows])) / 1e6, 2),
                         "rounds_to_90pct_central": rtt}
    meta = {"dataset": "CASAS aruba", "windows_train": int(len(xtr)), "windows_test": int(len(xte)),
            "clients": args.clients, "alpha": args.alpha, "rounds": args.rounds, "arch": args.arch,
            "params": n_params(make()), "seeds": args.seeds, "ts": time.strftime("%Y-%m-%d %H:%M")}
    (out / f"summary_{args.arch}.json").write_text(json.dumps({"meta": meta, "summary": summary, "runs": results},
                                                              indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
