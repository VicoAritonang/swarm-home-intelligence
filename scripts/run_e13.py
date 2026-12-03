"""E7b/E13 (sim part) — teacher → student distillation and int8 PTQ for the ESP32 student (M2-S).

Measured here: params, flash/arena bytes of the int8 model, macro-F1 float32 vs int8
(integer-exact reference), host latency of the integer reference. NOT measured here (needs the
physical ESP32-S3 + INA219, docs/16 §7): on-device latency, energy/inference, flash writes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from homeswarm.perception import datasets
from homeswarm.perception.export import quantize
from homeswarm.perception.models import Student, Teacher, n_params

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


def train(model, x, y, epochs, teacher=None, T=3.0, alpha=0.7, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = torch.tensor(x), torch.tensor(y)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 256):
            b = perm[i : i + 256]
            out = model(X[b])
            loss = F.cross_entropy(out, Y[b])
            if teacher is not None:
                with torch.no_grad():
                    t = teacher(X[b])
                kd = F.kl_div(F.log_softmax(out / T, -1), F.softmax(t / T, -1), reduction="batchmean") * T * T
                loss = alpha * kd + (1 - alpha) * loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def f1(pred, y):
    return float(f1_score(y, pred, average="macro", labels=np.unique(y)))


def main() -> None:
    ws = datasets.build("aruba")
    (xtr, ytr), (xte, yte) = datasets.temporal_split(ws)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = ((xtr - mu) / sd).astype(np.float32), ((xte - mu) / sd).astype(np.float32)
    d = xtr.shape[1]
    teacher = train(Teacher(d), xtr, ytr, 15)
    with torch.no_grad():
        f_teacher = f1(teacher(torch.tensor(xte)).argmax(-1).numpy(), yte)
    student_ce = train(Student(d), xtr, ytr, 15)
    student_kd = train(Student(d), xtr, ytr, 15, teacher=teacher)
    res = {"teacher": {"params": n_params(teacher), "f1": round(f_teacher, 4)}}
    for name, s in (("student_ce", student_ce), ("student_kd", student_kd)):
        with torch.no_grad():
            f_fp = f1(s(torch.tensor(xte)).argmax(-1).numpy(), yte)
        rng = np.random.default_rng(0)
        q = quantize(s, xtr[rng.choice(len(xtr), 2000, replace=False)])
        t0 = time.perf_counter()
        logits = q(xte)
        dt_us = (time.perf_counter() - t0) / len(xte) * 1e6
        f_q = f1(logits.argmax(-1), yte)
        res[name] = {"params": n_params(s), "f1_fp32": round(f_fp, 4), "f1_int8": round(f_q, 4),
                     "int8_drop_pts": round(100 * (f_fp - f_q), 2), "flash_bytes_int8": q.flash_bytes(),
                     "arena_bytes_int8": q.arena_bytes(d), "host_int8_us_per_inference": round(dt_us, 2),
                     "gate_ram_200KB": q.arena_bytes(d) + q.flash_bytes() < 200_000,
                     "gate_int8_drop_le_2pts": (f_fp - f_q) * 100 <= 2.0}
    res["student_kd"]["gap_to_teacher_pts"] = round(100 * (f_teacher - res["student_kd"]["f1_fp32"]), 2)
    res["not_measured"] = ["ESP32-S3 latency (gate ≤ 50 ms)", "energy/inference (INA219)", "flash writes/day",
                           "TFLM op-compat check"]
    out = ROOT / "reports" / "raw" / "e13"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
