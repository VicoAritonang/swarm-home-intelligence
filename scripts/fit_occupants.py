"""Fit the semi-Markov occupant model from CASAS and blend it into the persona priors (docs/13 §2.3).

Writes data/processed/occupant_params.npz (used automatically by the house generator) and
data/processed/casas_aruba_fit.npz (pure fit + raw durations, used by the KS validation).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from homeswarm.core.constants import ACT, ACTIVITIES, PERSONAS
from homeswarm.data import casas
from homeswarm.sim import occupants

ROOT = Path(__file__).resolve().parents[1]
BLEND = {"office": 0.25, "wfh": 0.5, "student": 0.25, "elderly": 0.7, "family_kid": 0.25}
KEEP_PRIOR_COLS = [ACT["away"], ACT["enter_leave"]]


def main() -> None:
    src = ROOT / "data" / "raw" / "casas" / "aruba.txt"
    _ev, iv = casas.parse(src)
    trans_f, mu_f, sig_f, raw = occupants.fit_semi_markov(iv)
    prior_t, prior_mu, prior_sig = occupants.default_tables()
    trans = prior_t.copy()
    mu, sig = prior_mu.copy(), prior_sig.copy()
    for pi, name in enumerate(PERSONAS):
        w = BLEND[name]
        t = w * trans_f + (1 - w) * prior_t[pi]
        # leaving/arriving schedule is persona-specific: keep prior mass for away/enter_leave columns
        for c in KEEP_PRIOR_COLS:
            t[..., c] = prior_t[pi][..., c]
        np.fill_diagonal(t[0], 0)  # no self transition in any bucket
        for b in range(t.shape[0]):
            np.fill_diagonal(t[b], 0.0)
        trans[pi] = t / t.sum(-1, keepdims=True)
        m = w * mu_f + (1 - w) * prior_mu[pi]
        sgm = w * sig_f + (1 - w) * prior_sig[pi]
        m[:, ACT["away"]] = prior_mu[pi][:, ACT["away"]]
        mu[pi], sig[pi] = m, sgm
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "occupant_params.npz", trans=trans.astype(np.float32), mu=mu.astype(np.float32),
             sigma=sig.astype(np.float32))
    np.savez(out / "casas_aruba_fit.npz", trans=trans_f, mu=mu_f, sigma=sig_f,
             **{f"dur_{ACTIVITIES[a]}": v for a, v in raw.items()})
    summary = {ACTIVITIES[a]: {"n": int(len(v)), "median_min": round(float(np.median(v)), 1)} for a, v in raw.items()}
    (out / "occupant_fit_summary.json").write_text(json.dumps({"source": "CASAS aruba", "intervals": len(iv),
                                                               "blend": BLEND, "durations": summary}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
