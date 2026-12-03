"""Export a trained actor and publish it, ed25519-signed, into the sandbox model registry.

    python scripts/sandbox/publish_policy.py --ckpt reports/raw/train/mappo_s0/checkpoint.npz --version 0.1.0

Creates the learner signing key on first use (deploy/compose/.sandbox/keys/learner.key) and the
trusted public key that peers mount read-only (keys/trusted/learner.pub). Peers refuse models
that are unsigned, signed by an unknown key, or whose artifact hash does not match (docs/02 §7).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from homeswarm.agents.policy_np import export_actor
from homeswarm.runtime.registry import Registry, generate_keypair, load_private

ROOT = Path(__file__).resolve().parents[2]
SB = ROOT / "deploy" / "compose" / ".sandbox"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--model-id", default="M6-room-agent")
    ap.add_argument("--metrics", default=None, help="run_eval summary.json containing this checkpoint and rbc_ha")
    ap.add_argument("--label", default=None, help="policy label inside the summary (default: ckpt dir name)")
    ap.add_argument("--tolerance", type=float, default=0.0, help="gate: HomeScore IQM ≤ 1 + tolerance")
    args = ap.parse_args()
    priv = SB / "keys" / "learner.key"
    pub = SB / "keys" / "trusted" / "learner.pub"
    if not priv.exists():
        pub.parent.mkdir(parents=True, exist_ok=True)
        generate_keypair(priv, pub)
    with tempfile.TemporaryDirectory() as td:
        art = Path(td) / "actor.npz"
        meta = export_actor(ROOT / args.ckpt, art)
        metrics, gate = {}, {"passed": False, "reason": "no evaluation supplied"}
        if args.metrics:
            summ = json.loads(Path(args.metrics).read_text())
            label = args.label or Path(args.ckpt).parent.name
            row = summ["results"][label]
            hs = row["HomeScore"]["iqm"]
            metrics = {"HomeScore_iqm": hs, "ci95": row["HomeScore"]["ci95"], "eval": summ["meta"]}
            # docs/02 §7 gate: score ≥ current model (RBC) − tolerance; otherwise shadow mode only
            gate = {"passed": bool(hs <= 1.0 + args.tolerance), "homescore_iqm": hs, "threshold": 1.0 + args.tolerance,
                    "reference": "rbc_ha"}
        d = Registry(SB / "models").publish(args.model_id, args.version, art, "learner", load_private(priv),
                                            metrics=metrics, extra={"actor": meta, "ckpt": args.ckpt, "gate": gate})
        print("gate:", gate)
    print("published", d)


if __name__ == "__main__":
    main()
