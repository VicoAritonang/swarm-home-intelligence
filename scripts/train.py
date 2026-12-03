"""Train a MARL variant with Hydra config. Example::

    python scripts/train.py agent=mappo seed=0
    python scripts/train.py agent=ippo seed=1 budget.total_agent_steps=2000000
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig, OmegaConf

from homeswarm.agents import rbc
from homeswarm.agents.mappo import PPOConfig, train
from homeswarm.eval import metrics, runner
from homeswarm.sim import house_gen

ROOT = Path(__file__).resolve().parents[1]


def make_val_eval(n_houses: int, days: int):
    params, _ = house_gen.batch("val", n_houses, days=days)
    steps = days * 1440
    rbc_kpi = runner.evaluate(lambda k, o: rbc.rbc_ha(jnp, o.obs), params, steps, seed=0)

    def eval_fn(policy):
        kpi = runner.evaluate(policy, params, steps, seed=0)
        hs = metrics.homescore(kpi, rbc_kpi)
        return {"val_homescore_iqm": metrics.iqm(hs["HomeScore"]),
                **{f"val_{k}": float(np.mean(v)) for k, v in kpi.items() if k in metrics.HOMESCORE_KPIS}}

    return eval_fn


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    a = cfg.agent
    pc = PPOConfig(
        variant=a.variant, n_envs=cfg.budget.n_envs, rollout=cfg.budget.rollout,
        total_agent_steps=int(cfg.budget.total_agent_steps), train_days=cfg.budget.train_days, gamma=a.gamma,
        gae_lambda=a.gae_lambda, clip=a.clip, epochs=a.epochs, minibatches=a.minibatches, lr=a.lr,
        ent_start=a.ent_start, ent_end=a.ent_end, vf_coef=a.vf_coef, max_grad_norm=a.max_grad_norm,
        hidden=tuple(a.hidden), seed=cfg.seed, eval_every=cfg.eval.every,
        house_overrides=OmegaConf.to_container(cfg.house_overrides),
    )
    out = ROOT / cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    log_f = (out / "log.jsonl").open("w")

    def log(line: str) -> None:
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(json.dumps({"jax_backend": jax.default_backend(), "devices": str(jax.devices())}))
    train(pc, out, log=log, eval_fn=make_val_eval(cfg.eval.houses, cfg.eval.days))


if __name__ == "__main__":
    main()
