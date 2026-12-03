"""PettingZoo ``ParallelEnv`` wrapper around the JAX environment (docs/04 §4, docs/07 §1).

One house per instance; agents are the house's zones (``room:Z1`` ...). Observations are the
flat Room-Agent vectors, actions ``MultiDiscrete([19] * 6)``, and the shield action mask is in
``infos[agent]["action_mask"]``. Intended for PyTorch libraries (HARL etc.); JAX-native training
uses :class:`HomeSwarmEnv` directly.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from homeswarm.core.constants import MAX_DEV_PER_ZONE, MAX_ZONES, N_ACTIONS, OBS_DIM
from homeswarm.sim import house_gen
from homeswarm.sim.env import HomeSwarmEnv


class HomeSwarmParallelEnv(ParallelEnv):
    metadata = {"name": "homeswarm_v1", "render_modes": []}

    def __init__(self, split: str = "train", house_idx: int = 0, days: int = 1, params=None, meta=None):
        if params is None:
            params, meta = house_gen.generate(split, house_idx, days=days)
        self._p = jax.tree_util.tree_map(jnp.asarray, params)
        self._n = len(meta.zone_ids)
        self.possible_agents = [f"room:{z}" for z in meta.zone_ids]
        self.agents: list[str] = []
        self._env = HomeSwarmEnv()
        self._reset = jax.jit(self._env.reset)
        self._step = jax.jit(self._env.step)
        self._state = None
        self._key = jax.random.PRNGKey(0)
        self._obs_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self._act_space = spaces.MultiDiscrete([N_ACTIONS] * MAX_DEV_PER_ZONE)

    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Space:
        return self._act_space

    def _pack(self, obs) -> tuple[dict, dict]:
        o = np.asarray(obs.obs, np.float32)
        m = np.asarray(obs.mask)
        observations = {a: o[i] for i, a in enumerate(self.agents)}
        infos = {a: {"action_mask": m[i], "global_state": np.asarray(obs.world[i])} for i, a in enumerate(self.agents)}
        return observations, infos

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)
        self._key, k = jax.random.split(self._key)
        obs, self._state = self._reset(k, self._p)
        self.agents = list(self.possible_agents)
        return self._pack(obs)

    def step(self, actions: dict[str, Any]):
        a = np.zeros((MAX_ZONES, MAX_DEV_PER_ZONE), np.int32)
        for i, ag in enumerate(self.agents):
            if ag in actions:
                a[i] = np.asarray(actions[ag], np.int32)
        self._key, k = jax.random.split(self._key)
        obs, self._state, r, done, _info = self._step(k, self._state, jnp.asarray(a), self._p)
        observations, infos = self._pack(obs)
        r = np.asarray(r)
        rewards = {ag: float(r[i]) for i, ag in enumerate(self.agents)}
        trunc = bool(done)
        terminations = {ag: False for ag in self.agents}
        truncations = {ag: trunc for ag in self.agents}
        if trunc:
            self.agents = []
        return observations, rewards, terminations, truncations, infos
