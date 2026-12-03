"""M8 — contextual Bayesian preference model (docs/03 §4, docs/11 M8).

``y = θᵀ φ(x) + ε`` per (occupant/zone, variable), Gaussian prior, closed-form posterior update
on every override. Decision rules for the set-point actually used by the Room Agent:

* ``mean``     — posterior mean (greedy)
* ``thompson`` — sample θ ~ N(μ, Σ) (small, safe exploration; docs/03 §4)
* ``linucb``   — μ(x) + α·σ(x) (optimism towards the energy-saving, warmer side)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def features(hour: float, sleeping: bool, t_out: float, weekend: bool) -> np.ndarray:
    a = 2 * np.pi * hour / 24
    return np.array([1.0, np.sin(a), np.cos(a), float(sleeping), (t_out - 30.0) / 5.0, float(weekend)])


@dataclass
class BayesLinear:
    dim: int = 6
    prior_mean: float = 25.5  # SNI comfort band centre / ecobee-DYD-style prior (docs/11 M8)
    prior_sd: float = 1.0
    noise_sd: float = 0.6
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self) -> None:
        self.mu = np.zeros(self.dim)
        self.mu[0] = self.prior_mean
        self.prec = np.eye(self.dim) / self.prior_sd**2  # Σ⁻¹
        self.prec[0, 0] = 1.0 / self.prior_sd**2
        self.b = self.prec @ self.mu
        self.n = 0

    @property
    def cov(self) -> np.ndarray:
        return np.linalg.inv(self.prec)

    def update(self, phi: np.ndarray, y: float) -> None:
        self.prec = self.prec + np.outer(phi, phi) / self.noise_sd**2
        self.b = self.b + phi * y / self.noise_sd**2
        self.mu = np.linalg.solve(self.prec, self.b)
        self.n += 1

    def predict(self, phi: np.ndarray) -> tuple[float, float]:
        return float(phi @ self.mu), float(np.sqrt(phi @ self.cov @ phi))

    def decide(self, phi: np.ndarray, rule: str, alpha: float = 0.5) -> float:
        if rule == "thompson":
            theta = self.rng.multivariate_normal(self.mu, self.cov)
            return float(phi @ theta)
        m, s = self.predict(phi)
        if rule == "linucb":
            return m + alpha * s
        return m
