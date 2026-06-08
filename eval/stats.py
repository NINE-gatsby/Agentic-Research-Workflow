from __future__ import annotations

import math

import numpy as np


def bootstrap_ci(
    scores: list[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    if not scores:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    values = np.asarray(scores, dtype=float)
    means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(float(np.mean(sample)))

    alpha = (1 - ci) / 2
    low = float(np.quantile(means, alpha))
    high = float(np.quantile(means, 1 - alpha))
    return (round(low, 4), round(high, 4))


def cohens_d(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    pooled_var = ((len(left) - 1) * np.var(left, ddof=1) + (len(right) - 1) * np.var(right, ddof=1)) / (
        len(left) + len(right) - 2
    )
    if pooled_var <= 0 or math.isnan(pooled_var):
        return 0.0
    return round(float((np.mean(left) - np.mean(right)) / math.sqrt(pooled_var)), 4)

