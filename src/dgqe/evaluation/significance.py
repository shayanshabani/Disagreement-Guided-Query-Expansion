"""Significance testing.

* Paired randomization (permutation) test, two-sided (Smucker et al. 2007):
  under H0 the sign of each per-query difference is exchangeable.
* Holm-Bonferroni step-down correction for multiple comparisons (Holm 1979).
"""

from __future__ import annotations

import numpy as np


def paired_randomization_test(a: dict[str, float], b: dict[str, float],
                              n_resamples: int = 10000, seed: int = 13) -> float:
    """Two-sided p-value for mean(a - b) != 0 over the shared queries."""
    qids = sorted(set(a) & set(b))
    diff = np.array([a[q] - b[q] for q in qids], dtype=np.float64)
    if len(diff) == 0 or np.allclose(diff, 0):
        return 1.0
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(diff)))
    perm = np.abs((signs * diff).mean(axis=1))
    # +1 smoothing: the observed assignment is one of the permutations.
    return float((np.sum(perm >= observed - 1e-12) + 1) / (n_resamples + 1))


def holm_correction(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted
