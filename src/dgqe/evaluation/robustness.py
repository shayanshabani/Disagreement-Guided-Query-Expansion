"""Robustness of a system relative to a baseline, per query.

Robustness Index (Sakai et al. 2005; Collins-Thompson 2009):
    RI = (#improved - #hurt) / #queries   in [-1, 1].
Query expansion is risky, so RI and the win/tie/loss counts are reported
next to mean effectiveness.
"""

from __future__ import annotations


def win_tie_loss(system: dict[str, float], baseline: dict[str, float],
                 eps: float = 1e-9) -> tuple[int, int, int]:
    w = t = l = 0
    for q, b in baseline.items():
        d = system.get(q, 0.0) - b
        if d > eps:
            w += 1
        elif d < -eps:
            l += 1
        else:
            t += 1
    return w, t, l


def robustness_index(system: dict[str, float], baseline: dict[str, float]) -> float:
    w, _, l = win_tie_loss(system, baseline)
    return (w - l) / len(baseline) if baseline else 0.0
