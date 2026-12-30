"""Continuous judge drift detection: PSI, Kolmogorov-Smirnov, Jensen-Shannon, and CI release gate."""

from __future__ import annotations

import math
from typing import Sequence

from .agreement import mcnemar_exact


def population_stability_index(
    baseline: Sequence[float],
    current: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) using quantile bin edges from baseline."""
    if len(baseline) < 2 or len(current) < 2:
        raise ValueError("baseline and current must each contain >= 2 values.")
    sb = sorted(float(x) for x in baseline)
    edges = [sb[min(len(sb) - 1, int(i * len(sb) / n_bins))] for i in range(1, n_bins)]
    # Deduplicate edges
    edges = sorted(set(edges))

    def bucketize(xs: Sequence[float]) -> list[float]:
        counts = [0.0] * (len(edges) + 1)
        for v in xs:
            idx = 0
            while idx < len(edges) and float(v) > edges[idx]:
                idx += 1
            counts[idx] += 1.0
        n = float(len(xs))
        return [max(c / n, 1e-6) for c in counts]

    p = bucketize(baseline)
    q = bucketize(current)
    return sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q))


def ks_two_sample(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Two-sample Kolmogorov-Smirnov statistic and Smirnov asymptotic two-sided p-value."""
    if not x or not y:
        raise ValueError("x and y must be non-empty.")
    sx = sorted(float(v) for v in x)
    sy = sorted(float(v) for v in y)
    nx, ny = len(sx), len(sy)
    i = j = 0
    d = 0.0
    while i < nx and j < ny:
        if sx[i] < sy[j]:
            v = sx[i]
            while i < nx and sx[i] <= v:
                i += 1
        elif sy[j] < sx[i]:
            v = sy[j]
            while j < ny and sy[j] <= v:
                j += 1
        else:
            v = sx[i]
            while i < nx and sx[i] <= v:
                i += 1
            while j < ny and sy[j] <= v:
                j += 1
        diff = abs(i / nx - j / ny)
        if diff > d:
            d = diff

    n_eff = math.sqrt((nx * ny) / (nx + ny))
    lam = (n_eff + 0.12 + 0.11 / max(n_eff, 1e-9)) * d
    # Asymptotic Kolmogorov series
    if lam <= 1e-9:
        pval = 1.0
    else:
        total = 0.0
        for k in range(1, 100):
            term = ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
            total += term
            if abs(term) < 1e-12:
                break
        pval = max(0.0, min(1.0, 2.0 * total))
    return {"ks_stat": d, "p_value": pval, "n_x": float(nx), "n_y": float(ny)}


def jensen_shannon_divergence(p_counts: Sequence[float], q_counts: Sequence[float]) -> float:
    """Bounded Jensen-Shannon divergence (base-2, in [0, 1])."""
    if len(p_counts) != len(q_counts) or not p_counts:
        raise ValueError("p_counts and q_counts must be equal-length non-empty sequences.")
    sp = sum(p_counts)
    sq = sum(q_counts)
    if sp <= 0 or sq <= 0:
        raise ValueError("Distribution sums must be positive.")
    p = [x / sp for x in p_counts]
    q = [x / sq for x in q_counts]
    m = [0.5 * (a + b) for a, b in zip(p, q)]

    def kl(u: list[float], v: list[float]) -> float:
        return sum(ui * math.log2(ui / vi) for ui, vi in zip(u, v) if ui > 0 and vi > 0)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def run_drift_gate(
    baseline_scores: Sequence[float],
    current_scores: Sequence[float],
    baseline_binary: Sequence[int] | None = None,
    current_binary: Sequence[int] | None = None,
    psi_threshold: float = 0.20,
    ks_alpha: float = 0.01,
    mcnemar_alpha: float = 0.01,
) -> dict[str, float | str | list[str]]:
    """CI build-blocking drift gate catching silent judge distribution or decision shifts."""
    psi = population_stability_index(baseline_scores, current_scores)
    ks = ks_two_sample(baseline_scores, current_scores)
    mean_shift = (sum(current_scores) / len(current_scores)) - (sum(baseline_scores) / len(baseline_scores))

    violations: list[str] = []
    if psi > psi_threshold:
        violations.append(f"PSI={psi:.4f} exceeds threshold {psi_threshold:.2f}")
    if ks["p_value"] < ks_alpha:
        violations.append(f"KS D={ks['ks_stat']:.4f} significant drift (p={ks['p_value']:.2e} < {ks_alpha})")

    mcnemar_p = 1.0
    if baseline_binary is not None and current_binary is not None:
        if len(baseline_binary) != len(current_binary):
            raise ValueError("Paired binary anchor arrays must have equal length.")
        b = sum(1 for x, y in zip(baseline_binary, current_binary) if x == 1 and y == 0)
        c = sum(1 for x, y in zip(baseline_binary, current_binary) if x == 0 and y == 1)
        mc = mcnemar_exact(b, c)
        mcnemar_p = mc["p_value"]
        if mcnemar_p < mcnemar_alpha:
            violations.append(f"Paired anchor decision shift (b={b}, c={c}, McNemar p={mcnemar_p:.2e})")

    return {
        "status": "BLOCKED" if violations else "PASS",
        "psi": psi,
        "ks_stat": ks["ks_stat"],
        "ks_p_value": ks["p_value"],
        "mean_shift": mean_shift,
        "mcnemar_p_value": mcnemar_p,
        "violations": violations,
    }
