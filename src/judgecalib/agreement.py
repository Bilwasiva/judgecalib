"""Inter-annotator agreement (IAA), rank correlation, and exact paired drift tests."""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Callable, Sequence


def _exact_binomial_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value for H0: theta = p."""
    if n <= 0:
        return 1.0
    probs = [math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i)) for i in range(n + 1)]
    obs = probs[k]
    return min(1.0, sum(pr for pr in probs if pr <= obs + 1e-12))


def cohens_kappa(
    y1: Sequence[Any],
    y2: Sequence[Any],
    weights: str | None = None,
) -> dict[str, float]:
    """Compute Cohen's kappa (unweighted, linear-weighted, or quadratic-weighted).

    Args:
        y1: Ratings from annotator/judge 1.
        y2: Ratings from annotator/judge 2 (same length).
        weights: None (nominal), "linear", or "quadratic" (requires orderable labels).
    """
    if len(y1) != len(y2) or not y1:
        raise ValueError("y1 and y2 must be non-empty sequences of equal length.")
    n = len(y1)
    categories = sorted(set(y1) | set(y2))
    k = len(categories)
    if k == 1:
        return {"kappa": 1.0, "observed_agreement": 1.0, "expected_agreement": 1.0, "n": float(n)}

    idx = {cat: i for i, cat in enumerate(categories)}
    conf = [[0.0] * k for _ in range(k)]
    for a, b in zip(y1, y2):
        conf[idx[a]][idx[b]] += 1.0

    row_m = [sum(conf[i]) / n for i in range(k)]
    col_m = [sum(conf[i][j] for i in range(k)) / n for j in range(k)]

    if weights is None:
        po = sum(conf[i][i] for i in range(k)) / n
        pe = sum(row_m[i] * col_m[i] for i in range(k))
        kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
        return {"kappa": kappa, "observed_agreement": po, "expected_agreement": pe, "n": float(n)}

    if weights not in ("linear", "quadratic"):
        raise ValueError("weights must be None, 'linear', or 'quadratic'.")

    w_obs = 0.0
    w_exp = 0.0
    denom = float(k - 1)
    for i in range(k):
        for j in range(k):
            dist = abs(i - j) / denom
            w = dist if weights == "linear" else dist * dist
            w_obs += w * (conf[i][j] / n)
            w_exp += w * (row_m[i] * col_m[j])
    kappa = 1.0 if w_exp < 1e-12 else 1.0 - (w_obs / w_exp)
    return {
        "kappa": kappa,
        "observed_agreement": 1.0 - w_obs,
        "expected_agreement": 1.0 - w_exp,
        "n": float(n),
    }


def fleiss_kappa(ratings_per_item: Sequence[Sequence[Any]]) -> dict[str, float]:
    """Compute Fleiss' kappa across M>=2 fixed-count raters per item."""
    if not ratings_per_item:
        raise ValueError("ratings_per_item must be non-empty.")
    m = len(ratings_per_item[0])
    if m < 2 or any(len(row) != m for row in ratings_per_item):
        raise ValueError("Each item must have the same number of raters (M >= 2).")
    n = len(ratings_per_item)
    categories = sorted({val for row in ratings_per_item for val in row})
    cat_totals = Counter()
    p_items = []
    for row in ratings_per_item:
        counts = Counter(row)
        for c, v in counts.items():
            cat_totals[c] += v
        num = sum(v * (v - 1) for v in counts.values())
        p_items.append(num / (m * (m - 1)))

    p_bar = sum(p_items) / n
    total_ratings = float(n * m)
    pe = sum((cat_totals[c] / total_ratings) ** 2 for c in categories)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (p_bar - pe) / (1.0 - pe)
    return {"fleiss_kappa": kappa, "p_bar": p_bar, "p_expected": pe, "n_items": float(n), "n_raters": float(m)}


def krippendorff_alpha(
    units: Sequence[Sequence[Any]],
    level: str = "nominal",
) -> float:
    """Compute Krippendorff's alpha supporting missing ratings (None) and nominal/ordinal/interval levels."""
    clean_units = [[v for v in u if v is not None] for u in units]
    clean_units = [u for u in clean_units if len(u) >= 2]
    if not clean_units:
        raise ValueError("Need at least one unit with >= 2 non-None ratings.")

    all_vals = [v for u in clean_units for v in u]
    n_total = len(all_vals)
    categories = sorted(set(all_vals))
    if len(categories) == 1:
        return 1.0

    counts = Counter(all_vals)
    if level == "ordinal":
        # Cumulative frequencies for ordinal distance metric
        cum = {}
        running = 0.0
        for c in categories:
            cum[c] = running + 0.5 * counts[c]
            running += counts[c]

    def delta2(a: Any, b: Any) -> float:
        if a == b:
            return 0.0
        if level == "nominal":
            return 1.0
        if level == "interval":
            return (float(a) - float(b)) ** 2
        if level == "ordinal":
            return (cum[a] - cum[b]) ** 2
        raise ValueError("level must be 'nominal', 'ordinal', or 'interval'.")

    do_num = 0.0
    for u in clean_units:
        mu = len(u)
        pair_sum = 0.0
        for i in range(mu):
            for j in range(mu):
                if i != j:
                    pair_sum += delta2(u[i], u[j])
        do_num += pair_sum / (mu - 1)
    d_o = do_num / n_total

    de_num = 0.0
    for c1 in categories:
        for c2 in categories:
            if c1 != c2:
                de_num += counts[c1] * counts[c2] * delta2(c1, c2)
    d_e = de_num / (n_total * (n_total - 1))
    return 1.0 if d_e < 1e-12 else 1.0 - (d_o / d_e)


def _rank_average_ties(vals: Sequence[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Tie-adjusted Spearman rank correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must have equal length >= 2.")
    rx = _rank_average_ties(x)
    ry = _rank_average_ties(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 1e-15 or vy <= 1e-15:
        return 0.0
    return cov / math.sqrt(vx * vy)


def mcnemar_exact(b: int, c: int) -> dict[str, float]:
    """Exact two-sided McNemar test on discordant paired counts (b: v1 ok/v2 fail, c: v1 fail/v2 ok)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts b and c must be non-negative.")
    n = b + c
    pval = _exact_binomial_two_sided(min(b, c), n, 0.5) if n > 0 else 1.0
    chi2 = ((abs(b - c) - 1.0) ** 2 / n) if n > 0 and abs(b - c) > 1 else 0.0
    return {"b": float(b), "c": float(c), "discordant": float(n), "chi2_cc": chi2, "p_value": pval}


def bootstrap_ci(
    statistic_fn: Callable[[list[Any]], float],
    items: Sequence[Any],
    n_boot: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval for any scalar statistic."""
    if not items:
        raise ValueError("items must be non-empty.")
    rng = random.Random(seed)
    n = len(items)
    point = float(statistic_fn(list(items)))
    samples = []
    for _ in range(n_boot):
        draw = [items[rng.randrange(n)] for _ in range(n)]
        samples.append(float(statistic_fn(draw)))
    samples.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (n_boot - 1))))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1))))
    return {"point": point, "ci_low": samples[lo_idx], "ci_high": samples[hi_idx], "n_boot": float(n_boot)}
