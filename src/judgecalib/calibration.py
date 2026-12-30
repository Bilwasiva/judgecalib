"""Probability calibration (Platt, Isotonic PAVA), Bradley-Terry de-biasing, and conformal abstention."""

from __future__ import annotations

import math
import random
from typing import Sequence


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute ECE, MCE, and Brier score over uniform probability bins."""
    if len(probs) != len(labels) or not probs:
        raise ValueError("probs and labels must be equal-length non-empty sequences.")
    n = len(probs)
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    brier = 0.0
    for p, y in zip(probs, labels):
        pc = max(0.0, min(1.0, float(p)))
        brier += (pc - float(y)) ** 2
        b = min(n_bins - 1, int(pc * n_bins))
        bins[b].append((pc, int(y)))

    ece = 0.0
    mce = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        gap = abs(avg_conf - avg_acc)
        ece += (len(bucket) / n) * gap
        if gap > mce:
            mce = gap

    return {"ece": ece, "mce": mce, "brier": brier / n, "n": float(n)}


class PlattCalibrator:
    """L2-regularized Platt logistic calibrator fitted via Newton-Raphson in pure Python."""

    def __init__(self, l2: float = 1e-3, max_iter: int = 50) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.a = 1.0
        self.b = 0.0

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "PlattCalibrator":
        if len(scores) != len(labels) or not scores:
            raise ValueError("scores and labels must be equal-length non-empty sequences.")
        xs = [float(s) for s in scores]
        ys = [float(y) for y in labels]
        n = float(len(xs))

        def loss(a_v: float, b_v: float) -> float:
            total = 0.5 * self.l2 * (a_v * a_v + b_v * b_v)
            for x, y in zip(xs, ys):
                z = a_v * x + b_v
                # Numerically stable log(1 + exp(z)) - y*z
                if z >= 0.0:
                    total += z + math.log1p(math.exp(-z)) - y * z
                else:
                    total += math.log1p(math.exp(z)) - y * z
            return total

        a, b = 0.0, 0.0
        cur_loss = loss(a, b)
        for _ in range(self.max_iter):
            ga = self.l2 * a
            gb = self.l2 * b
            haa = self.l2
            hab = 0.0
            hbb = self.l2
            for x, y in zip(xs, ys):
                p = _sigmoid(a * x + b)
                diff = p - y
                w = max(1e-9, p * (1.0 - p))
                ga += diff * x
                gb += diff
                haa += w * x * x
                hab += w * x
                hbb += w
            det = haa * hbb - hab * hab
            if abs(det) < 1e-14:
                break
            da = (hbb * ga - hab * gb) / det
            db = (-hab * ga + haa * gb) / det
            # Backtracking line search guarantees monotone NLL decrease
            step = 1.0
            improved = False
            while step >= 1e-6:
                na, nb = a - step * da, b - step * db
                nl = loss(na, nb)
                if nl <= cur_loss + 1e-12:
                    a, b, cur_loss = na, nb, nl
                    improved = True
                    break
                step *= 0.5
            if not improved or (abs(step * da) + abs(step * db)) < 1e-7 * max(1.0, n / 100.0):
                break
        self.a, self.b = a, b
        return self

    def predict(self, scores: Sequence[float]) -> list[float]:
        return [_sigmoid(self.a * float(s) + self.b) for s in scores]


class IsotonicCalibrator:
    """Exact non-parametric monotonic calibration via Pool-Adjacent-Violators Algorithm (PAVA)."""

    def __init__(self) -> None:
        self._thresholds: list[float] = []
        self._values: list[float] = []

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "IsotonicCalibrator":
        if len(scores) != len(labels) or not scores:
            raise ValueError("scores and labels must be equal-length non-empty sequences.")
        pairs = sorted((float(s), float(y)) for s, y in zip(scores, labels))
        # Aggregate identical scores first
        blocks: list[list[float]] = []  # [x_max, sum_y, count]
        for x, y in pairs:
            if blocks and abs(blocks[-1][0] - x) < 1e-12:
                blocks[-1][1] += y
                blocks[-1][2] += 1.0
            else:
                blocks.append([x, y, 1.0])
            # Pool adjacent violators
            while len(blocks) >= 2 and (blocks[-2][1] / blocks[-2][2]) > (blocks[-1][1] / blocks[-1][2]):
                b_last = blocks.pop()
                blocks[-1][0] = b_last[0]
                blocks[-1][1] += b_last[1]
                blocks[-1][2] += b_last[2]

        self._thresholds = [b[0] for b in blocks]
        self._values = [max(0.0, min(1.0, b[1] / b[2])) for b in blocks]
        return self

    def predict(self, scores: Sequence[float]) -> list[float]:
        if not self._thresholds:
            raise RuntimeError("Calibrator must be fitted before calling predict.")
        out = []
        for s in scores:
            x = float(s)
            if x <= self._thresholds[0]:
                out.append(self._values[0])
            elif x >= self._thresholds[-1]:
                out.append(self._values[-1])
            else:
                # Linear interpolation between adjacent monotone blocks
                lo, hi = 0, len(self._thresholds) - 1
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if self._thresholds[mid] <= x:
                        lo = mid
                    else:
                        hi = mid
                t0, t1 = self._thresholds[lo], self._thresholds[hi]
                v0, v1 = self._values[lo], self._values[hi]
                frac = 0.0 if t1 <= t0 else (x - t0) / (t1 - t0)
                out.append(v0 + frac * (v1 - v0))
        return out


class BradleyTerrySolver:
    """De-biased Bradley-Terry & Elo rating estimator via Minorization-Maximization (MM)."""

    def __init__(self, prior_strength: float = 0.25, max_iter: int = 200, tol: float = 1e-8) -> None:
        self.prior_strength = prior_strength
        self.max_iter = max_iter
        self.tol = tol

    def fit(
        self,
        matches: Sequence[tuple[str, str, str]],
        swapped_matches: Sequence[tuple[str, str, str]] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Fit Bradley-Terry strengths & Elo ratings.

        Args:
            matches: list of (model_a, model_b, winner) where winner in {"A", "B", "tie"}.
            swapped_matches: optional reverse-ordered comparisons (model_b, model_a, swapped_winner)
                used to neutralize pairwise position bias by combining bidirectional evidence.
        """
        combined: list[tuple[str, str, float]] = []  # (m1, m2, score_for_m1 in {1.0, 0.5, 0.0})
        for ma, mb, w in matches:
            sc = 1.0 if w == "A" else (0.0 if w == "B" else 0.5)
            combined.append((ma, mb, sc))
        if swapped_matches is not None:
            for m_first, m_second, w in swapped_matches:
                sc = 1.0 if w == "A" else (0.0 if w == "B" else 0.5)
                combined.append((m_first, m_second, sc))

        models = sorted({m for a, b, _ in combined for m in (a, b)})
        if not models:
            raise ValueError("No matches provided.")
        idx = {m: i for i, m in enumerate(models)}
        k = len(models)
        wins = [self.prior_strength] * k
        n_ij = [[0.0] * k for _ in range(k)]
        for a, b, sc in combined:
            ia, ib = idx[a], idx[b]
            if ia == ib:
                continue
            wins[ia] += sc
            wins[ib] += 1.0 - sc
            n_ij[ia][ib] += 1.0
            n_ij[ib][ia] += 1.0

        # Weak symmetric prior against a dummy average opponent prevents divergence on undefeated models
        p = [1.0] * k
        for _ in range(self.max_iter):
            p_new = [0.0] * k
            for i in range(k):
                denom = self.prior_strength * 2.0 / (p[i] + 1.0)
                for j in range(k):
                    if n_ij[i][j] > 0.0:
                        denom += n_ij[i][j] / (p[i] + p[j])
                p_new[i] = wins[i] / max(denom, 1e-12)
            # Normalize geometric mean to 1.0
            geo = math.exp(sum(math.log(max(v, 1e-12)) for v in p_new) / k)
            p_new = [v / geo for v in p_new]
            diff = max(abs(a - b) for a, b in zip(p, p_new))
            p = p_new
            if diff < self.tol:
                break

        result = {}
        for i, m in enumerate(models):
            theta = math.log(max(p[i], 1e-12))
            elo = 1000.0 + (400.0 / math.log(10.0)) * theta
            result[m] = {"strength": p[i], "log_strength": theta, "elo": elo}
        return result


class SplitConformalGate:
    """Distribution-free split conformal prediction gate for calibrated judge abstention."""

    def __init__(self, alpha: float = 0.1) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1).")
        self.alpha = alpha
        self.q_hat: float = 1.0

    def calibrate(self, cal_probs: Sequence[float], cal_labels: Sequence[int]) -> float:
        if len(cal_probs) != len(cal_labels) or not cal_probs:
            raise ValueError("cal_probs and cal_labels must be non-empty equal-length sequences.")
        scores = []
        for p, y in zip(cal_probs, cal_labels):
            pc = max(0.0, min(1.0, float(p)))
            true_prob = pc if int(y) == 1 else (1.0 - pc)
            scores.append(1.0 - true_prob)
        scores.sort()
        n = len(scores)
        rank = min(n, math.ceil((n + 1) * (1.0 - self.alpha)))
        self.q_hat = scores[rank - 1]
        return self.q_hat

    def predict_set(self, prob_positive: float) -> list[int]:
        p = max(0.0, min(1.0, float(prob_positive)))
        pred = []
        if (1.0 - (1.0 - p)) <= self.q_hat + 1e-12:
            pred.append(0)
        if (1.0 - p) <= self.q_hat + 1e-12:
            pred.append(1)
        return pred

    def decide(self, prob_positive: float) -> str:
        s = self.predict_set(prob_positive)
        if s == [1]:
            return "ACCEPT"
        if s == [0]:
            return "REJECT"
        return "ABSTAIN_TO_HUMAN"
