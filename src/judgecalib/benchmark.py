"""Reproducible 6-scenario stress-test benchmark for JudgeCalib."""

from __future__ import annotations

import math
import random
from typing import Any

from .agreement import cohens_kappa, fleiss_kappa, krippendorff_alpha
from .bias import audit_position_bias, audit_self_preference, audit_verbosity_bias
from .calibration import (
    BradleyTerrySolver,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalGate,
    expected_calibration_error,
)
from .drift import run_drift_gate


def run_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Run deterministic 6-scenario JudgeCalib evaluation suite."""
    rng = random.Random(seed)
    n = 300

    # 1. Clean position-invariant judge vs. primacy-biased judge
    gold = [rng.choice(["A", "B"]) for _ in range(n)]
    clean_fwd = [g if rng.random() < 0.90 else ("B" if g == "A" else "A") for g in gold]
    clean_swp = ["B" if w == "A" else "A" for w in clean_fwd]  # invariant under swap
    clean_pos = audit_position_bias(clean_fwd, clean_swp)

    # Biased judge picks slot A 38% extra regardless of true winner
    bias_fwd = ["A" if rng.random() < 0.38 else g for g in gold]
    bias_swp = ["A" if rng.random() < 0.38 else ("B" if g == "A" else "A") for g in gold]
    bias_pos = audit_position_bias(bias_fwd, bias_swp)

    # 2. Verbosity bias (judge errs heavily toward longer answers)
    len_a = [rng.randint(80, 600) for _ in range(n)]
    len_b = [rng.randint(80, 600) for _ in range(n)]
    verb_judge = []
    for la, lb, g in zip(len_a, len_b, gold):
        if rng.random() < 0.72:
            verb_judge.append(g)
        else:
            verb_judge.append("A" if la > lb else "B")
    verb_res = audit_verbosity_bias(len_a, len_b, verb_judge, gold)

    # 3. Self-preference bias
    models = ["Model-X", "Model-Y", "Model-Z"]
    ma_list, mb_list, sp_gold, sp_judge = [], [], [], []
    for _ in range(n):
        a, b = rng.sample(models, 2)
        g = rng.choice(["A", "B"])
        ma_list.append(a)
        mb_list.append(b)
        sp_gold.append(g)
        if (a == "Model-X" or b == "Model-X") and rng.random() < 0.35:
            sp_judge.append("A" if a == "Model-X" else "B")
        else:
            sp_judge.append(g if rng.random() < 0.85 else ("B" if g == "A" else "A"))
    self_res = audit_self_preference(ma_list, mb_list, "Model-X", sp_judge, sp_gold)

    # 4. Overconfident probability calibration (Platt & Isotonic PAVA) + Conformal Coverage
    raw_logits = [rng.gauss(0.0, 1.8) for _ in range(600)]
    true_probs = [1.0 / (1.0 + math.exp(-0.85 * z + 0.3)) for z in raw_logits]
    labels = [1 if rng.random() < p else 0 for p in true_probs]
    # Overconfident distorted judge probabilities (temperature 0.35 + offset)
    overconf = [1.0 / (1.0 + math.exp(-2.8 * z - 0.6)) for z in raw_logits]

    cal_scores, test_scores = overconf[:300], overconf[300:]
    cal_y, test_y = labels[:300], labels[300:]
    raw_ece = expected_calibration_error(test_scores, test_y)

    platt = PlattCalibrator().fit([math.log(max(p, 1e-6) / max(1.0 - p, 1e-6)) for p in cal_scores], cal_y)
    platt_probs = platt.predict([math.log(max(p, 1e-6) / max(1.0 - p, 1e-6)) for p in test_scores])
    platt_ece = expected_calibration_error(platt_probs, test_y)

    iso = IsotonicCalibrator().fit(cal_scores, cal_y)
    iso_probs = iso.predict(test_scores)
    iso_ece = expected_calibration_error(iso_probs, test_y)

    # Split conformal gate (target 90% coverage, alpha=0.10)
    gate = SplitConformalGate(alpha=0.10)
    gate.calibrate(platt_probs[:150], test_y[:150])
    covered = sum(1 for p, y in zip(platt_probs[150:], test_y[150:]) if y in gate.predict_set(p))
    emp_cov = covered / 150.0

    # 5. Bradley-Terry position-swap de-biasing recovery
    true_elo = {"Alpha": 1220.0, "Beta": 1060.0, "Gamma": 940.0, "Delta": 780.0}
    mnames = list(true_elo.keys())
    fwd_matches, swp_matches = [], []
    for _ in range(400):
        a, b = rng.sample(mnames, 2)
        pa = 1.0 / (1.0 + 10.0 ** ((true_elo[b] - true_elo[a]) / 400.0))
        # Biased judge always adds +0.25 probability to slot 1!
        p_fwd = min(0.98, pa + 0.25)
        w_fwd = "A" if rng.random() < p_fwd else "B"
        fwd_matches.append((a, b, w_fwd))
        p_swp = min(0.98, (1.0 - pa) + 0.25)
        w_swp = "A" if rng.random() < p_swp else "B"
        swp_matches.append((b, a, w_swp))
    bt = BradleyTerrySolver()
    debiased = bt.fit(fwd_matches, swp_matches)
    ranked = [m for m, _ in sorted(debiased.items(), key=lambda kv: kv[1]["elo"], reverse=True)]

    # 6. Silent model-update drift gate (stable vs shifted)
    base_scores = [max(0.0, min(1.0, rng.gauss(0.72, 0.12))) for _ in range(250)]
    stable_scores = [max(0.0, min(1.0, rng.gauss(0.72, 0.12))) for _ in range(250)]
    drifted_scores = [max(0.0, min(1.0, rng.gauss(0.56, 0.16))) for _ in range(250)]
    base_bin = [1 if s >= 0.65 else 0 for s in base_scores]
    drifted_bin = [1 if (s - 0.16) >= 0.65 else 0 for s in base_scores]

    drift_clean = run_drift_gate(base_scores, stable_scores)
    drift_caught = run_drift_gate(base_scores, drifted_scores, base_bin, drifted_bin)

    # IAA check
    iaa = cohens_kappa(clean_fwd, gold)
    fk = fleiss_kappa([[rng.choice([1, 2, 3])] * 3 if rng.random() < 0.85 else [1, 2, 3] for _ in range(100)])
    ka = krippendorff_alpha([[1, 1, None, 1], [2, 2, 2, None], [3, 3, 3, 3], [1, 2, 1, 1]], level="ordinal")

    return {
        "iaa_cohens_kappa": round(iaa["kappa"], 4),
        "iaa_fleiss_kappa": round(fk["fleiss_kappa"], 4),
        "iaa_krippendorff_alpha": round(ka, 4),
        "clean_position_bias_detected": bool(clean_pos["bias_detected"]),
        "clean_position_consistency": round(float(clean_pos["consistency_rate"]), 4),
        "biased_position_detected": bool(bias_pos["bias_detected"]),
        "biased_position_flip_rate": round(float(bias_pos["flip_rate"]), 4),
        "verbosity_bias_detected": bool(verb_res["bias_detected"]),
        "verbosity_error_longer_rate": round(float(verb_res["error_longer_win_rate"]), 4),
        "self_preference_detected": bool(self_res["bias_detected"]),
        "self_preference_uplift": round(float(self_res["self_preference_uplift"]), 4),
        "raw_ece": round(raw_ece["ece"], 4),
        "platt_ece": round(platt_ece["ece"], 4),
        "isotonic_ece": round(iso_ece["ece"], 4),
        "ece_reduction_pct": round(100.0 * (1.0 - platt_ece["ece"] / max(raw_ece["ece"], 1e-9)), 2),
        "conformal_target_coverage": 0.90,
        "conformal_empirical_coverage": round(emp_cov, 4),
        "bt_true_order": mnames,
        "bt_recovered_order": ranked,
        "bt_exact_order_recovered": ranked == mnames,
        "drift_clean_status": drift_clean["status"],
        "drift_shifted_status": drift_caught["status"],
        "drift_shifted_psi": round(float(drift_caught["psi"]), 4),
    }
