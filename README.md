# JudgeCalib

**Statistical Calibration, Bias Diagnostics, Bradley–Terry De-Biasing & Drift CI Gates for LLM-as-a-Judge Pipelines**

[![CI](https://github.com/Bilwasiva/judgecalib/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/judgecalib/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](#installation)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20runtime%20deps-0d827c)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Why JudgeCalib exists:** Production RLHF/DPO pipelines and automated benchmarks routinely rely on uncalibrated LLM judges that flip winners on A/B slot swaps, prefer verbose hallucinations, favor their own model family, and silently drift whenever an API provider updates weights. **JudgeCalib** turns LLM-as-a-Judge into a statistically audited, build-blocking engineering subsystem—in pure Python with **zero third-party runtime dependencies**.

---

## Architecture Overview

```mermaid
flowchart LR
  A["Pairwise & Scalar<br/>Judge Outputs"] --> B["Agreement & IAA<br/>Cohen's κ · Fleiss' κ · Krippendorff α"]
  A --> C["Bias Diagnostics<br/>Position-Swap · Verbosity · Self-Pref"]
  A --> D["Calibration & Ranking<br/>Platt · Isotonic PAVA · Bradley-Terry · Conformal"]
  A --> E["CI Drift Gate<br/>PSI · Two-Sample KS · Exact McNemar"]
  E --> F{"PASS / BLOCKED<br/>Exit Code 0 / 1"}
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the mathematical formulations, estimator derivations, and CI deployment patterns.

---

## Reproducible Benchmark Results (`judgecalib benchmark --seed 2026`)

| Diagnostic Scenario | Metric | Observed Result | Verdict |
| :--- | :--- | :--- | :--- |
| Clean Swap-Invariant Judge | Consistency Rate | `1.0000` (`0%` false alarm) | `CLEAN` |
| Primacy-Biased Judge | Swap Flip Rate | `0.4167` | `BIAS DETECTED` |
| Verbosity-Confounded Judge | Error Longer-Win Rate | `1.0000` | `BIAS DETECTED` |
| Self-Preference Judge | Self-Win Uplift vs. Gold | `+0.1912` | `BIAS DETECTED` |
| Overconfident Judge Calibration | ECE (`Raw → Platt / PAVA`) | `0.1987 → 0.0681` (**−65.74% ECE**) / `0.0864` | `CALIBRATED` |
| Split Conformal Abstention Gate | Empirical vs. Target Coverage | `0.9000` vs. `0.90` target | `GUARANTEED` |
| Swap-De-Biased Bradley–Terry | True Model Ranking Recovery | `Alpha > Beta > Gamma > Delta` | `EXACT RECOVERY` |
| Model-Update Drift CI Gate | Clean vs. Shifted (`PSI`) | `PASS` vs. `BLOCKED` (`PSI = 1.2012`) | `GATED` |

---

## Installation

```bash
pip install git+https://github.com/Bilwasiva/judgecalib.git@v1.0.0
```

Or clone and run locally with zero dependencies:

```bash
git clone https://github.com/Bilwasiva/judgecalib.git
cd judgecalib
pip install -e .
judgecalib benchmark --seed 2026
```

---

## Quick Start (Python API)

```python
from judgecalib import (
    cohens_kappa,
    audit_position_bias,
    audit_verbosity_bias,
    PlattCalibrator,
    IsotonicCalibrator,
    BradleyTerrySolver,
    SplitConformalGate,
    run_drift_gate,
)

# 1. Position-swap & verbosity bias audit
pos = audit_position_bias(forward_winners, swapped_winners)
verb = audit_verbosity_bias(len_a, len_b, forward_winners, gold_winners)

# 2. De-biased Bradley-Terry & Elo rankings combining (A,B) and (B,A) prompts
elo = BradleyTerrySolver().fit(fwd_matches, swapped_matches=swp_matches)

# 3. Non-parametric PAVA calibration + distribution-free split conformal abstention
iso = IsotonicCalibrator().fit(cal_scores, cal_labels)
gate = SplitConformalGate(alpha=0.10)
gate.calibrate(iso.predict(val_scores), val_labels)
action = gate.decide(0.74)  # "ACCEPT", "REJECT", or "ABSTAIN_TO_HUMAN"

# 4. CI build-blocking judge drift gate
report = run_drift_gate(baseline_scores, current_scores, psi_threshold=0.20, ks_alpha=0.01)
assert report["status"] == "PASS", report["violations"]
```

## CLI Commands

- `judgecalib benchmark --seed 2026` — Run the full 6-scenario calibration, bias, Bradley–Terry, and drift suite.
- `judgecalib audit eval_dump.json` — Audit agreement (`κ`), position/verbosity bias, and raw vs. PAVA ECE.
- `judgecalib bradley-terry matches.json` — Solve position-swap de-biased Bradley–Terry strengths & Elo scores.
- `judgecalib drift-gate anchor_scores.json --psi-threshold 0.20` — Build-blocking CI gate (exits `1` on drift).

---

## Part of the Verifiable AI Systems Open-Source Suite

Created by **Bilwasiva Basu Mallick** ([Portfolio](https://bilwasiva.github.io/) · [70+ Systems](https://bilwasiva.github.io/projects/) · [NeurIPS 2026 Research](https://bilwasiva.github.io/research/) · [LinkedIn](https://www.linkedin.com/in/bilwasiva/)):
- [**NumberBank**](https://github.com/Bilwasiva/numberbank) — Six-boundary anti-fabrication LaTeX/scientific compiler (`v4.0.0`)
- [**JudgeCalib**](https://github.com/Bilwasiva/judgecalib) — LLM-as-a-Judge statistical calibration, bias diagnostics & drift CI gates
- [**VerifyMesh**](https://github.com/Bilwasiva/verifymesh) — Deterministic tool contracts, taint tracking & idempotent sagas for AI agents
- [**CausalEval**](https://github.com/Bilwasiva/causaleval) — SRM, CUPED, always-valid mSPRT & IPS/SNIPS/DR counterfactual evaluation
- [**RooflineLLM**](https://github.com/Bilwasiva/roofline-llm) — Hardware-aware LLM roofline, KV-cache, quantization & EAGLE simulator
