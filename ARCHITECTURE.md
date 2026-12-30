# JudgeCalib Architecture & Statistical Foundations

## 1. Design Principles
- **Zero Runtime Dependencies:** Pure Python 3.10–3.13 standard library guarantees instant installation inside air-gapped CI/CD pipelines, deterministic reproducibility, and zero transitive CVE supply-chain risk.
- **Exact Small-Sample Tests:** Where sample counts are modest (paired McNemar discordances, position-swap flips, error-conditioned verbosity wins), JudgeCalib computes exact two-sided binomial p-values rather than unreliable normal approximations.
- **Separation of Confounders:** Verbosity and self-preference diagnostics condition on *judge disagreements with gold human labels* whenever gold anchors exist, preventing false alarms when higher-quality answers legitimately happen to be longer.

## 2. Module Breakdown
1. `judgecalib.agreement`: Unweighted, linear-weighted, and quadratic-weighted Cohen's $\kappa$, multi-rater Fleiss' $\kappa$, missing-data-tolerant Krippendorff's $\alpha$ (nominal/ordinal/interval), tie-adjusted Spearman $\rho$, exact McNemar test, and percentile bootstrap CIs.
2. `judgecalib.bias`: Pairwise primacy/recency position-swap invariance test, error-conditioned verbosity audit, and model-family self-preference uplift diagnostic.
3. `judgecalib.calibration`: Damped Armijo-line-search Newton–Raphson L2 Platt calibrator, exact Pool-Adjacent-Violators (PAVA) Isotonic calibrator, Minorization–Maximization (MM) Bradley–Terry solver with symmetric weak priors and swap-pair aggregation, and distribution-free Split Conformal abstention (`ACCEPT / REJECT / ABSTAIN_TO_HUMAN`).
4. `judgecalib.drift`: Quantile-binned Population Stability Index (PSI), two-sample Kolmogorov–Smirnov test with Smirnov asymptotic series, base-2 Jensen–Shannon divergence, and CI exit-code gate.

## 3. Recommended Production CI Pattern
1. Maintain a frozen **anchor slice** (200–500 stratified human-labeled examples) evaluated in both `(A, B)` and `(B, A)` prompt orders.
2. Run `judgecalib drift-gate` on every prompt edit, judge-model snapshot bump, or temperature change.
3. Route borderline predictions (`SplitConformalGate.decide(p) == "ABSTAIN_TO_HUMAN"`) to SME annotators, feeding newly resolved examples back into calibration anchors.
