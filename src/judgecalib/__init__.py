"""JudgeCalib: Statistical Calibration, Bias Diagnostics & Drift Auditing for LLM-as-a-Judge Pipelines.

Zero runtime dependencies (100% Python 3.10–3.13 standard library).
Author: Bilwasiva Basu Mallick (https://bilwasiva.github.io/)
"""

__version__ = "1.0.0"

from .agreement import (
    bootstrap_ci,
    cohens_kappa,
    fleiss_kappa,
    krippendorff_alpha,
    mcnemar_exact,
    spearman_rho,
)
from .bias import (
    audit_position_bias,
    audit_self_preference,
    audit_verbosity_bias,
)
from .calibration import (
    BradleyTerrySolver,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalGate,
    expected_calibration_error,
)
from .drift import (
    jensen_shannon_divergence,
    ks_two_sample,
    population_stability_index,
    run_drift_gate,
)

__all__ = [
    "__version__",
    "cohens_kappa",
    "fleiss_kappa",
    "krippendorff_alpha",
    "spearman_rho",
    "mcnemar_exact",
    "bootstrap_ci",
    "audit_position_bias",
    "audit_verbosity_bias",
    "audit_self_preference",
    "expected_calibration_error",
    "PlattCalibrator",
    "IsotonicCalibrator",
    "BradleyTerrySolver",
    "SplitConformalGate",
    "population_stability_index",
    "ks_two_sample",
    "jensen_shannon_divergence",
    "run_drift_gate",
]
