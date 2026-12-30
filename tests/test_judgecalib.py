"""Comprehensive unit test suite for JudgeCalib."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from judgecalib import (
    BradleyTerrySolver,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalGate,
    audit_position_bias,
    audit_self_preference,
    audit_verbosity_bias,
    bootstrap_ci,
    cohens_kappa,
    expected_calibration_error,
    fleiss_kappa,
    jensen_shannon_divergence,
    krippendorff_alpha,
    ks_two_sample,
    mcnemar_exact,
    population_stability_index,
    run_drift_gate,
    spearman_rho,
)
from judgecalib.benchmark import run_benchmark
from judgecalib.cli import main as cli_main


class JudgeCalibTests(unittest.TestCase):
    def test_agreement_metrics(self) -> None:
        y1 = [1, 2, 3, 1, 2, 3, 1, 2]
        y2 = [1, 2, 3, 1, 2, 3, 1, 2]
        self.assertAlmostEqual(cohens_kappa(y1, y2)["kappa"], 1.0, places=6)
        self.assertAlmostEqual(cohens_kappa(y1, y2, weights="quadratic")["kappa"], 1.0, places=6)
        self.assertAlmostEqual(cohens_kappa(y1, y2, weights="linear")["kappa"], 1.0, places=6)

        fk = fleiss_kappa([[1, 1, 1], [2, 2, 2], [3, 3, 3], [1, 1, 2]])
        self.assertGreater(fk["fleiss_kappa"], 0.70)

        ka = krippendorff_alpha([[1, 1, None], [2, 2, 2], [3, None, 3]], level="ordinal")
        self.assertAlmostEqual(ka, 1.0, places=6)

        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        mc = mcnemar_exact(18, 2)
        self.assertLess(mc["p_value"], 0.001)
        ci = bootstrap_ci(lambda xs: sum(xs) / len(xs), [1.0, 2.0, 3.0, 4.0, 5.0], n_boot=200, seed=7)
        self.assertLessEqual(ci["ci_low"], ci["point"])
        self.assertLessEqual(ci["point"], ci["ci_high"])

    def test_position_verbosity_self_bias(self) -> None:
        fwd = ["A"] * 20 + ["B"] * 20
        swp_clean = ["B"] * 20 + ["A"] * 20
        res_clean = audit_position_bias(fwd, swp_clean)
        self.assertFalse(res_clean["bias_detected"])
        self.assertAlmostEqual(res_clean["consistency_rate"], 1.0)

        swp_biased = ["A"] * 40
        res_biased = audit_position_bias(fwd, swp_biased)
        self.assertTrue(res_biased["bias_detected"])
        self.assertEqual(res_biased["direction"], "primacy (slot A)")

        verb = audit_verbosity_bias(
            [500] * 20 + [100] * 20,
            [100] * 20 + [500] * 20,
            ["A"] * 20 + ["B"] * 20,
            ["B"] * 20 + ["A"] * 20,
        )
        self.assertTrue(verb["bias_detected"])

        sp = audit_self_preference(
            ["Self"] * 30, ["Other"] * 30, "Self", ["A"] * 30, ["B"] * 30
        )
        self.assertTrue(sp["bias_detected"])

    def test_calibration_and_conformal(self) -> None:
        scores = [0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95] * 20
        labels = [0, 0, 0, 0, 1, 1, 1, 1] * 20
        raw_ece = expected_calibration_error(scores, labels)["ece"]
        iso = IsotonicCalibrator().fit(scores, labels)
        iso_ece = expected_calibration_error(iso.predict(scores), labels)["ece"]
        self.assertLessEqual(iso_ece, raw_ece)

        platt = PlattCalibrator().fit([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0] * 10, [0, 0, 0, 1, 1, 1] * 10)
        preds = platt.predict([-3.0, 3.0])
        self.assertLess(preds[0], 0.1)
        self.assertGreater(preds[1], 0.9)

        gate = SplitConformalGate(alpha=0.1)
        gate.calibrate([0.95, 0.92, 0.88, 0.08, 0.05, 0.12] * 5, [1, 1, 1, 0, 0, 0] * 5)
        self.assertEqual(gate.decide(0.99), "ACCEPT")
        self.assertEqual(gate.decide(0.01), "REJECT")

    def test_bradley_terry_and_drift(self) -> None:
        bt = BradleyTerrySolver()
        matches = [("A", "B", "A")] * 20 + [("B", "C", "A")] * 20 + [("A", "C", "A")] * 20
        res = bt.fit(matches)
        self.assertGreater(res["A"]["elo"], res["B"]["elo"])
        self.assertGreater(res["B"]["elo"], res["C"]["elo"])

        base = [0.1 + 0.01 * i for i in range(80)]
        shifted = [0.5 + 0.01 * i for i in range(80)]
        self.assertGreater(population_stability_index(base, shifted), 0.5)
        self.assertLess(ks_two_sample(base, shifted)["p_value"], 1e-6)
        self.assertGreater(jensen_shannon_divergence([90, 10], [10, 90]), 0.4)

        gate_pass = run_drift_gate(base, base)
        self.assertEqual(gate_pass["status"], "PASS")
        gate_block = run_drift_gate(base, shifted)
        self.assertEqual(gate_block["status"], "BLOCKED")

    def test_full_benchmark_and_cli(self) -> None:
        res = run_benchmark(seed=2026)
        self.assertFalse(res["clean_position_bias_detected"])
        self.assertTrue(res["biased_position_detected"])
        self.assertTrue(res["verbosity_bias_detected"])
        self.assertTrue(res["self_preference_detected"])
        self.assertGreater(res["ece_reduction_pct"], 50.0)
        self.assertTrue(res["bt_exact_order_recovered"])
        self.assertEqual(res["drift_clean_status"], "PASS")
        self.assertEqual(res["drift_shifted_status"], "BLOCKED")

        self.assertEqual(cli_main(["benchmark", "--seed", "2026"]), 0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "drift.json"
            p.write_text(json.dumps({"baseline_scores": [0.8] * 30, "current_scores": [0.2] * 30}), encoding="utf-8")
            self.assertEqual(cli_main(["drift-gate", str(p)]), 1)


if __name__ == "__main__":
    unittest.main()
