"""Command-line interface for JudgeCalib."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .agreement import cohens_kappa
from .benchmark import run_benchmark
from .bias import audit_position_bias, audit_verbosity_bias
from .calibration import BradleyTerrySolver, IsotonicCalibrator, PlattCalibrator, expected_calibration_error
from .drift import run_drift_gate


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="judgecalib",
        description="JudgeCalib: Statistical calibration, bias diagnostics, and drift CI gates for LLM-as-a-Judge.",
    )
    parser.add_argument("--version", action="version", version=f"judgecalib {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark", help="Run the 6-scenario calibration, bias, and drift benchmark.")
    p_bench.add_argument("--seed", type=int, default=2026)

    p_audit = sub.add_parser("audit", help="Audit a JSON judge evaluation dataset for agreement and biases.")
    p_audit.add_argument("input_json", help="Path to JSON file with forward_winners, swapped_winners, gold_winners, len_a, len_b.")

    p_drift = sub.add_parser("drift-gate", help="Run CI build-blocking judge drift gate (exits 1 if BLOCKED).")
    p_drift.add_argument("input_json", help="Path to JSON file with baseline_scores and current_scores.")
    p_drift.add_argument("--psi-threshold", type=float, default=0.20)
    p_drift.add_argument("--ks-alpha", type=float, default=0.01)

    p_bt = sub.add_parser("bradley-terry", help="Compute de-biased Bradley-Terry & Elo rankings from pairwise JSON matches.")
    p_bt.add_argument("input_json", help="Path to JSON with matches [[model_a, model_b, winner], ...] and optional swapped_matches.")

    args = parser.parse_args(argv)

    if args.cmd == "benchmark":
        res = run_benchmark(seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "audit":
        payload = _load_json(args.input_json)
        out: dict = {}
        if "forward_winners" in payload and "gold_winners" in payload:
            out["cohens_kappa"] = cohens_kappa(payload["forward_winners"], payload["gold_winners"])
        if "forward_winners" in payload and "swapped_winners" in payload:
            out["position_bias"] = audit_position_bias(payload["forward_winners"], payload["swapped_winners"])
        if "len_a" in payload and "len_b" in payload and "forward_winners" in payload:
            out["verbosity_bias"] = audit_verbosity_bias(
                payload["len_a"], payload["len_b"], payload["forward_winners"], payload.get("gold_winners")
            )
        if "probs" in payload and "labels" in payload:
            out["calibration_raw"] = expected_calibration_error(payload["probs"], payload["labels"])
            iso = IsotonicCalibrator().fit(payload["probs"], payload["labels"])
            out["calibration_isotonic"] = expected_calibration_error(iso.predict(payload["probs"]), payload["labels"])
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "drift-gate":
        payload = _load_json(args.input_json)
        res = run_drift_gate(
            payload["baseline_scores"],
            payload["current_scores"],
            payload.get("baseline_binary"),
            payload.get("current_binary"),
            psi_threshold=args.psi_threshold,
            ks_alpha=args.ks_alpha,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 1

    if args.cmd == "bradley-terry":
        payload = _load_json(args.input_json)
        bt = BradleyTerrySolver()
        res = bt.fit(payload["matches"], payload.get("swapped_matches"))
        print(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
