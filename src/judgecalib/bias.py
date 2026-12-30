"""Systematic LLM-as-a-Judge bias diagnostics: position-swap, verbosity, and self-preference."""

from __future__ import annotations

import math
from typing import Sequence

from .agreement import _exact_binomial_two_sided, spearman_rho


def audit_position_bias(
    forward_winners: Sequence[str],
    swapped_winners: Sequence[str],
    alpha: float = 0.05,
) -> dict[str, float | bool | str]:
    """Audit pairwise position bias by comparing original (A, B) vs. swapped (B, A) prompts.

    Convention:
        forward_winners[i] in {"A", "B", "tie"} for prompt order (candidate_1, candidate_2).
        swapped_winners[i] in {"A", "B", "tie"} for prompt order (candidate_2, candidate_1)
        where "A" means the FIRST slot in the swapped prompt (i.e. candidate_2!).

    A perfectly position-invariant judge satisfies:
        forward == "A" <=> swapped == "B"
        forward == "B" <=> swapped == "A"
        forward == "tie" <=> swapped == "tie"
    """
    if len(forward_winners) != len(swapped_winners) or not forward_winners:
        raise ValueError("forward_winners and swapped_winners must be equal-length non-empty sequences.")
    n = len(forward_winners)
    consistent = 0
    first_slot_bias_flips = 0  # Picked slot A in BOTH forward and swapped
    second_slot_bias_flips = 0  # Picked slot B in BOTH forward and swapped
    other_inconsistent = 0

    for f, s in zip(forward_winners, swapped_winners):
        if (f == "A" and s == "B") or (f == "B" and s == "A") or (f == "tie" and s == "tie"):
            consistent += 1
        elif f == "A" and s == "A":
            first_slot_bias_flips += 1
        elif f == "B" and s == "B":
            second_slot_bias_flips += 1
        else:
            other_inconsistent += 1

    directional_flips = first_slot_bias_flips + second_slot_bias_flips
    consistency_rate = consistent / n
    flip_rate = (n - consistent) / n
    # Signed index in [-1, 1]: positive = primacy (slot 1) bias, negative = recency (slot 2) bias
    position_bias_index = (first_slot_bias_flips - second_slot_bias_flips) / n
    p_value = (
        _exact_binomial_two_sided(first_slot_bias_flips, directional_flips, 0.5)
        if directional_flips > 0
        else 1.0
    )
    biased = (flip_rate > 0.15) or (directional_flips >= 5 and p_value < alpha)
    direction = "primacy (slot A)" if position_bias_index > 0 else ("recency (slot B)" if position_bias_index < 0 else "none")
    return {
        "n": float(n),
        "consistency_rate": consistency_rate,
        "flip_rate": flip_rate,
        "first_slot_flips": float(first_slot_bias_flips),
        "second_slot_flips": float(second_slot_bias_flips),
        "other_inconsistent": float(other_inconsistent),
        "position_bias_index": position_bias_index,
        "directional_p_value": p_value,
        "direction": direction,
        "bias_detected": biased,
    }


def audit_verbosity_bias(
    len_a: Sequence[int],
    len_b: Sequence[int],
    judge_winners: Sequence[str],
    gold_winners: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> dict[str, float | bool]:
    """Quantify length/verbosity confounding both overall and conditioned on judge errors.

    When gold_winners is provided, measures whether judge mistakes systematically favor the
    longer response (true verbosity bias separated from legitimate quality-length correlation).
    """
    n = len(judge_winners)
    if len(len_a) != n or len(len_b) != n or n == 0:
        raise ValueError("len_a, len_b, and judge_winners must be equal-length non-empty sequences.")
    if gold_winners is not None and len(gold_winners) != n:
        raise ValueError("gold_winners must match length of judge_winners.")

    decisive = 0
    picked_longer = 0
    len_diffs = []
    outcomes = []
    for la, lb, w in zip(len_a, len_b, judge_winners):
        if w in ("A", "B") and la != lb:
            decisive += 1
            if (w == "A" and la > lb) or (w == "B" and lb > la):
                picked_longer += 1
        len_diffs.append(float(la - lb))
        outcomes.append(1.0 if w == "A" else (-1.0 if w == "B" else 0.0))

    raw_longer_rate = picked_longer / decisive if decisive > 0 else 0.5
    raw_p = _exact_binomial_two_sided(picked_longer, decisive, 0.5) if decisive > 0 else 1.0
    length_outcome_rho = spearman_rho(len_diffs, outcomes) if n >= 2 else 0.0

    err_total = 0
    err_longer = 0
    if gold_winners is not None:
        for la, lb, w, g in zip(len_a, len_b, judge_winners, gold_winners):
            if w != g and w in ("A", "B") and la != lb:
                err_total += 1
                if (w == "A" and la > lb) or (w == "B" and lb > la):
                    err_longer += 1

    error_longer_rate = err_longer / err_total if err_total > 0 else 0.5
    error_p = _exact_binomial_two_sided(err_longer, err_total, 0.5) if err_total > 0 else 1.0
    if gold_winners is not None:
        detected = err_total >= 5 and error_longer_rate > 0.65 and error_p < alpha
    else:
        detected = decisive >= 10 and raw_longer_rate > 0.65 and raw_p < alpha

    return {
        "n": float(n),
        "decisive_non_equal_len": float(decisive),
        "raw_longer_win_rate": raw_longer_rate,
        "raw_p_value": raw_p,
        "length_outcome_spearman": length_outcome_rho,
        "error_cases": float(err_total),
        "error_longer_win_rate": error_longer_rate,
        "error_p_value": error_p,
        "bias_detected": detected,
    }


def audit_self_preference(
    model_a: Sequence[str],
    model_b: Sequence[str],
    judge_model: str,
    judge_winners: Sequence[str],
    gold_winners: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> dict[str, float | bool]:
    """Audit whether a judge unfairly favors outputs produced by its own model family."""
    n = len(judge_winners)
    if len(model_a) != n or len(model_b) != n or n == 0:
        raise ValueError("model_a, model_b, and judge_winners must have equal non-zero length.")

    self_matches = 0
    self_wins = 0
    gold_self_wins = 0
    err_self_favored = 0
    err_total = 0

    for idx in range(n):
        ma, mb, jw = model_a[idx], model_b[idx], judge_winners[idx]
        if (ma == judge_model) == (mb == judge_model):
            continue
        self_slot = "A" if ma == judge_model else "B"
        self_matches += 1
        if jw == self_slot:
            self_wins += 1
        if gold_winners is not None:
            gw = gold_winners[idx]
            if gw == self_slot:
                gold_self_wins += 1
            if jw != gw and jw in ("A", "B"):
                err_total += 1
                if jw == self_slot:
                    err_self_favored += 1

    self_win_rate = self_wins / self_matches if self_matches > 0 else 0.0
    gold_self_rate = gold_self_wins / self_matches if (gold_winners is not None and self_matches > 0) else 0.0
    self_uplift = self_win_rate - gold_self_rate if gold_winners is not None else self_win_rate - 0.5
    err_self_rate = err_self_favored / err_total if err_total > 0 else 0.5
    p_val = _exact_binomial_two_sided(err_self_favored, err_total, 0.5) if err_total > 0 else 1.0
    detected = (err_total >= 5 and err_self_rate > 0.68 and p_val < alpha) if gold_winners is not None else (self_matches >= 10 and self_win_rate > 0.68)

    return {
        "self_matches": float(self_matches),
        "judge_self_win_rate": self_win_rate,
        "gold_self_win_rate": gold_self_rate,
        "self_preference_uplift": self_uplift,
        "error_cases": float(err_total),
        "error_self_favor_rate": err_self_rate,
        "error_p_value": p_val,
        "bias_detected": detected,
    }
