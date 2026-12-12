"""Treatment-effect estimates for binary and continuous outcomes.

For weighted analyses the variance uses Kish effective sample sizes, which is a
transparent design-effect approximation.  For unweighted (matched) analyses the
effective sizes equal the actual group sizes.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .numeric import (
    kish_ess,
    norm_cdf,
    weighted_mean,
    weighted_variance,
    z_critical,
)


def _ci(estimate: float, se: float, zcrit: float) -> dict[str, Any]:
    return {
        "estimate": estimate,
        "se": se,
        "ci_lower": estimate - zcrit * se,
        "ci_upper": estimate + zcrit * se,
    }


def binary_effect(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    outcome: str,
    *,
    weights: Sequence[float] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Risk difference, risk ratio and odds ratio with 95% CIs."""
    if weights is not None and len(weights) != len(rows):
        raise ValueError("weights length must match rows")
    treated_idx = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 1]
    control_idx = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 0]
    if not treated_idx or not control_idx:
        raise ValueError("both treatment groups are required")

    def group_stats(indices: list[int]) -> tuple[float, float, float, float]:
        values = [float(rows[i][outcome]) for i in indices]
        if any(v not in (0.0, 1.0) for v in values):
            raise ValueError(f"outcome column {outcome!r} must be 0/1 for a binary effect")
        if weights is None:
            n = float(len(values))
            events = sum(values)
            return n, events, events / n, n
        w = [weights[i] for i in indices]
        total = sum(w)
        events = sum(wi * vi for wi, vi in zip(w, values))
        ess = kish_ess(w)
        return total, events, events / total, ess

    n1, events1, p1, ess1 = group_stats(treated_idx)
    n0, events0, p0, ess0 = group_stats(control_idx)
    zcrit = z_critical(alpha)

    a, c = events1, events0
    b, d = n1 - events1, n0 - events0
    corrected = False
    if min(a, b, c, d) <= 0.0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        corrected = True

    rd = p1 - p0
    rd_se = math.sqrt(p1 * (1.0 - p1) / ess1 + p0 * (1.0 - p0) / ess0)

    rr = p1 / p0 if p0 > 0.0 else float("nan")
    if p0 > 0.0 and p1 > 0.0:
        rr_se = math.sqrt(1.0 / a - 1.0 / ess1 + 1.0 / c - 1.0 / ess0)
        rr_ci = _ci(math.log(rr), rr_se, zcrit)
        rr_block = {
            "estimate": rr,
            "se": rr_se,
            "ci_lower": math.exp(rr_ci["ci_lower"]),
            "ci_upper": math.exp(rr_ci["ci_upper"]),
            "p_value": 2.0 * (1.0 - norm_cdf(abs(math.log(rr) / rr_se))),
        }
    else:
        rr_block = {"estimate": None, "se": None, "ci_lower": None, "ci_upper": None, "p_value": None}

    odds = (a * d) / (b * c)
    odds_se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    odds_ci = _ci(math.log(odds), odds_se, zcrit)

    return {
        "outcome_type": "binary",
        "n_treated": len(treated_idx),
        "n_control": len(control_idx),
        "events_treated": events1,
        "events_control": events0,
        "risk_treated": p1,
        "risk_control": p0,
        "effective_n_treated": ess1,
        "effective_n_control": ess0,
        "haldane_correction": corrected,
        "risk_difference": {
            **_ci(rd, rd_se, zcrit),
            "p_value": 2.0 * (1.0 - norm_cdf(abs(rd / rd_se))) if rd_se > 0 else None,
        },
        "risk_ratio": rr_block,
        "odds_ratio": {
            "estimate": odds,
            "se": odds_se,
            "ci_lower": math.exp(odds_ci["ci_lower"]),
            "ci_upper": math.exp(odds_ci["ci_upper"]),
            "p_value": 2.0 * (1.0 - norm_cdf(abs(math.log(odds) / odds_se))),
        },
    }


def continuous_effect(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    outcome: str,
    *,
    weights: Sequence[float] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Weighted or unweighted mean difference with a 95% CI."""
    if weights is not None and len(weights) != len(rows):
        raise ValueError("weights length must match rows")
    treated_idx = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 1]
    control_idx = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 0]
    if not treated_idx or not control_idx:
        raise ValueError("both treatment groups are required")

    def group_stats(indices: list[int]) -> tuple[float, float, float]:
        values = [float(rows[i][outcome]) for i in indices]
        if weights is None:
            n = float(len(values))
            m = sum(values) / n
            var = sum((v - m) ** 2 for v in values) / (n - 1.0) if n > 1 else 0.0
            return m, var, n
        w = [weights[i] for i in indices]
        return weighted_mean(values, w), weighted_variance(values, w), kish_ess(w)

    m1, v1, ess1 = group_stats(treated_idx)
    m0, v0, ess0 = group_stats(control_idx)
    difference = m1 - m0
    se = math.sqrt(v1 / ess1 + v0 / ess0)
    zcrit = z_critical(alpha)
    return {
        "outcome_type": "continuous",
        "n_treated": len(treated_idx),
        "n_control": len(control_idx),
        "effective_n_treated": ess1,
        "effective_n_control": ess0,
        "mean_treated": m1,
        "mean_control": m0,
        "variance_treated": v1,
        "variance_control": v0,
        "mean_difference": {
            **_ci(difference, se, zcrit),
            "p_value": 2.0 * (1.0 - norm_cdf(abs(difference / se))) if se > 0 else None,
        },
    }


def estimate_effect(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    outcome: str,
    *,
    outcome_type: str = "auto",
    weights: Sequence[float] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    if outcome_type == "auto":
        values = [float(r[outcome]) for r in rows]
        outcome_type = "binary" if all(v in (0.0, 1.0) for v in values) else "continuous"
    if outcome_type == "binary":
        return binary_effect(rows, treatment, outcome, weights=weights, alpha=alpha)
    if outcome_type == "continuous":
        return continuous_effect(rows, treatment, outcome, weights=weights, alpha=alpha)
    raise ValueError("outcome_type must be 'auto', 'binary' or 'continuous'")
