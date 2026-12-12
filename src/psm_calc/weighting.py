"""Inverse-probability-of-treatment and overlap weights.

Estimands
---------
``ate``           1/e for treated and 1/(1-e) for controls.
``att``           1 for treated and e/(1-e) for controls.
``stabilized_ate`` P(A=1)/e and P(A=0)/(1-e).
``overlap``       1-e for treated and e for controls (Li, Morgan & Zaslavsky 2018).

Optional two-sided winsorization caps each group's weights at the requested
quantile (for example ``trim = 0.01`` caps at the 1st and 99th percentiles).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .numeric import kish_ess, mean, quantile

ESTIMANDS = ("ate", "att", "stabilized_ate", "overlap")


def compute_weights(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    ps: Sequence[float],
    *,
    estimand: str = "ate",
    trim: float = 0.0,
) -> dict[str, Any]:
    """Return per-row weights, trimming diagnostics and Kish effective sizes."""
    if estimand not in ESTIMANDS:
        raise ValueError(f"estimand must be one of {ESTIMANDS}")
    if not 0.0 <= trim < 0.5:
        raise ValueError("trim must lie in [0, 0.5)")
    if len(ps) != len(rows):
        raise ValueError("ps length must match rows")

    treated = [int(float(r[treatment])) for r in rows]
    prevalence = mean(treated)
    raw: list[float] = []
    for y, p in zip(treated, ps):
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        if estimand == "ate":
            w = 1.0 / p if y == 1 else 1.0 / (1.0 - p)
        elif estimand == "att":
            w = 1.0 if y == 1 else p / (1.0 - p)
        elif estimand == "stabilized_ate":
            w = prevalence / p if y == 1 else (1.0 - prevalence) / (1.0 - p)
        else:  # overlap
            w = (1.0 - p) if y == 1 else p
        raw.append(w)

    weights = list(raw)
    n_winsorized = 0
    lower_cap = upper_cap = None
    if trim > 0.0:
        for group in (1, 0):
            idx = [i for i, y in enumerate(treated) if y == group]
            group_weights = [raw[i] for i in idx]
            lower_cap = quantile(group_weights, trim)
            upper_cap = quantile(group_weights, 1.0 - trim)
            for i in idx:
                if weights[i] < lower_cap:
                    weights[i] = lower_cap
                    n_winsorized += 1
                elif weights[i] > upper_cap:
                    weights[i] = upper_cap
                    n_winsorized += 1

    treated_weights = [w for w, y in zip(weights, treated) if y == 1]
    control_weights = [w for w, y in zip(weights, treated) if y == 0]

    return {
        "estimand": estimand,
        "trim": trim,
        "n_winsorized": n_winsorized,
        "prevalence": prevalence,
        "weights": weights,
        "raw_weights": raw,
        "summary": {
            "n": len(weights),
            "n_treated": len(treated_weights),
            "n_control": len(control_weights),
            "weight_sum": sum(weights),
            "weight_mean": mean(weights),
            "weight_min": min(weights),
            "weight_max": max(weights),
            "ess_overall": kish_ess(weights),
            "ess_treated": kish_ess(treated_weights),
            "ess_control": kish_ess(control_weights),
            "ess_ratio_overall": kish_ess(weights) / len(weights),
            "ess_ratio_treated": kish_ess(treated_weights) / len(treated_weights),
            "ess_ratio_control": kish_ess(control_weights) / len(control_weights),
        },
    }
