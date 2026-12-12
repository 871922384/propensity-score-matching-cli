"""Covariate balance diagnostics: standardized mean differences and variance ratios.

SMD for a continuous covariate is
``(mean_t - mean_c) / sqrt((var_t + var_c) / 2)``.
For a binary covariate the denominator uses ``p(1 - p)`` in each group, which is
the conventional form used by the `cobalt` and `tableone` ecosystems.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .numeric import mean, sample_variance, weighted_mean, weighted_variance

SMD_THRESHOLD = 0.10


def is_binary(values: Sequence[float]) -> bool:
    return bool(values) and all(v in (0.0, 1.0) for v in values)


def _moments(
    values: Sequence[float], weights: Sequence[float] | None
) -> tuple[float, float]:
    if weights is None:
        return mean(values), sample_variance(values)
    return weighted_mean(values, weights), weighted_variance(values, weights)


def standardized_mean_difference(
    treated: Sequence[float],
    control: Sequence[float],
    *,
    weights_treated: Sequence[float] | None = None,
    weights_control: Sequence[float] | None = None,
    binary: bool = False,
) -> float | None:
    """Signed SMD (treated minus control).  Returns ``None`` if undefined."""
    if not treated or not control:
        return None
    mt, vt = _moments(treated, weights_treated)
    mc, vc = _moments(control, weights_control)
    if binary:
        denom = math.sqrt((mt * (1.0 - mt) + mc * (1.0 - mc)) / 2.0)
    else:
        denom = math.sqrt((vt + vc) / 2.0)
    if denom <= 0.0:
        return 0.0 if abs(mt - mc) <= 1e-15 else None
    return (mt - mc) / denom


def balance_table(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    covariates: Sequence[str],
    *,
    weights: Sequence[float] | None = None,
    threshold: float = SMD_THRESHOLD,
) -> dict[str, Any]:
    """Compute SMD and variance ratio for every covariate."""
    if weights is not None and len(weights) != len(rows):
        raise ValueError("weights length must match rows")
    treated_idx = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 1]
    control_idx = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 0]
    if not treated_idx or not control_idx:
        raise ValueError("both treatment groups are required for balance")

    table: list[dict[str, Any]] = []
    for name in covariates:
        values = [float(r[name]) for r in rows]
        binary = is_binary(values)
        t_vals = [values[i] for i in treated_idx]
        c_vals = [values[i] for i in control_idx]
        w_t = [weights[i] for i in treated_idx] if weights is not None else None
        w_c = [weights[i] for i in control_idx] if weights is not None else None
        mt, vt = _moments(t_vals, w_t)
        mc, vc = _moments(c_vals, w_c)
        smd = standardized_mean_difference(
            t_vals, c_vals, weights_treated=w_t, weights_control=w_c, binary=binary
        )
        variance_ratio = (vt / vc) if vc > 0.0 else None
        table.append(
            {
                "covariate": name,
                "type": "binary" if binary else "continuous",
                "mean_treated": mt,
                "mean_control": mc,
                "variance_treated": vt,
                "variance_control": vc,
                "smd": smd,
                "abs_smd": abs(smd) if smd is not None else None,
                "variance_ratio": variance_ratio,
                "balanced": smd is not None and abs(smd) < threshold,
            }
        )

    defined = [row["abs_smd"] for row in table if row["abs_smd"] is not None]
    return {
        "threshold": threshold,
        "covariates": list(covariates),
        "rows": table,
        "max_abs_smd": max(defined) if defined else None,
        "all_balanced": all(row["balanced"] for row in table),
        "n_treated": len(treated_idx),
        "n_control": len(control_idx),
    }


def balance_comparison(
    before: dict[str, Any], after: dict[str, Any]
) -> list[dict[str, Any]]:
    """Join two balance tables by covariate name for plotting and reporting."""
    after_by_name = {row["covariate"]: row for row in after["rows"]}
    joined: list[dict[str, Any]] = []
    for row in before["rows"]:
        other = after_by_name.get(row["covariate"], {})
        joined.append(
            {
                "covariate": row["covariate"],
                "type": row["type"],
                "abs_smd_before": row["abs_smd"],
                "abs_smd_after": other.get("abs_smd"),
                "smd_before": row["smd"],
                "smd_after": other.get("smd"),
                "variance_ratio_before": row["variance_ratio"],
                "variance_ratio_after": other.get("variance_ratio"),
            }
        )
    return joined
