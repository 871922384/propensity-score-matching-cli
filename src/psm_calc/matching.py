"""Nearest-neighbour propensity-score matching with a caliper.

The default caliper is ``0.2 * SD(logit(ps))`` (Austin, 2011).  Matching is
greedy and deterministic: treated units are visited from the largest propensity
score downwards, and each one takes the nearest available controls within the
caliper, breaking ties by original row order.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .numeric import logit, sample_sd


def _score(ps: float, scale: str) -> float:
    clipped = min(max(ps, 1e-12), 1.0 - 1e-12)
    return logit(clipped) if scale == "logit" else clipped


def match_cohort(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    ps: Sequence[float],
    *,
    ratio: int = 1,
    caliper: float | None = None,
    scale: str = "logit",
    replace: bool = False,
) -> dict[str, Any]:
    """Run 1:k greedy caliper matching and return pairs plus the matched sample."""
    if ratio < 1:
        raise ValueError("ratio must be >= 1")
    if scale not in ("logit", "ps"):
        raise ValueError("scale must be 'logit' or 'ps'")
    if len(ps) != len(rows):
        raise ValueError("ps length must match rows")

    scores = [_score(p, scale) for p in ps]
    if caliper is None:
        caliper = 0.2 * sample_sd(scores)
    if caliper <= 0.0:
        raise ValueError("caliper must be positive")

    treated = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 1]
    control = [i for i, r in enumerate(rows) if int(float(r[treatment])) == 0]
    if not treated or not control:
        raise ValueError("both treatment groups are required for matching")

    # Largest propensity first (MatchIt's default m.order = "largest").
    order = sorted(treated, key=lambda i: (-scores[i], i))
    available = set(control)
    pairs: list[dict[str, Any]] = []
    sets: list[dict[str, Any]] = []
    for ti in order:
        candidates = sorted(
            (abs(scores[ti] - scores[ci]), ci)
            for ci in control
            if replace or ci in available
        )
        chosen: list[tuple[float, int]] = []
        for distance, ci in candidates:
            if distance > caliper + 1e-12:
                break
            chosen.append((distance, ci))
            if len(chosen) == ratio:
                break
        if len(chosen) < ratio:
            continue
        set_id = len(sets) + 1
        controls: list[dict[str, Any]] = []
        for distance, ci in chosen:
            pairs.append(
                {
                    "set": set_id,
                    "treated_index": ti,
                    "control_index": ci,
                    "distance": distance,
                    "treated_ps": ps[ti],
                    "control_ps": ps[ci],
                }
            )
            controls.append({"index": ci, "distance": distance})
            if not replace:
                available.discard(ci)
        sets.append({"set": set_id, "treated_index": ti, "controls": controls})

    matched_treated = [entry["treated_index"] for entry in sets]
    matched_control = [c["index"] for entry in sets for c in entry["controls"]]
    matched_indices = matched_treated + matched_control

    return {
        "ratio": ratio,
        "scale": scale,
        "caliper": caliper,
        "replace": replace,
        "n_treated_total": len(treated),
        "n_control_total": len(control),
        "n_treated_matched": len(matched_treated),
        "n_control_matched": len(matched_control),
        "n_control_unique": len(set(matched_control)),
        "n_treated_unmatched": len(treated) - len(matched_treated),
        "n_pairs": len(pairs),
        "pairs": pairs,
        "sets": sets,
        "matched_treated_indices": matched_treated,
        "matched_control_indices": matched_control,
        "matched_indices": matched_indices,
        "max_distance": max((p["distance"] for p in pairs), default=None),
    }


def matched_rows(
    rows: Sequence[Mapping[str, Any]], result: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """Materialize the matched sample (treated once, controls once per pair)."""
    return [rows[i] for i in result["matched_indices"]]
