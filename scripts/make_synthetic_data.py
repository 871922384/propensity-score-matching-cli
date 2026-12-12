"""Generate the 100% synthetic teaching cohort used in data/ and gallery/.

The file is written once and committed; this script exists so the data can be
regenerated deterministically.  It contains no real patient information.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "psm_synthetic_cohort.csv"
SEED = 585
N = 300


def expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def draw(rng: random.Random) -> dict[str, float]:
    age = min(90.0, max(30.0, rng.gauss(64.0, 11.0)))
    biomarker = min(140.0, max(5.0, rng.gauss(45.0, 18.0)))
    hypertension = 1.0 if rng.random() < 0.45 else 0.0
    diabetes = 1.0 if rng.random() < 0.30 else 0.0
    ckd = 1.0 if rng.random() < 0.22 else 0.0

    logit = (
        -1.55
        + 0.055 * (age - 62.0)
        + 0.040 * (biomarker - 45.0)
        + 0.95 * hypertension
        + 0.90 * diabetes
        + 1.00 * ckd
    )
    treatment = 1.0 if rng.random() < expit(logit) else 0.0

    event_logit = (
        -2.15
        - 0.60 * treatment
        + 0.030 * (age - 62.0)
        + 0.022 * (biomarker - 45.0)
        + 0.40 * hypertension
        + 0.50 * diabetes
        + 0.65 * ckd
    )
    event = 1.0 if rng.random() < expit(event_logit) else 0.0

    los = (
        4.0
        + 1.8 * treatment
        + 0.060 * (age - 62.0)
        + 0.032 * (biomarker - 45.0)
        + 0.9 * hypertension
        + 1.1 * diabetes
        + 1.4 * ckd
        + rng.gauss(0.0, 2.0)
    )
    los = max(1.0, los)

    return {
        "age": round(age, 2),
        "biomarker": round(biomarker, 2),
        "hypertension": hypertension,
        "diabetes": diabetes,
        "ckd": ckd,
        "treatment": treatment,
        "outcome_event": event,
        "outcome_los": round(los, 2),
    }


def main() -> None:
    rng = random.Random(SEED)
    header = [
        "subject_id",
        "treatment",
        "age",
        "biomarker",
        "hypertension",
        "diabetes",
        "ckd",
        "outcome_event",
        "outcome_los",
    ]
    rows = []
    for i in range(1, N + 1):
        record = draw(rng)
        record["subject_id"] = f"SYN-PSM-{i:04d}"
        rows.append(record)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as handle:
        handle.write("# synthetic_demo_only\n")
        handle.write("# 100% simulated cohort for propensity-score methodology; no real patients, no PHI.\n")
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    treated = sum(row["treatment"] for row in rows)
    events = sum(row["outcome_event"] for row in rows)
    print(f"wrote {OUT} n={len(rows)} treated={treated:.0f} events={events:.0f}")


if __name__ == "__main__":
    main()
