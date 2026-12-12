"""Render the two README gallery figures from the synthetic cohort."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psm_calc.balance import balance_comparison, balance_table  # noqa: E402
from psm_calc.dataset import load_csv  # noqa: E402
from psm_calc.logistic import fit_logistic  # noqa: E402
from psm_calc.matching import match_cohort  # noqa: E402
from psm_calc.svg_plots import love_plot_svg, ps_mirror_histogram_svg, write_svg  # noqa: E402

COVARIATES = ["age", "biomarker", "hypertension", "diabetes", "ckd"]


def main() -> None:
    header, rows = load_csv(ROOT / "data" / "psm_synthetic_cohort.csv")
    model = fit_logistic(rows, "treatment", COVARIATES)
    result = match_cohort(rows, "treatment", model["ps"], ratio=1)
    before = balance_table(rows, "treatment", COVARIATES)
    matched = [rows[i] for i in result["matched_indices"]]
    after = balance_table(matched, "treatment", COVARIATES)
    comparison = balance_comparison(before, after)

    gallery = ROOT / "gallery"
    gallery.mkdir(exist_ok=True)
    write_svg(
        str(gallery / "love_plot_demo.svg"),
        love_plot_svg(
            comparison,
            title="Covariate balance — Love plot",
            subtitle=f"Synthetic cohort (n=300); 1:1 caliper matching, {result['n_pairs']} pairs",
        ),
    )
    write_svg(
        str(gallery / "ps_mirror_demo.svg"),
        ps_mirror_histogram_svg(
            model["ps"],
            [int(float(r["treatment"])) for r in rows],
            [model["ps"][i] for i in result["matched_indices"]],
            [int(float(rows[i]["treatment"])) for i in result["matched_indices"]],
            title="Propensity score distribution — mirror histogram",
            subtitle=f"Synthetic cohort (n=300); before versus after 1:1 matching ({result['n_pairs']} pairs)",
        ),
    )
    print("wrote gallery/love_plot_demo.svg and gallery/ps_mirror_demo.svg")


if __name__ == "__main__":
    main()
