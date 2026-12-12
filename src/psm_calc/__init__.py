"""propensity-score-matching-cli public API."""

from __future__ import annotations

from .balance import balance_comparison, balance_table, standardized_mean_difference
from .dataset import load_csv, resolve_covariates, resolve_outcome, resolve_treatment
from .effects import binary_effect, continuous_effect, estimate_effect
from .logistic import auc_from_scores, fit_logistic
from .matching import match_cohort, matched_rows
from .svg_plots import love_plot_svg, ps_mirror_histogram_svg
from .weighting import ESTIMANDS, compute_weights

__version__ = "1.0.0"

__all__ = [
    "ESTIMANDS",
    "auc_from_scores",
    "balance_comparison",
    "balance_table",
    "binary_effect",
    "compute_weights",
    "continuous_effect",
    "estimate_effect",
    "fit_logistic",
    "load_csv",
    "love_plot_svg",
    "match_cohort",
    "matched_rows",
    "ps_mirror_histogram_svg",
    "resolve_covariates",
    "resolve_outcome",
    "resolve_treatment",
    "standardized_mean_difference",
    "__version__",
]
