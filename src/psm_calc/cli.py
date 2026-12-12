"""``psm-calc`` command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping, Sequence

from . import __version__
from .balance import balance_comparison, balance_table
from .dataset import (
    _is_number,
    load_csv,
    prepare_rows,
    resolve_covariates,
    resolve_outcome,
    resolve_treatment,
    write_csv,
)
from .effects import estimate_effect
from .logistic import fit_logistic
from .matching import match_cohort
from .svg_plots import love_plot_svg, ps_mirror_histogram_svg, write_svg
from .weighting import ESTIMANDS, compute_weights


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return "NA"
        return f"{value:.{digits}f}"
    return str(value)


def _json(payload: Mapping[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return lines


def _balance_markdown(title: str, table: Mapping[str, Any]) -> str:
    rows = []
    for row in table["rows"]:
        rows.append(
            {
                "Covariate": row["covariate"],
                "Type": row["type"],
                "Treated mean": _fmt(row["mean_treated"]),
                "Control mean": _fmt(row["mean_control"]),
                "SMD": _fmt(row["smd"]),
                "|SMD|": _fmt(row["abs_smd"]),
                "Variance ratio": _fmt(row["variance_ratio"]),
                "Balanced": "yes" if row["balanced"] else "no",
            }
        )
    lines = [f"### {title}", ""]
    lines += _table(rows, list(rows[0]) if rows else ["Covariate"])
    lines += [
        "",
        f"Max |SMD| = {_fmt(table['max_abs_smd'])}; all |SMD| < {table['threshold']:.2f}: "
        f"{'yes' if table['all_balanced'] else 'no'}.",
        "",
    ]
    return "\n".join(lines)


def _effects_markdown(title: str, effect: Mapping[str, Any]) -> str:
    lines = [f"### {title}", ""]
    if effect["outcome_type"] == "binary":
        rows = [
            {
                "Metric": "Risk difference",
                "Estimate": _fmt(effect["risk_difference"]["estimate"]),
                "95% CI": f"{_fmt(effect['risk_difference']['ci_lower'])} to {_fmt(effect['risk_difference']['ci_upper'])}",
                "p": _fmt(effect["risk_difference"]["p_value"]),
            },
            {
                "Metric": "Risk ratio",
                "Estimate": _fmt(effect["risk_ratio"]["estimate"]),
                "95% CI": f"{_fmt(effect['risk_ratio']['ci_lower'])} to {_fmt(effect['risk_ratio']['ci_upper'])}",
                "p": _fmt(effect["risk_ratio"]["p_value"]),
            },
            {
                "Metric": "Odds ratio",
                "Estimate": _fmt(effect["odds_ratio"]["estimate"]),
                "95% CI": f"{_fmt(effect['odds_ratio']['ci_lower'])} to {_fmt(effect['odds_ratio']['ci_upper'])}",
                "p": _fmt(effect["odds_ratio"]["p_value"]),
            },
        ]
        lines += _table(rows, ["Metric", "Estimate", "95% CI", "p"])
        lines += [
            "",
            f"Treated risk {_fmt(effect['risk_treated'])} (n={effect['n_treated']}), "
            f"control risk {_fmt(effect['risk_control'])} (n={effect['n_control']}).",
            "",
        ]
    else:
        diff = effect["mean_difference"]
        rows = [
            {
                "Metric": "Mean difference",
                "Estimate": _fmt(diff["estimate"]),
                "95% CI": f"{_fmt(diff['ci_lower'])} to {_fmt(diff['ci_upper'])}",
                "p": _fmt(diff["p_value"]),
            }
        ]
        lines += _table(rows, ["Metric", "Estimate", "95% CI", "p"])
        lines += [
            "",
            f"Treated mean {_fmt(effect['mean_treated'])} (n={effect['n_treated']}), "
            f"control mean {_fmt(effect['mean_control'])} (n={effect['n_control']}).",
            "",
        ]
    return "\n".join(lines)


def _fit_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    header, raw_rows = load_csv(args.csv)
    treatment = resolve_treatment(raw_rows, header, args.treatment)
    outcome = resolve_outcome(header, args.outcome, required=False)
    covariates = resolve_covariates(
        raw_rows, header, args.covariates, treatment=treatment, outcome=outcome
    )
    required = [treatment] + covariates + ([outcome] if outcome else [])
    rows, dropped = prepare_rows(raw_rows, required)
    if not rows:
        raise ValueError("no complete rows remain after dropping missing values")
    model = fit_logistic(rows, treatment, covariates, alpha=args.alpha)
    return {
        "header": header,
        "rows": rows,
        "dropped": dropped,
        "treatment": treatment,
        "outcome": outcome,
        "covariates": covariates,
        "model": model,
    }


def _balance_payload(table: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "threshold": table["threshold"],
        "max_abs_smd": table["max_abs_smd"],
        "all_balanced": table["all_balanced"],
        "n_treated": table["n_treated"],
        "n_control": table["n_control"],
        "rows": table["rows"],
    }


def _effect_payload(effect: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return dict(effect) if effect is not None else None


def _model_payload(model: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n": model["n"],
        "n_treated": model["n_treated"],
        "n_control": model["n_control"],
        "covariates": model["covariates"],
        "c_statistic": model["c_statistic"],
        "log_likelihood": model["log_likelihood"],
        "aic": model["aic"],
        "iterations": model["iterations"],
        "coefficients": model["coefficients"],
    }


def _write_fitted(path: str, header: Sequence[str], rows: Sequence[Mapping[str, Any]], model: Mapping[str, Any]) -> None:
    out_header = list(header) + ["ps", "logit_ps"]
    out_rows = []
    for row, ps, logit_ps in zip(rows, model["ps"], model["logit_ps"]):
        record = dict(row)
        record["ps"] = f"{ps:.12f}"
        record["logit_ps"] = f"{logit_ps:.12f}"
        out_rows.append(record)
    write_csv(path, out_header, out_rows)


def _write_matched(
    path: str,
    header: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
    result: Mapping[str, Any],
) -> None:
    out_header = list(header) + ["ps", "logit_ps", "matched", "match_set", "match_role", "match_distance"]
    out_rows: list[dict[str, Any]] = []
    for entry in result["sets"]:
        ti = entry["treated_index"]
        record = dict(rows[ti])
        record.update(
            {
                "ps": f"{model['ps'][ti]:.12f}",
                "logit_ps": f"{model['logit_ps'][ti]:.12f}",
                "matched": 1,
                "match_set": entry["set"],
                "match_role": "treated",
                "match_distance": "",
            }
        )
        out_rows.append(record)
        for control in entry["controls"]:
            ci = control["index"]
            record = dict(rows[ci])
            record.update(
                {
                    "ps": f"{model['ps'][ci]:.12f}",
                    "logit_ps": f"{model['logit_ps'][ci]:.12f}",
                    "matched": 1,
                    "match_set": entry["set"],
                    "match_role": "control",
                    "match_distance": f"{control['distance']:.12f}",
                }
            )
            out_rows.append(record)
    write_csv(path, out_header, out_rows)


def cmd_fit(args: argparse.Namespace) -> None:
    context = _fit_pipeline(args)
    model = context["model"]
    payload = {
        "command": "fit",
        "treatment": context["treatment"],
        "outcome": context["outcome"],
        "covariates": context["covariates"],
        "n_dropped": context["dropped"],
        "model": _model_payload(model),
    }
    if args.csv_out:
        _write_fitted(args.csv_out, context["header"], context["rows"], model)
        payload["csv_out"] = args.csv_out
    if args.json:
        _json(payload)
        return
    if args.markdown:
        print("## psm-calc fit report")
        print()
    print(f"Logistic propensity-score model  n={model['n']} "
          f"(treated {model['n_treated']}, control {model['n_control']})")
    print(f"c-statistic (AUC) = {model['c_statistic']:.6f}; "
          f"log-likelihood = {model['log_likelihood']:.4f}; AIC = {model['aic']:.2f}")
    rows = [
        {
            "Term": c["term"],
            "beta": _fmt(c["beta"], 6),
            "SE": _fmt(c["se"], 6),
            "z": _fmt(c["z"], 3),
            "p": _fmt(c["p_value"], 6),
            "OR": _fmt(c["odds_ratio"], 4),
            "95% CI": f"{_fmt(c['or_ci_lower'], 4)} to {_fmt(c['or_ci_upper'], 4)}",
        }
        for c in model["coefficients"]
    ]
    print()
    print("\n".join(_table(rows, ["Term", "beta", "SE", "z", "p", "OR", "95% CI"])))


def cmd_match(args: argparse.Namespace) -> None:
    context = _fit_pipeline(args)
    rows = context["rows"]
    model = context["model"]
    treatment = context["treatment"]
    outcome = context["outcome"]
    result = match_cohort(
        rows,
        treatment,
        model["ps"],
        ratio=args.ratio,
        caliper=args.caliper,
        scale=args.scale,
        replace=args.replace,
    )
    before = balance_table(rows, treatment, context["covariates"])
    matched = [rows[i] for i in result["matched_indices"]]
    after = balance_table(matched, treatment, context["covariates"])
    comparison = balance_comparison(before, after)
    effects_before = estimate_effect(rows, treatment, outcome, outcome_type=args.outcome_type, alpha=args.alpha) if outcome else None
    effects_after = estimate_effect(matched, treatment, outcome, outcome_type=args.outcome_type, alpha=args.alpha) if outcome else None

    if args.love_svg:
        write_svg(
            args.love_svg,
            love_plot_svg(
                comparison,
                title="Covariate balance — Love plot (PSM)",
                subtitle=f"1:{args.ratio} nearest-neighbour matching, caliper {result['caliper']:.4f} on {result['scale']}(PS)",
            ),
        )
    if args.mirror_svg:
        write_svg(
            args.mirror_svg,
            ps_mirror_histogram_svg(
                model["ps"],
                [int(float(r[treatment])) for r in rows],
                [model["ps"][i] for i in result["matched_indices"]],
                [int(float(rows[i][treatment])) for i in result["matched_indices"]],
                title="Propensity score distribution — PSM",
            ),
        )
    if args.matched_csv:
        _write_matched(args.matched_csv, context["header"], rows, model, result)

    payload = {
        "command": "match",
        "treatment": treatment,
        "outcome": outcome,
        "covariates": context["covariates"],
        "n_dropped": context["dropped"],
        "model": _model_payload(model),
        "matching": {k: v for k, v in result.items() if k not in ("pairs", "sets")},
        "balance_before": _balance_payload(before),
        "balance_after": _balance_payload(after),
        "balance_comparison": comparison,
        "effects_before": _effect_payload(effects_before),
        "effects_after": _effect_payload(effects_after),
        "outputs": {
            "matched_csv": args.matched_csv,
            "love_svg": args.love_svg,
            "mirror_svg": args.mirror_svg,
        },
    }
    if args.json:
        _json(payload)
        return
    if args.markdown:
        print("## psm-calc match report")
        print()
    print(f"1:{args.ratio} nearest-neighbour matching on {result['scale']}(PS)")
    print(f"Caliper = {result['caliper']:.6f}; replacement = {result['replace']}")
    print(
        f"Treated matched {result['n_treated_matched']}/{result['n_treated_total']}; "
        f"controls used {result['n_control_matched']} (unique {result['n_control_unique']}); "
        f"sets = {len(result['sets'])}"
    )
    print()
    print(_balance_markdown("Balance before matching", before))
    print(_balance_markdown("Balance after matching", after))
    if effects_before and effects_after:
        print(_effects_markdown("Outcome before matching", effects_before))
        print(_effects_markdown("Outcome after matching", effects_after))


def cmd_iptw(args: argparse.Namespace) -> None:
    context = _fit_pipeline(args)
    rows = context["rows"]
    model = context["model"]
    treatment = context["treatment"]
    outcome = context["outcome"]
    weighting = compute_weights(
        rows, treatment, model["ps"], estimand=args.estimand, trim=args.trim
    )
    before = balance_table(rows, treatment, context["covariates"])
    after = balance_table(rows, treatment, context["covariates"], weights=weighting["weights"])
    comparison = balance_comparison(before, after)
    effects_before = estimate_effect(rows, treatment, outcome, outcome_type=args.outcome_type, alpha=args.alpha) if outcome else None
    effects_after = estimate_effect(
        rows, treatment, outcome, outcome_type=args.outcome_type, weights=weighting["weights"], alpha=args.alpha
    ) if outcome else None

    if args.love_svg:
        write_svg(
            args.love_svg,
            love_plot_svg(
                comparison,
                title=f"Covariate balance — Love plot ({args.estimand})",
                subtitle=f"Inverse-probability / overlap weights, estimand {args.estimand}"
                + (f", winsorized at {args.trim:.3f}" if args.trim else ""),
            ),
        )
    if args.csv_out:
        out_header = list(context["header"]) + ["ps", "logit_ps", "weight"]
        out_rows = []
        for row, ps, logit_ps, weight in zip(rows, model["ps"], model["logit_ps"], weighting["weights"]):
            record = dict(row)
            record["ps"] = f"{ps:.12f}"
            record["logit_ps"] = f"{logit_ps:.12f}"
            record["weight"] = f"{weight:.12f}"
            out_rows.append(record)
        write_csv(args.csv_out, out_header, out_rows)

    payload = {
        "command": "iptw",
        "treatment": treatment,
        "outcome": outcome,
        "covariates": context["covariates"],
        "n_dropped": context["dropped"],
        "model": _model_payload(model),
        "weighting": {k: v for k, v in weighting.items() if k not in ("weights", "raw_weights")},
        "balance_before": _balance_payload(before),
        "balance_after": _balance_payload(after),
        "balance_comparison": comparison,
        "effects_before": _effect_payload(effects_before),
        "effects_after": _effect_payload(effects_after),
        "outputs": {"csv_out": args.csv_out, "love_svg": args.love_svg},
    }
    if args.json:
        _json(payload)
        return
    if args.markdown:
        print("## psm-calc iptw report")
        print()
    summary = weighting["summary"]
    print(f"Estimand = {args.estimand}; trim = {args.trim}; winsorized = {weighting['n_winsorized']}")
    print(
        f"Kish ESS overall {summary['ess_overall']:.2f}/{summary['n']} "
        f"({summary['ess_ratio_overall']:.3f}); treated {summary['ess_treated']:.2f}/"
        f"{summary['n_treated']}; control {summary['ess_control']:.2f}/{summary['n_control']}"
    )
    print(f"Weight range {summary['weight_min']:.4f} to {summary['weight_max']:.4f}")
    print()
    print(_balance_markdown("Balance before weighting", before))
    print(_balance_markdown("Balance after weighting", after))
    if effects_before and effects_after:
        print(_effects_markdown("Outcome before weighting", effects_before))
        print(_effects_markdown("Outcome after weighting", effects_after))


def cmd_balance(args: argparse.Namespace) -> None:
    header, raw_rows = load_csv(args.csv)
    treatment = resolve_treatment(raw_rows, header, args.treatment)
    outcome = resolve_outcome(header, args.outcome, required=False)
    covariates = resolve_covariates(
        raw_rows, header, args.covariates, treatment=treatment, outcome=outcome
    )
    rows = raw_rows
    if args.matched_col:
        if args.matched_col not in header:
            raise ValueError(f"matched indicator column {args.matched_col!r} not found")
        rows = [r for r in rows if float(r[args.matched_col]) == 1.0]
    weights = None
    if args.weights:
        if args.weights not in header:
            raise ValueError(f"weight column {args.weights!r} not found")
        weights = [float(r[args.weights]) for r in rows]
    required = [treatment] + covariates + ([outcome] if outcome else [])
    indexed = list(enumerate(rows))
    kept = [
        (i, row)
        for i, row in indexed
        if all(_is_number(row.get(name, "")) for name in required)
    ]
    rows = [row for _, row in kept]
    if weights is not None:
        weights = [weights[i] for i, _ in kept]
    dropped = len(indexed) - len(kept)
    table = balance_table(rows, treatment, covariates, weights=weights)
    payload = {
        "command": "balance",
        "treatment": treatment,
        "covariates": covariates,
        "n_dropped": dropped,
        "weighted": weights is not None,
        "matched_subset": bool(args.matched_col),
        "table": _balance_payload(table),
    }
    if args.json:
        _json(payload)
        return
    if args.markdown:
        print("## psm-calc balance report")
        print()
    print(f"n = {len(rows)} (treated {table['n_treated']}, control {table['n_control']}); "
          f"weighted = {weights is not None}; matched subset = {bool(args.matched_col)}")
    print()
    print(_balance_markdown("Covariate balance", table))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psm-calc",
        description="Zero-dependency propensity score matching, IPTW and balance diagnostics.",
    )
    parser.add_argument("--version", action="version", version=f"psm-calc {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("csv", help="input CSV file")
        sub.add_argument("--treatment", help="binary treatment column (0/1)")
        sub.add_argument("--covariates", help="comma-separated covariate columns")
        sub.add_argument("--outcome", help="outcome column")
        sub.add_argument(
            "--outcome-type",
            choices=("auto", "binary", "continuous"),
            default="auto",
            help="outcome type (default: auto)",
        )
        sub.add_argument("--alpha", type=float, default=0.05, help="type-I error for CIs (default 0.05)")
        sub.add_argument("--json", action="store_true", help="emit machine-readable JSON")
        sub.add_argument("--markdown", action="store_true", help="also print Markdown tables")

    fit = subparsers.add_parser("fit", help="fit the logistic propensity-score model")
    common(fit)
    fit.add_argument("--csv-out", help="write the input rows with ps and logit_ps columns")
    fit.set_defaults(func=cmd_fit)

    match = subparsers.add_parser("match", help="1:1 or 1:k caliper nearest-neighbour matching")
    common(match)
    match.add_argument("--ratio", type=int, default=1, help="controls per treated unit (default 1)")
    match.add_argument("--caliper", type=float, default=None, help="caliper width (default 0.2 * SD(logit(ps)))")
    match.add_argument("--scale", choices=("logit", "ps"), default="logit", help="matching scale (default logit)")
    match.add_argument("--replace", action="store_true", help="match with replacement")
    match.add_argument("--matched-csv", help="write the matched dataset")
    match.add_argument("--love-svg", help="write the Love plot SVG")
    match.add_argument("--mirror-svg", help="write the PS mirror histogram SVG")
    match.set_defaults(func=cmd_match)

    iptw = subparsers.add_parser("iptw", help="IPTW / overlap weights and weighted balance")
    common(iptw)
    iptw.add_argument("--estimand", choices=ESTIMANDS, default="ate", help="target estimand (default ate)")
    iptw.add_argument("--trim", type=float, default=0.0, help="two-sided weight winsorization quantile, e.g. 0.01")
    iptw.add_argument("--csv-out", help="write rows with ps, logit_ps and weight")
    iptw.add_argument("--love-svg", help="write the Love plot SVG")
    iptw.set_defaults(func=cmd_iptw)

    balance = subparsers.add_parser("balance", help="SMD and variance-ratio table for a prepared CSV")
    common(balance)
    balance.add_argument("--weights", help="weight column to apply")
    balance.add_argument("--matched-col", help="0/1 column; keep rows equal to 1")
    balance.set_defaults(func=cmd_balance)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        print(f"psm-calc: error: {exc}", file=sys.stderr)
        return 2
    return 0
