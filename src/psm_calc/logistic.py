"""Logistic regression propensity-score model fitted by Newton-Raphson / IRLS.

The implementation is intentionally plain: a design matrix with an intercept,
Fisher scoring with R's relative-deviance convergence rule, and the observed
information matrix for standard errors.  It reproduces R's
``glm(..., family = binomial)`` to numerical precision.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .numeric import expit, inverse, norm_cdf, solve, z_critical


def _dot(row: Sequence[float], beta: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(row, beta))


def _log_likelihood(y: Sequence[int], p: Sequence[float]) -> float:
    total = 0.0
    for yi, pi in zip(y, p):
        prob = min(max(pi, 1e-300), 1.0 - 1e-16)
        total += yi * math.log(prob) + (1 - yi) * math.log1p(-prob)
    return total


def auc_from_scores(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Tie-aware Mann-Whitney AUC; higher scores mean higher risk of treatment."""
    positives = [s for s, y in zip(scores, labels) if y == 1]
    negatives = [s for s, y in zip(scores, labels) if y == 0]
    if not positives or not negatives:
        raise ValueError("AUC requires at least one treated and one control unit")
    # Average ranks over the pooled sample, which handles ties exactly.
    order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    rank_sum = sum(ranks[i] for i, y in enumerate(labels) if y == 1)
    n1 = len(positives)
    n0 = len(negatives)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def fit_logistic(
    rows: Sequence[Mapping[str, Any]],
    treatment: str,
    covariates: Sequence[str],
    *,
    alpha: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Fit ``P(treatment = 1 | covariates)`` and return coefficients and scores."""
    if not covariates:
        raise ValueError("at least one covariate is required")
    y: list[int] = []
    raw_design: list[list[float]] = []
    for row in rows:
        value = float(row[treatment])
        if value not in (0.0, 1.0):
            raise ValueError(f"treatment column {treatment!r} must be 0/1, got {value!r}")
        y.append(int(value))
        raw_design.append([float(row[name]) for name in covariates])

    n = len(y)
    if n == 0:
        raise ValueError("no complete rows available")
    n_treated = sum(y)
    n_control = n - n_treated
    if n_treated == 0 or n_control == 0:
        raise ValueError("both treatment groups are required")

    p_count = len(covariates)
    means = [sum(row[j] for row in raw_design) / n for j in range(p_count)]
    scales = []
    for j in range(p_count):
        variance = sum((row[j] - means[j]) ** 2 for row in raw_design) / (n - 1)
        scale = math.sqrt(variance)
        if scale <= 0.0:
            raise ValueError(f"covariate {covariates[j]!r} is constant")
        scales.append(scale)
    # Fitting on standardized covariates keeps the information matrix well
    # conditioned; the coefficients and covariance are transformed back below.
    design = [
        [1.0] + [(row[j] - means[j]) / scales[j] for j in range(p_count)]
        for row in raw_design
    ]

    k = len(covariates) + 1
    beta = [0.0] * k
    # R's glm starts binomial IRLS at mu = (y + 0.5) / 2, not at 0.5.
    p = [(yi + 0.5) / 2.0 for yi in y]
    eta = [math.log(pi / (1.0 - pi)) for pi in p]
    deviance_old = -2.0 * _log_likelihood(y, p)
    iterations = 0
    converged = False
    covariance_z = None
    for iterations in range(1, max_iter + 1):
        # Weighted least squares for z = eta + (y - p) / (p(1-p)).
        information = [[0.0] * k for _ in range(k)]
        rhs = [0.0] * k
        for i in range(n):
            w = p[i] * (1.0 - p[i])
            if w <= 0.0:
                continue
            xi = design[i]
            z = eta[i] + (y[i] - p[i]) / w
            for a in range(k):
                rhs[a] += xi[a] * w * z
                wa = xi[a] * w
                for b in range(a, k):
                    information[a][b] += wa * xi[b]
        for a in range(k):
            for b in range(a):
                information[a][b] = information[b][a]
        beta_new = solve(information, rhs)
        eta_new = [_dot(row, beta_new) for row in design]
        p_new = [expit(e) for e in eta_new]
        deviance = -2.0 * _log_likelihood(y, p_new)
        # R's glm convergence rule (epsilon = 1e-8 on relative deviance).  The
        # covariance is taken from the working weights used in this final WLS,
        # matching summary.glm exactly.
        if abs(deviance - deviance_old) / (0.1 + abs(deviance)) < tol:
            covariance_z = inverse(information)
            beta, eta, p = beta_new, eta_new, p_new
            converged = True
            break
        beta, eta, p = beta_new, eta_new, p_new
        deviance_old = deviance
    if not converged or covariance_z is None:
        raise ValueError(
            "IRLS did not converge; check for separation, collinearity or an ill-conditioned design"
        )

    # Transform from z = (x - mean) / scale back to the raw scale.
    beta_raw = [0.0] * k
    beta_raw[0] = beta[0] - sum(beta[j + 1] * means[j] / scales[j] for j in range(p_count))
    for j in range(p_count):
        beta_raw[j + 1] = beta[j + 1] / scales[j]
    jacobian = [[0.0] * k for _ in range(k)]
    jacobian[0][0] = 1.0
    for j in range(p_count):
        jacobian[0][j + 1] = -means[j] / scales[j]
        jacobian[j + 1][j + 1] = 1.0 / scales[j]
    covariance = [[0.0] * k for _ in range(k)]
    for a in range(k):
        for b in range(k):
            covariance[a][b] = sum(
                jacobian[a][u] * covariance_z[u][v] * jacobian[b][v]
                for u in range(k)
                for v in range(k)
            )
    beta = beta_raw
    eta = [_dot([1.0] + row, beta) for row in raw_design]
    p = [expit(e) for e in eta]
    log_likelihood = _log_likelihood(y, p)
    se = [math.sqrt(max(covariance[j][j], 0.0)) for j in range(k)]
    zcrit = z_critical(alpha)

    names = ["(Intercept)"] + list(covariates)
    coefficients: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        b = beta[j]
        s = se[j]
        z = b / s if s > 0.0 else float("inf")
        p_value = 2.0 * (1.0 - norm_cdf(abs(z)))
        coefficients.append(
            {
                "term": name,
                "beta": b,
                "se": s,
                "z": z,
                "p_value": p_value,
                "odds_ratio": math.exp(b),
                "or_ci_lower": math.exp(b - zcrit * s),
                "or_ci_upper": math.exp(b + zcrit * s),
            }
        )

    return {
        "n": n,
        "n_treated": n_treated,
        "n_control": n_control,
        "covariates": list(covariates),
        "coefficients": coefficients,
        "log_likelihood": log_likelihood,
        "aic": -2.0 * log_likelihood + 2.0 * k,
        "c_statistic": auc_from_scores(y, p),
        "converged": converged,
        "iterations": iterations,
        "ps": p,
        "logit_ps": eta,
        "alpha": alpha,
    }
