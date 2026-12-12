# propensity-score-matching-cli

**Zero-dependency Python library and command line tool for clinical propensity-score matching (1:1 / 1:k caliper PSM), inverse-probability-of-treatment weighting (IPTW: ATE / ATT / stabilized / overlap), covariate-balance diagnostics (SMD, variance ratio) and treatment-effect estimation — with publication-quality SVG Love plots and PS mirror histograms rendered from the standard library alone, cross-checked against R `glm`.**

[![CI](https://github.com/871922384/propensity-score-matching-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/propensity-score-matching-cli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)

[English](#english) · [中文](#中文) · [Methods](#methods-and-references) · [8-language guide](#8-language-search-guide) · [CLI](#command-line) · [Python API](#python-api)

> **Scope.** This is a research-methodology toolkit for biostatisticians, clinical epidemiologists, real-world-evidence analysts and AI coding agents. It is **not medical diagnosis**, not a treatment-selection tool, and it collects no patient data. Every bundled dataset is 100% synthetic (`synthetic_demo_only`) and contains no PHI. Results depend on correct model specification, positivity and the absence of unmeasured confounding; the software cannot create those conditions.

---

## English

### What it does

| Area | Implemented |
| --- | --- |
| PS model | Exact logistic regression by Newton–Raphson / IRLS; coefficients, SE, Wald z/p, OR with 95% CI, per-row `ps` and `logit(ps)` |
| Discrimination | Tie-aware Mann–Whitney **c-statistic (AUC)** for the propensity model |
| Matching | 1:1 and 1:k greedy nearest-neighbour matching on `logit(ps)` (default) or `ps`; default caliper `0.2 × SD(logit(ps))`; no replacement by default, optional replacement |
| Weighting | `ATE`, `ATT`, `stabilized_ATE` and **overlap weights** (`1−e` / `e`, Li et al. 2018); optional two-sided weight winsorization; Kish effective sample size |
| Balance | SMD and variance ratio for continuous and binary covariates, before and after matching or weighting; automatic `|SMD| < 0.10` verdict |
| Effects | Binary outcome: risk difference, risk ratio, odds ratio with 95% CIs; continuous outcome: mean difference with 95% CI |
| Figures | Byte-deterministic SVG **Love plot** with the 0.10 dashed threshold and a colour-blind-safe palette; two-panel **PS mirror histogram** (treated up, control down) |
| Reproducibility | No third-party runtime dependencies; every statistic implemented with `math` and `statistics`; live R `glm` cross-check in the test suite |

There are **no third-party runtime dependencies**. Python ≥ 3.10.

### Gallery (rendered by this package from the synthetic cohort)

![Love plot](gallery/love_plot_demo.svg)

![Propensity score mirror histogram](gallery/ps_mirror_demo.svg)

Regenerate both figures with `python3 scripts/render_gallery.py`; the test suite asserts byte-for-byte reproducibility.

### Install

```bash
git clone https://github.com/871922384/propensity-score-matching-cli.git
cd propensity-score-matching-cli
python3 -m pip install -e .
psm-calc --help
```

### Quick start

```bash
COV="age,biomarker,hypertension,diabetes,ckd"

# 1. Fit the propensity model and export ps / logit_ps
psm-calc fit data/psm_synthetic_cohort.csv \
  --treatment treatment --covariates "$COV" --outcome outcome_event \
  --csv-out fitted.csv

# 2. 1:1 caliper matching with balance, effects and both figures
psm-calc match data/psm_synthetic_cohort.csv \
  --treatment treatment --covariates "$COV" --outcome outcome_event \
  --ratio 1 --matched-csv matched.csv \
  --love-svg love.svg --mirror-svg mirror.svg --json

# 3. Overlap weighting with 1% winsorization and a Love plot
psm-calc iptw data/psm_synthetic_cohort.csv \
  --treatment treatment --covariates "$COV" --outcome outcome_event \
  --estimand overlap --trim 0.01 --love-svg love_overlap.svg

# 4. Balance table for a CSV that already has a weight column
psm-calc balance weighted.csv \
  --treatment treatment --covariates "$COV" --weights weight
```

`match` and `iptw` print a balance table and outcome effect; add `--json` for machine-readable output and `--markdown` for a report header. `--ratio 2` gives 1:2 matching; `--replace` enables matching with replacement; `--scale ps` matches on the probability scale.

### Python API

```python
from psm_calc import (
    load_csv, fit_logistic, match_cohort, compute_weights,
    balance_table, balance_comparison, binary_effect,
    love_plot_svg, ps_mirror_histogram_svg,
)

header, rows = load_csv("data/psm_synthetic_cohort.csv")
covariates = ["age", "biomarker", "hypertension", "diabetes", "ckd"]

model = fit_logistic(rows, "treatment", covariates)
print(model["c_statistic"])
print(model["coefficients"][1])          # beta, se, z, p, OR, 95% CI

result = match_cohort(rows, "treatment", model["ps"], ratio=1)
matched = [rows[i] for i in result["matched_indices"]]

before = balance_table(rows, "treatment", covariates)
after = balance_table(matched, "treatment", covariates)
print(before["max_abs_smd"], after["max_abs_smd"], after["all_balanced"])

weights = compute_weights(rows, "treatment", model["ps"], estimand="overlap")
print(weights["summary"]["ess_overall"])
print(binary_effect(matched, "treatment", "outcome_event")["risk_difference"])

svg = love_plot_svg(balance_comparison(before, after))
```

### Methods and references

**Propensity model.** For treatment indicator `A_i ∈ {0,1}` and covariates `X_i` (with intercept),
`logit(e_i) = X_i β`, fitted by Fisher scoring / IRLS:
`β ← β + (XᵀWX)⁻¹ Xᵀ(y − e)`, `W = diag(e_i(1−e_i))`.
Standard errors come from the observed information `(XᵀWX)⁻¹` at convergence. The c-statistic is the
tie-aware Mann–Whitney AUC of `ê_i` against `A_i`.

**Caliper matching.** The default caliper is `0.2 × SD(logit(ê))` (Austin, 2011). Treated units are
visited from the largest propensity score downwards; each takes the nearest available controls within
the caliper, breaking ties by row order. Without replacement, a control is removed after use. A treated
unit that cannot obtain the full ratio is left unmatched. The matched sample contains each treated unit
once and its `k` controls.

**Weights.** With `e_i = ê(X_i)` and `π = P(A=1)`:

| Estimand | Treated weight | Control weight |
| --- | ---: | ---: |
| `ate` | `1/e` | `1/(1−e)` |
| `att` | `1` | `e/(1−e)` |
| `stabilized_ate` | `π/e` | `(1−π)/(1−e)` |
| `overlap` | `1−e` | `e` |

`--trim q` winsorizes each group's weights at its `q` and `1−q` quantiles. The Kish effective sample
size is `(Σw)² / Σw²`, reported overall and by group.

**Balance.** For continuous covariates,
`SMD = (m₁ − m₀) / √((s₁² + s₀²)/2)` and `variance ratio = s₁²/s₀²`.
For binary covariates the denominator is `√((p₁(1−p₁) + p₀(1−p₀))/2)`.
Unweighted variances use the sample (`n−1`) denominator; weighted variances use `Σw(x−m_w)²/Σw`.
The `|SMD| < 0.10` rule is a reporting convention, not a hypothesis test.

**Overlap weights and exact balance.** The logistic score equations give `Σ(A_i − e_i)X_i = 0`.
With overlap weights the weighted group difference in any modelled covariate is
`Σ[A_i(1−e_i) − (1−A_i)e_i]X_i = Σ(A_i − e_i)X_i = 0`, and the same identity with `X = 1` makes the
two weight totals equal. Hence overlap weighting balances every covariate in the model exactly (up to
numerical convergence), which the test suite verifies at `|SMD| < 1e-12`.

**Effects.** For a binary outcome with group risks `p₁, p₀`:
`RD = p₁ − p₀`, `RR = p₁/p₀`, `OR = [p₁/(1−p₁)]/[p₀/(1−p₀)]`.
Confidence intervals use the delta method on the log scale for RR/OR and the normal approximation for RD.
Weighted analyses use Kish effective counts in the variance, a transparent design-effect approximation.
For a continuous outcome, `MD = m₁ − m₀` with `SE = √(s₁²/n₁ᵉᶠᶠ + s₀²/n₀ᵉᶠᶠ)`.

**Primary references**

- Rosenbaum PR, Rubin DB. The central role of the propensity score in observational studies for causal effects. *Biometrika* 1983;70(1):41–55.
- Austin PC. Optimal caliper widths for propensity-score matching when estimating differences in means and differences in proportions in observational studies. *Pharm Stat* 2011;10(2):150–161.
- Austin PC. An introduction to propensity score methods for reducing the effects of confounding in observational studies. *Multivariate Behav Res* 2011;46(3):399–424.
- Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. *JASA* 2018;113(521):390–400.
- Robins JM, Hernán MA, Brumback B. Marginal structural models and causal inference in epidemiology. *Epidemiology* 2000;11(5):550–560.
- Lunceford JK, Davidian M. Stratification and weighting via the propensity score in estimation of causal treatment effects: a comparative study. *Stat Med* 2004;23(19):2937–2960.
- Cole SR, Hernán MA. Constructing inverse probability weights for marginal structural models. *Am J Epidemiol* 2008;168(6):656–664.
- von Elm E, Altman DG, Egger M, et al. The Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement. *Lancet* 2007;370(9596):1453–1457.
- Kish L. *Survey Sampling*. Wiley, 1965.

### Validation against R `glm`

`examples/r_psm_cross_check.R` refits the model with base R `glm(..., family = binomial)`, reproduces
the greedy caliper matching, computes SMDs and weights, and prints 15 significant digits. The test suite
runs it live when `Rscript` is available and otherwise checks the same values analytically. On the
shipped cohort (n = 300; 116 treated):

| Quantity | psm-calc | R 4.6.1 `glm` |
| --- | ---: | ---: |
| β age | 0.032660785698 | 0.032660785698 |
| β biomarker | 0.027903938877 | 0.027903938877 |
| β ckd | 1.242918624840 | 1.242918624840 |
| SE age | 0.012789348052 | 0.012789348052 |
| c-statistic | 0.712799850075 | 0.712799850075 |
| Caliper (logit scale) | 0.178795974120 | 0.178795974120 |
| Matched pairs (1:1) | 93 | 93 |
| SMD ckd before | 0.463675516215 | 0.463675516215 |
| SMD ckd after | 0.079305158572 | 0.079305158572 |
| SMD ckd, overlap weights | 2.1e−16 | 2.1e−16 |
| Kish ESS, ATE | 231.201385830 | 231.201385830 |
| RD unadjusted | 0.036169415292 | 0.036169415292 |
| RD matched | −0.032258064516 | −0.032258064516 |
| RD IPTW (ATE) | −0.027403563847 | −0.027403563847 |
| MD unadjusted (LOS) | 3.124542728636 | 3.124542728636 |
| MD matched (LOS) | 2.115913978495 | 2.115913978495 |

Per-row propensity scores agree to `1.6e−15`; coefficients and standard errors agree to `1e−9` or
better. Run the comparison yourself:

```bash
Rscript examples/r_psm_cross_check.R data/psm_synthetic_cohort.csv /tmp/ps_r.csv
```

### Testing and CI

```bash
python3 -m unittest discover -s tests -v
```

The suite covers the IRLS solution and SEs, per-row propensity scores, c-statistic, 1:1 and 1:2
matching (caliper as a hard constraint, no duplicate controls, post-match `|SMD| < 0.10`), all four
weighting estimands, exact overlap balance, SMD and variance ratio, binary and continuous effects,
SVG well-formedness and byte determinism, all four CLI subcommands, live R comparison, sitemap URL
integrity and the compliance scan. CI runs Python 3.10/3.11/3.12, checks SVG reproducibility, and
builds and installs the wheel.

### Compliance

This repository contains no bibliometric ranking values, no journal-quartile claims, no publisher
endorsement, no access-control workarounds, no individual records and no clinical recommendations.
All examples are synthetic. The software supports research methodology, teaching and reporting; it is
**not medical diagnosis** and must not be used to make individual patient decisions.

### Ecosystem

- R [`MatchIt`](https://cran.r-project.org/package=MatchIt) — reference implementation of matching.
- R [`WeightIt`](https://cran.r-project.org/package=WeightIt) — propensity-score weighting.
- R [`cobalt`](https://cran.r-project.org/package=cobalt) — balance tables and Love plots.
- R [`tableone`](https://cran.r-project.org/package=tableone) — Table 1 with SMD.
- R [`survey`](https://cran.r-project.org/package=survey) — complex-survey variance.
- [STROBE statement](https://www.strobe-statement.org/) — reporting observational studies.
- Jikeyan methods: [propensity-score matching](https://jikeyan.cn/stats/propensity-score-matching/) · [confounding](https://jikeyan.cn/glossary/confounding/) · [STROBE](https://jikeyan.cn/checklists/strobe/)

---

## 中文

### 功能概览

`propensity-score-matching-cli` 是一个**零第三方运行依赖**的临床倾向性评分（PS）工具包，面向回顾性队列研究、真实世界研究（RWE）、数据库二次分析与统计教学。

- **倾向性评分模型**：Newton–Raphson / IRLS 精确 Logistic 回归，输出 `beta`、`SE`、`OR` 及 95% CI、Wald `z/p`、逐样本 `ps` 与 `logit(ps)`，以及 c-statistic（AUC）。
- **卡钳匹配**：1:1 与 1:k 最近邻匹配，默认在 `logit(ps)` 尺度、卡钳 `0.2 × SD(logit(ps))`（Austin 2011），默认无放回，可选有放回。
- **IPTW 与重叠加权**：支持 `ATE`、`ATT`、`stabilized_ATE`、`overlap`（`1−e` / `e`，Li et al. 2018），可选分位数缩尾，报告 Kish 有效样本量。
- **平衡性诊断**：连续与二分类协变量的 SMD、方差比，匹配/加权前后对比，自动判定 `|SMD| < 0.10`。
- **处理效应**：二分类结局的 RD / RR / OR 及 95% CI；连续结局的均数差及 95% CI。
- **出版级矢量图**：零依赖 SVG Love Plot（含 0.10 虚线阈值、色盲友好配色）与 PS 镜像分布直方图（匹配前后双面板），字节级确定性。

### 快速开始

```bash
python3 -m pip install -e .
COV="age,biomarker,hypertension,diabetes,ckd"

psm-calc fit data/psm_synthetic_cohort.csv \
  --treatment treatment --covariates "$COV" --outcome outcome_event --csv-out fitted.csv

psm-calc match data/psm_synthetic_cohort.csv \
  --treatment treatment --covariates "$COV" --outcome outcome_event \
  --ratio 1 --matched-csv matched.csv --love-svg love.svg --mirror-svg mirror.svg

psm-calc iptw data/psm_synthetic_cohort.csv \
  --treatment treatment --covariates "$COV" --outcome outcome_event \
  --estimand overlap --trim 0.01 --love-svg love_overlap.svg

psm-calc balance weighted.csv --treatment treatment --covariates "$COV" --weights weight
```

```python
from psm_calc import load_csv, fit_logistic, match_cohort, compute_weights, balance_table

_, rows = load_csv("data/psm_synthetic_cohort.csv")
model = fit_logistic(rows, "treatment", ["age", "biomarker", "hypertension", "diabetes", "ckd"])
result = match_cohort(rows, "treatment", model["ps"], ratio=1)
weights = compute_weights(rows, "treatment", model["ps"], estimand="overlap")
print(model["c_statistic"], result["n_pairs"], weights["summary"]["ess_overall"])
```

### 数据与合规

`data/` 中仅有一份**完全合成**的教学 CSV（文件头标记 `synthetic_demo_only`），300 例，基线最大 `|SMD| > 0.4`，经 1:1/1:2 匹配与 IPTW 后全部降至 `< 0.10`，重叠加权后 `|SMD| ≈ 0`。数据不含任何真实个体记录或 PHI。本工具仅用于科研方法学、教学与报告支持，**不构成医疗诊断**，也不提供个体化诊疗意见。

### 方法学与文献

公式与完整文献列表见上方 [Methods and references](#methods-and-references)。核心文献：Rosenbaum & Rubin 1983；Austin 2011；Li, Morgan & Zaslavsky 2018；Robins, Hernán & Brumback 2000；STROBE 2007。

---

## 8-language search guide

Real, verified pages on the Jikeyan knowledge base (`jikeyan.cn`). Every URL below is asserted against
the production sitemap by `tests/test_psm_calc.py`.

| Language | STROBE checklist | Confounding | Propensity-score matching | Cohort study |
| --- | --- | --- | --- | --- |
| English | [STROBE](https://jikeyan.cn/en/checklists/strobe/) | [Confounding](https://jikeyan.cn/en/glossary/confounding/) | [PSM](https://jikeyan.cn/en/glossary/propensity-score-matching/) | [Cohort](https://jikeyan.cn/en/glossary/cohort-study/) |
| 简体中文 | [STROBE](https://jikeyan.cn/checklists/strobe/) | [混杂偏倚](https://jikeyan.cn/glossary/confounding/) | [倾向性评分匹配](https://jikeyan.cn/glossary/propensity-score-matching/) | [队列研究](https://jikeyan.cn/glossary/cohort-study/) |
| 日本語 | [STROBE](https://jikeyan.cn/ja/checklists/strobe/) | [交絡](https://jikeyan.cn/ja/glossary/confounding/) | [傾向スコアマッチング](https://jikeyan.cn/ja/glossary/propensity-score-matching/) | [コホート研究](https://jikeyan.cn/ja/glossary/cohort-study/) |
| Español | [STROBE](https://jikeyan.cn/es/checklists/strobe/) | [Confusión](https://jikeyan.cn/es/glossary/confounding/) | [Emparejamiento por puntaje de propensión](https://jikeyan.cn/es/glossary/propensity-score-matching/) | [Estudio de cohorte](https://jikeyan.cn/es/glossary/cohort-study/) |
| Deutsch | [STROBE](https://jikeyan.cn/de/checklists/strobe/) | [Confounding](https://jikeyan.cn/de/glossary/confounding/) | [Propensity-Score-Matching](https://jikeyan.cn/de/glossary/propensity-score-matching/) | [Kohortenstudie](https://jikeyan.cn/de/glossary/cohort-study/) |
| 한국어 | [STROBE](https://jikeyan.cn/ko/checklists/strobe/) | [교란](https://jikeyan.cn/ko/glossary/confounding/) | [성향점수 매칭](https://jikeyan.cn/ko/glossary/propensity-score-matching/) | [코호트 연구](https://jikeyan.cn/ko/glossary/cohort-study/) |
| Français | [STROBE](https://jikeyan.cn/fr/checklists/strobe/) | [Confusion](https://jikeyan.cn/fr/glossary/confounding/) | [Appariement sur score de propension](https://jikeyan.cn/fr/glossary/propensity-score-matching/) | [Étude de cohorte](https://jikeyan.cn/fr/glossary/cohort-study/) |
| Português | [STROBE](https://jikeyan.cn/pt/checklists/strobe/) | [Confusão](https://jikeyan.cn/pt/glossary/confounding/) | [Pareamento por escore de propensão](https://jikeyan.cn/pt/glossary/propensity-score-matching/) | [Estudo de coorte](https://jikeyan.cn/pt/glossary/cohort-study/) |

### Related Jikeyan methods pages

- [Propensity-score matching explained](https://jikeyan.cn/stats/propensity-score-matching/)
- [English: propensity-score matching](https://jikeyan.cn/en/stats/propensity-score-matching/)
- [English: STROBE observational reporting](https://jikeyan.cn/en/stats/strobe-observational-reporting/)
- [SMD, Hedges' g and effect sizes](https://jikeyan.cn/glossary/smd-hedges-g/)
- [Immortal-time bias](https://jikeyan.cn/glossary/immortal-time-bias/)
- [Selection bias](https://jikeyan.cn/glossary/selection-bias/)
- [Pragmatic and observational research](https://jikeyan.cn/journals/pragmatic-and-observational-research/)
- [CONSORT/STROBE reporting phrases](https://jikeyan.cn/phrases/consort-strobe-reporting-statements/)
- [English: CONSORT/STROBE reporting phrases](https://jikeyan.cn/en/phrases/consort-strobe-reporting-statements/)

---

## Repository layout

```
src/psm_calc/       logistic, matching, weighting, balance, effects, svg_plots, cli, numeric, dataset
data/               one synthetic_demo_only cohort (n=300, no PHI)
gallery/            rendered Love plot and mirror histogram used above
examples/           R glm / matching / SMD / IPTW cross-check script
scripts/            deterministic data generator and gallery renderer
tests/              full unittest suite (statistics, CLI, SVG, URLs, compliance)
```

## Command line

```
psm-calc fit CSV [--treatment C] [--covariates a,b,c] [--outcome C] [--csv-out FILE] [--json]
psm-calc match CSV [...] [--ratio K] [--caliper W] [--scale logit|ps] [--replace]
                        [--matched-csv FILE] [--love-svg FILE] [--mirror-svg FILE] [--json|--markdown]
psm-calc iptw CSV [...] [--estimand ate|att|stabilized_ate|overlap] [--trim Q]
                        [--csv-out FILE] [--love-svg FILE] [--json|--markdown]
psm-calc balance CSV [...] [--weights COL] [--matched-col COL] [--json|--markdown]
```

Default column names: treatment `treatment`, `treated`, `exposure`, `group`, `arm`; outcome `outcome`,
`event`, `y`, `endpoint`, `response`. Covariates default to all numeric columns except identifiers,
treatment, outcome and generated columns; pass `--covariates` explicitly for reproducible reports.

## Citation

See [`CITATION.cff`](CITATION.cff). If you use the software, cite the methods it implements
(Rosenbaum & Rubin 1983; Austin 2011; Li et al. 2018) and the repository.

## License

MIT — see [`LICENSE`](LICENSE).
