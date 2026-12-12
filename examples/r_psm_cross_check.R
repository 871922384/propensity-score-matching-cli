#!/usr/bin/env Rscript
# Cross-check for propensity-score-matching-cli.
#
#   Rscript examples/r_psm_cross_check.R data/psm_synthetic_cohort.csv [ps_out.csv]
#
# Reproduces the Python pipeline with base R only:
#   * glm(treatment ~ covariates, family = binomial) coefficients and SEs
#   * fitted propensity scores, logit(PS) and the Mann-Whitney c-statistic
#   * 1:1 greedy caliper matching on logit(PS), caliper = 0.2 * sd(logit(PS))
#   * SMD before and after matching
#   * ATE / ATT / stabilized / overlap weights, weighted SMD and Kish ESS
#   * unadjusted, matched and IPTW risk differences / mean differences
#
# Values are printed as `key<TAB>value` with 15 significant digits.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("usage: Rscript examples/r_psm_cross_check.R <csv> [ps_out.csv]")
}
path <- args[1]
ps_out <- if (length(args) >= 2) args[2] else NA_character_

d <- read.csv(path, comment.char = "#", check.names = FALSE)
covariates <- c("age", "biomarker", "hypertension", "diabetes", "ckd")
form <- as.formula(paste("treatment ~", paste(covariates, collapse = " + ")))
fit <- glm(form, data = d, family = binomial())
beta <- coef(fit)
se <- summary(fit)$coefficients[, "Std. Error"]
ps <- as.numeric(fitted(fit))
lp <- as.numeric(predict(fit, type = "link"))
y <- d$treatment

auc <- function(score, label) {
  r <- rank(score)
  n1 <- sum(label == 1)
  n0 <- sum(label == 0)
  (sum(r[label == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

smd <- function(x, t, w = NULL) {
  if (is.null(w)) {
    m1 <- mean(x[t == 1]); m0 <- mean(x[t == 0])
    v1 <- var(x[t == 1]); v0 <- var(x[t == 0])
  } else {
    m1 <- weighted.mean(x[t == 1], w[t == 1])
    m0 <- weighted.mean(x[t == 0], w[t == 0])
    v1 <- sum(w[t == 1] * (x[t == 1] - m1)^2) / sum(w[t == 1])
    v0 <- sum(w[t == 0] * (x[t == 0] - m0)^2) / sum(w[t == 0])
  }
  if (all(x %in% c(0, 1))) {
    den <- sqrt((m1 * (1 - m1) + m0 * (1 - m0)) / 2)
  } else {
    den <- sqrt((v1 + v0) / 2)
  }
  (m1 - m0) / den
}

ess <- function(w) sum(w)^2 / sum(w^2)

match_once <- function(t, score, ratio = 1) {
  x <- qlogis(score)
  caliper <- 0.2 * sd(x)
  treated <- which(t == 1)
  control <- which(t == 0)
  available <- rep(FALSE, length(t))
  available[control] <- TRUE
  order_treated <- treated[order(-x[treated], treated)]
  sets <- list()
  for (i in order_treated) {
    candidates <- control[available[control]]
    if (length(candidates) == 0) next
    distance <- abs(x[i] - x[candidates])
    ordering <- order(distance, candidates)
    candidates <- candidates[ordering]
    distance <- distance[ordering]
    inside <- which(distance <= caliper + 1e-12)
    if (length(inside) < ratio) next
    chosen <- candidates[inside[seq_len(ratio)]]
    sets[[length(sets) + 1]] <- c(i, chosen)
    available[chosen] <- FALSE
  }
  list(caliper = caliper, sets = sets)
}

matched <- match_once(y, ps, 1)
treated_idx <- vapply(matched$sets, function(s) s[1], numeric(1))
control_idx <- unlist(lapply(matched$sets, function(s) s[-1]))
matched_idx <- c(treated_idx, control_idx)

emit <- function(key, value) {
  cat(sprintf("%s\t%.15g\n", key, as.numeric(value)))
}

emit("n", nrow(d))
emit("n_treated", sum(y == 1))
emit("c_statistic", auc(ps, y))
emit("log_likelihood", as.numeric(logLik(fit)))
for (name in names(beta)) {
  emit(paste0("coef.", name), beta[[name]])
  emit(paste0("se.", name), se[[name]])
}

for (name in covariates) {
  emit(paste0("smd_before.", name), smd(d[[name]], y))
  emit(paste0("smd_after.", name), smd(d[[name]][matched_idx], y[matched_idx]))
}

emit("caliper", matched$caliper)
emit("n_pairs", length(matched$sets))
emit("n_control_matched", length(control_idx))

prevalence <- mean(y)
weights <- list(
  ate = ifelse(y == 1, 1 / ps, 1 / (1 - ps)),
  att = ifelse(y == 1, 1, ps / (1 - ps)),
  stabilized_ate = ifelse(y == 1, prevalence / ps, (1 - prevalence) / (1 - ps)),
  overlap = ifelse(y == 1, 1 - ps, ps)
)
for (estimand in names(weights)) {
  w <- weights[[estimand]]
  emit(paste0("ess_", estimand), ess(w))
  for (name in covariates) {
    emit(paste0("smd_", estimand, ".", name), smd(d[[name]], y, w))
  }
}

# Binary outcome: risk difference point estimates.
p1 <- mean(d$outcome_event[y == 1]); p0 <- mean(d$outcome_event[y == 0])
emit("rd_unadjusted", p1 - p0)
emit("rd_matched", mean(d$outcome_event[matched_idx][y[matched_idx] == 1]) -
     mean(d$outcome_event[matched_idx][y[matched_idx] == 0]))
w_ate <- weights$ate
emit("rd_iptw", weighted.mean(d$outcome_event[y == 1], w_ate[y == 1]) -
     weighted.mean(d$outcome_event[y == 0], w_ate[y == 0]))

# Continuous outcome: mean difference point estimates.
m1 <- mean(d$outcome_los[y == 1]); m0 <- mean(d$outcome_los[y == 0])
emit("md_unadjusted", m1 - m0)
emit("md_matched", mean(d$outcome_los[matched_idx][y[matched_idx] == 1]) -
     mean(d$outcome_los[matched_idx][y[matched_idx] == 0]))
emit("md_iptw", weighted.mean(d$outcome_los[y == 1], w_ate[y == 1]) -
     weighted.mean(d$outcome_los[y == 0], w_ate[y == 0]))

if (!is.na(ps_out)) {
  write.csv(
    data.frame(subject_id = d$subject_id, ps = ps, logit_ps = lp),
    ps_out,
    row.names = FALSE,
    quote = FALSE
  )
}
