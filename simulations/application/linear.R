# Intercept-only and linear LMMs for the NHANES application (lme4, ML as LMMNN's refit),
# with parametric-bootstrap percentile intervals (B = 500) for s2e, s2b and the ICC.
#   Rscript linear.R person_day.csv out.json
library(lme4)
args = commandArgs(TRUE)
d = read.csv(args[1], colClasses = c(SEQN = "character"))
d$y = d$log_tac - mean(d$log_tac)
num = c("age", "bmi", "PAXDAYM")
for (v in num) d[[v]] = (d[[v]] - mean(d[[v]])) / sd(d[[v]])
d$wave_h = as.numeric(d$cycle == max(d$cycle))
d$race = factor(d$race)
d$dow = factor(d$PAXDAYWM)
vc = function(m) {
  s2b = as.numeric(VarCorr(m)$SEQN)
  s2e = sigma(m)^2
  c(residual = s2e, group0 = s2b, icc = s2b / (s2b + s2e))
}
fits = list(
  intercept_only = lmer(y ~ 1 + (1 | SEQN), data = d, REML = FALSE),
  linear = lmer(y ~ age + bmi + PAXDAYM + female + wave_h + race + dow + (1 | SEQN), data = d, REML = FALSE)
)
set.seed(20261223)
out = lapply(fits, function(m) {
  b = bootMer(m, vc, nsim = 500, type = "parametric")$t
  est = vc(m)
  lapply(setNames(names(est), names(est)), function(k)
    list(estimate = unname(est[k]), lower = unname(quantile(b[, k], 0.025)),
         upper = unname(quantile(b[, k], 0.975)), boot_sd = sd(b[, k])))
})
jsonlite::write_json(out, args[2], auto_unbox = TRUE, digits = 8, pretty = TRUE)
print(lapply(out, function(x) sapply(x, unlist)))
