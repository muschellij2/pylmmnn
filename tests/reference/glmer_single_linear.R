# glmer(y ~ X + (1|g), binomial, Laplace) on one dataset with a linear predictor:
# its conditional modes (ranef) and variance, for the end-to-end estimator test.
#   Rscript tests/reference/glmer_single_linear.R single_linear_in.json glmer_single_linear.json
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
args <- commandArgs(TRUE); d0 <- fromJSON(args[1])
d <- data.frame(y = d0$y, d0$X, g = factor(d0$g))
fit <- glmer(y ~ X1 + X2 + X3 + (1 | g), data = d, family = binomial, nAGQ = 1)
d0$glmer_ranef <- unname(ranef(fit)$g[levels(d$g), 1])
d0$glmer_sig2b <- as.numeric(VarCorr(fit)$g)
d0$glmer_fixef <- unname(fixef(fit))
write(toJSON(d0, auto_unbox = TRUE, digits = NA), args[2])
cat("sig2b", d0$glmer_sig2b, "fixef", d0$glmer_fixef, "\n")
