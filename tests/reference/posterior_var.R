# Regenerates tests/reference/posterior_var_cases.json: for each case (y, offset f,
# grouping factors z, family), lme4's fit of y ~ 0 + offset(f) + (1|g1) + ... (lmer with
# REML = FALSE for "gaussian", glmer(nAGQ = 1) otherwise), its variance components, the
# conditional modes / BLUPs and their posterior variances
# attr(ranef(fit, condVar = TRUE)[[g]], "postVar").
#   Rscript tests/reference/posterior_var.R cases_in.json tests/reference/posterior_var_cases.json
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
args <- commandArgs(TRUE); cases <- fromJSON(args[1], simplifyVector = FALSE)
out <- lapply(cases, function(cs) {
  d <- data.frame(y = unlist(cs$y), f = unlist(cs$f))
  K <- length(cs$z)
  g <- paste0("g", seq_len(K))
  for (k in seq_len(K)) d[[g[k]]] <- factor(unlist(cs$z[[k]]))
  fo <- as.formula(paste("y ~ 0 + offset(f) +", paste0("(1|", g, ")", collapse = " + ")))
  if (cs$family == "gaussian") {
    fit <- lmer(fo, data = d, REML = FALSE)
    cs$sig2e <- sigma(fit)^2
  } else {
    fam <- if (cs$family == "binomial") binomial else poisson
    fit <- glmer(fo, data = d, family = fam, nAGQ = 1, control = glmerControl(tolPwrss = 1e-13))
  }
  vc <- sapply(VarCorr(fit), function(v) as.numeric(v))
  cs$sig2bs <- unname(vc[g])
  re <- ranef(fit, condVar = TRUE)
  cs$b <- lapply(setNames(g, g), function(k) re[[k]][levels(d[[k]]), 1])
  cs$post_var <- lapply(setNames(g, g), function(k) {
    pv <- as.numeric(attr(re[[k]], "postVar"))
    pv[match(levels(d[[k]]), rownames(re[[k]]))]
  })
  cs$levels <- lapply(setNames(g, g), function(k) levels(d[[k]]))
  cs
})
write(toJSON(out, auto_unbox = TRUE, digits = NA), args[2])
for (cs in out) cat(cs$id, "sig2bs:", format(unlist(cs$sig2bs), digits = 6), "\n")
