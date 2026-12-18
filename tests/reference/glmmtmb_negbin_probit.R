# Regenerates tests/reference/glmmtmb_negbin_probit_cases.json: for each case (y, offset f,
# crossed grouping factors z, variance components sig2bs, and theta for family "negbin"),
#   * glmmTMB's Laplace negative log-likelihood (observed information, the exact Laplace
#     approximation) and conditional modes at those parameters, with f as an offset and no
#     intercept: family nbinom2 (NB2, log link) or binomial(link = "probit");
#   * glmmTMB's maximum-likelihood variance components (and theta) with f as an offset;
#   * lme4's Laplace value at the same parameters (glmer, nAGQ = 1; for negbin with theta
#     fixed via MASS::negative.binomial), which uses the expected information for these
#     non-canonical links, and for probit glmer's maximum-likelihood variance components.
#   R_LIBS=<lib with glmmTMB> Rscript tests/reference/glmmtmb_negbin_probit.R cases_in.json \
#       tests/reference/glmmtmb_negbin_probit_cases.json
# cases_in.json holds the inputs (id, family, y, f, z, sig2bs, theta); see make_negbin_probit_cases.py.
suppressPackageStartupMessages({library(glmmTMB); library(lme4); library(jsonlite)})
args <- commandArgs(TRUE); cases <- fromJSON(args[1], simplifyVector = FALSE)

re_modes <- function(b, term_order, d, K) {
  nl <- sapply(term_order, function(g) nlevels(d[[g]]))
  idx <- split(seq_along(b), factor(rep(term_order, nl), levels = term_order))
  lapply(setNames(paste0("g", seq_len(K)), paste0("g", seq_len(K))), function(g)
    setNames(as.list(b[idx[[g]]]), levels(d[[g]])))
}

out <- lapply(cases, function(cs) {
  d <- data.frame(y = unlist(cs$y), f = unlist(cs$f))
  K <- length(cs$z)
  for (k in seq_len(K)) d[[paste0("g", k)]] <- factor(unlist(cs$z[[k]]))
  fo <- as.formula(paste("y ~ 0 + offset(f) +", paste0("(1|g", seq_len(K), ")", collapse = " + ")))
  nb <- cs$family == "negbin"
  fam_tmb <- if (nb) nbinom2() else binomial(link = "probit")
  sds <- setNames(sqrt(unlist(cs$sig2bs)), paste0("g", seq_len(K)))

  # --- glmmTMB at fixed parameters
  st <- glmmTMB(fo, data = d, family = fam_tmb, doFit = FALSE)
  obj <- fitTMB(st, doOptim = FALSE)
  TMB::newtonOption(obj, tol = 1e-12)
  tmb_order <- sub("^1 \\| ", "", names(st$condReStruc))
  par <- obj$par
  par[names(par) == "theta"] <- log(unname(sds[tmb_order]))
  if (nb) par[names(par) %in% c("betad", "betadisp")] <- log(cs$theta)  # log theta for nbinom2
  cs$nll_tmb_laplace <- as.numeric(obj$fn(par))
  lp <- obj$env$last.par
  b <- as.numeric(lp[obj$env$random])
  cs$b_modes <- re_modes(b, tmb_order, d, K)

  # --- glmmTMB maximum likelihood with f as an offset
  ctrl <- glmmTMBControl(optCtrl = list(iter.max = 1e4, eval.max = 1e4, rel.tol = 1e-10))
  fit <- glmmTMB(fo, data = d, family = fam_tmb, control = ctrl)
  vc <- sapply(VarCorr(fit)$cond, function(v) as.numeric(v))
  cs$tmb_mle_sig2bs <- unname(vc[paste0("g", seq_len(K))])
  if (nb) cs$tmb_mle_theta <- sigma(fit)
  cs$tmb_mle_nll <- -as.numeric(logLik(fit))
  cs$tmb_mle_converged <- fit$fit$convergence == 0

  # --- lme4 (expected information) at the same parameters
  fam_lme4 <- if (nb) MASS::negative.binomial(theta = cs$theta) else binomial(link = "probit")
  lctrl <- glmerControl(tolPwrss = 1e-13)
  dev <- glmer(fo, data = d, family = fam_lme4, nAGQ = 1, devFunOnly = TRUE, control = lctrl)
  term_order <- names(glFormula(fo, data = d, family = fam_lme4)$reTrms$cnms)
  cs$nll_lme4_laplace <- dev(unname(sds[term_order])) / 2
  cs$b_modes_lme4 <- re_modes(as.numeric(environment(dev)$pp$b(1)), term_order, d, K)
  if (!nb) {
    gfit <- suppressMessages(glmer(fo, data = d, family = fam_lme4, nAGQ = 1, control = lctrl))
    gvc <- sapply(VarCorr(gfit), function(v) as.numeric(v))
    cs$glmer_mle_sig2bs <- unname(gvc[paste0("g", seq_len(K))])
    cs$glmer_mle_nll <- -as.numeric(logLik(gfit))
  }
  cs
})
write(toJSON(out, auto_unbox = TRUE, digits = NA), args[2])
for (cs in out) cat(cs$id, "tmb", format(cs$nll_tmb_laplace, digits = 12), "lme4",
                    format(cs$nll_lme4_laplace, digits = 12), "mle:", format(cs$tmb_mle_sig2bs, digits = 6),
                    if (!is.null(cs$tmb_mle_theta)) format(cs$tmb_mle_theta, digits = 6), "\n")
