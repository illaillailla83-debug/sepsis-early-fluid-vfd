# Causal forest for one set of imputed data and one treatment column
# (SAP Section 8, "Exploratory heterogeneity"; Amendment 5).
# Called by 25_causal_forest.py, which writes the input file and pools the output over imputed data sets.
#
# Input  : <input.csv.gz>          one row per patient and imputed data set; columns imp, i, y, w_* (treatment),
#                                   x_* (covariates), sg_* (subsets defined by baseline characteristics; NA = not applicable)
# Output : <prefix>_estimates.csv  per imputed data set: average differences, calibration test, subsets, overlap (aggregates)
#          <prefix>_importance.csv per imputed data set: variable importance (aggregates)
#          <prefix>_notes.txt      versions, settings, warnings issued by grf
#          <patient file>          per imputed data set and patient: out-of-bag estimate, propensity, doubly robust score
#                                   (patient level: written beside the input, never to tables/)
# Usage  : Rscript --vanilla 25_causal_forest.R <input> <treatment column> <prefix> <patient file> <seed base> <trees> <threads>
suppressPackageStartupMessages(library(grf))

a <- commandArgs(trailingOnly = TRUE)
stopifnot(length(a) == 7)
inp <- a[1]; wcol <- a[2]; prefix <- a[3]; pfile <- a[4]
seed0 <- as.integer(a[5]); ntree <- as.integer(a[6]); nthr <- as.integer(a[7])
head_line <- sprintf("R %s; grf %s; treatment column %s; trees %d; threads %d; seed base %d",
                     as.character(getRversion()), as.character(packageVersion("grf")), wcol, ntree, nthr, seed0)
cat(head_line, "\n")

d <- read.csv(gzfile(inp), check.names = FALSE)
xcols <- grep("^x_", names(d), value = TRUE)
sgcols <- grep("^sg_", names(d), value = TRUE)
stopifnot(wcol %in% names(d), length(xcols) > 0)

rows <- list(); vimp <- list(); oob <- list(); notes <- character(0)
put <- function(imp, quantity, est = NA_real_, se = NA_real_, stat = NA_real_, p = NA_real_, n = NA_real_, n_treated = NA_real_) {
  rows[[length(rows) + 1]] <<- data.frame(imp = imp, quantity = quantity, est = est, se = se, stat = stat, p = p,
                                          n = n, n_treated = n_treated)
}
# warnings of grf (for example about propensities near 0 or 1) are kept in the notes file, not discarded
quiet <- function(expr, what, k) withCallingHandlers(expr, warning = function(w) {
  notes <<- c(notes, sprintf("imputation %d, %s: %s", k, what, conditionMessage(w)))
  invokeRestart("muffleWarning")
})

for (k in sort(unique(d$imp))) {
  s <- d[d$imp == k, ]
  s <- s[order(s$i), ]
  X <- as.matrix(s[, xcols]); colnames(X) <- sub("^x_", "", xcols)
  Y <- as.numeric(s$y); W <- as.numeric(s[[wcol]])
  stopifnot(!anyNA(X), !anyNA(Y), !anyNA(W), all(W %in% c(0, 1)))
  t0 <- Sys.time()

  # honest splitting and all other settings at the package defaults; nuisance functions from regression forests (default)
  cf <- quiet(causal_forest(X, Y, W, num.trees = ntree, honesty = TRUE, tune.parameters = "none",
                            seed = seed0 + k, num.threads = nthr), "causal_forest", k)
  pr <- predict(cf)                                   # out-of-bag
  what <- cf$W.hat
  n <- length(Y); n1 <- sum(W)
  put(k, "n", est = n, n = n, n_treated = n1)

  e <- quiet(average_treatment_effect(cf, target.sample = "all"), "average_treatment_effect, all", k)
  put(k, "average:all", e[["estimate"]], e[["std.err"]], n = n, n_treated = n1)
  e <- quiet(average_treatment_effect(cf, target.sample = "overlap"), "average_treatment_effect, overlap", k)
  put(k, "average:overlap", e[["estimate"]], e[["std.err"]], n = n, n_treated = n1)

  tc <- quiet(test_calibration(cf), "test_calibration", k)   # one-sided P values
  for (r in rownames(tc)) put(k, paste0("calibration:", r), tc[r, 1], tc[r, 2], tc[r, 3], tc[r, 4])

  for (g in sgcols) for (lev in c(1, 0)) {
    m <- !is.na(s[[g]]) & s[[g]] == lev
    q <- sprintf("subset:%s=%d", sub("^sg_", "", g), lev)
    if (sum(m) < 20 || sum(W[m]) < 5 || sum(1 - W[m]) < 5) {          # too few patients for an estimate
      put(k, q, n = sum(m), n_treated = sum(W[m]))
      next
    }
    e <- quiet(average_treatment_effect(cf, target.sample = "all", subset = m), q, k)
    put(k, q, e[["estimate"]], e[["std.err"]], n = sum(m), n_treated = sum(W[m]))
  }

  qs <- quantile(what, c(0, .01, .05, .25, .5, .75, .95, .99, 1), names = FALSE)
  ql <- c("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max")
  for (j in seq_along(qs)) put(k, paste0("propensity:", ql[j]), qs[j])
  put(k, "propensity:share_below_0.05", mean(what < 0.05))
  put(k, "propensity:share_above_0.95", mean(what > 0.95))
  put(k, "oob:mean_debiased_error", mean(pr$debiased.error, na.rm = TRUE))
  put(k, "oob:mean_excess_error", mean(pr$excess.error, na.rm = TRUE))

  vimp[[length(vimp) + 1]] <- data.frame(imp = k, variable = colnames(X), importance = as.numeric(variable_importance(cf)))
  oob[[length(oob) + 1]] <- data.frame(imp = k, i = s$i, w = W, tau_hat = pr$predictions, w_hat = what, y_hat = cf$Y.hat,
                                       dr_score = as.numeric(get_scores(cf)))
  cat(sprintf("imputation %d: n %d, treated %d, %.0f s\n", k, n, n1, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}

write.csv(do.call(rbind, rows), paste0(prefix, "_estimates.csv"), row.names = FALSE)
write.csv(do.call(rbind, vimp), paste0(prefix, "_importance.csv"), row.names = FALSE)
con <- gzfile(pfile, "w"); write.csv(do.call(rbind, oob), con, row.names = FALSE); close(con)
writeLines(c(head_line, sprintf("covariates (%d): %s", length(xcols), paste(sub("^x_", "", xcols), collapse = ", ")),
             sprintf("warnings: %d", length(notes)), notes), paste0(prefix, "_notes.txt"))
cat(sprintf("warnings kept in the notes file: %d\n", length(notes)))
