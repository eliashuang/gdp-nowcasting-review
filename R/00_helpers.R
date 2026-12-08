# Shared functions, sourced by every script in R/ from 03 on -----------------------
# Needs 00_config.R sourced first: the functions read seed, inner_k, exclude_algos,
# enet_alphas, rf_trees and rf_min_node from it.

# Start a local H2O cluster with the same settings in every script.
# A fixed thread count keeps H2O's data chunking, and so its results, the same on
# machines with different core counts. Raise it with options(nowcast.threads = 8)
# for speed, at the cost of exact comparability with the committed results.
# run_all.R --parallel sets NOWCAST_PORT / NOWCAST_MEM so that several clusters can
# run side by side; the thread count stays fixed.
h2o_start <- function() {
  h2o::h2o.init(ip = "127.0.0.1",
                port = getOption("nowcast.port", as.integer(Sys.getenv("NOWCAST_PORT", "54321"))),
                nthreads = getOption("nowcast.threads", 4),
                max_mem_size = getOption("nowcast.mem", Sys.getenv("NOWCAST_MEM", "6g")))
  h2o::h2o.no_progress()
  if (!"XGBoost" %in% exclude_algos && !suppressMessages(h2o::h2o.xgboost.available()))
    stop("This H2O build has no XGBoost backend (always the case on Windows), so AutoML ",
         "would train a different set of models than the published results. Run on Linux ",
         "or macOS (on Windows: WSL or Docker).", call. = FALSE)
}

# Shut the cluster down cleanly. H2O objects are removed and garbage-collected
# first, while the cluster is still up; otherwise R tries to free them at exit,
# after the shutdown, and prints a string of harmless "No active connection to
# an H2O cluster" errors. Call it as the last line of a script.
h2o_stop <- function(env = parent.frame()) {
  h2o_classes <- c("H2OFrame", "H2OModel", "H2OAutoML")
  objs <- ls(env, all.names = TRUE)
  is_h2o <- vapply(objs, function(n) {
    x <- get(n, envir = env)
    any(vapply(h2o_classes, function(cl) methods::is(x, cl), logical(1)))
  }, logical(1))
  rm(list = objs[is_h2o], envir = env)
  invisible(gc(verbose = FALSE))
  try(h2o::h2o.shutdown(prompt = FALSE), silent = TRUE)
}

# Resume support for the nested experiments (03, 04, 07): returns the test years
# already finished (in folds.csv). Each fold writes predictions.csv first and
# folds.csv second, so a run that stopped between the two leaves predictions for an
# unfinished year; those rows are dropped here so the year isn't counted twice.
resume_folds <- function(pred_file, fold_file) {
  done <- if (file.exists(fold_file)) data.table::fread(fold_file)$test_year else integer()
  if (file.exists(pred_file)) {
    P <- data.table::fread(pred_file)
    if (any(!P$test_year %in% done)) data.table::fwrite(P[test_year %in% done], pred_file)
  }
  done
}

# Parallel workers for scripts whose models use 4 threads each (ranger, xgboost):
# all cores of the machine, 4 per worker. Results don't depend on the worker count.
n_workers <- function() max(1L, parallel::detectCores() %/% 4L)

# Fold ids 1..k in contiguous blocks (time order kept, no shuffling).
blocked_folds <- function(n, k) ceiling(seq_len(n) / (n / k))

# Elastic net: cv.glmnet for every alpha in alphas (default: enet_alphas) on the
# given inner folds; returns the fit with the lowest inner-CV error, with the chosen
# alpha in $alpha.
fit_enet <- function(X, y, fid, alphas = enet_alphas) {
  fits <- lapply(alphas, function(a) glmnet::cv.glmnet(X, y, alpha = a, foldid = fid))
  best <- which.min(sapply(fits, function(m) min(m$cvm)))
  m <- fits[[best]]; m$alpha <- alphas[best]
  m
}

# Random forest benchmark: rf_trees trees, mtry = p/3, minimum node size rf_min_node.
fit_rf <- function(X, y) {
  ranger::ranger(x = X, y = y, num.trees = rf_trees, mtry = floor(ncol(X) / 3),
                 min.node.size = rf_min_node, seed = seed, num.threads = 4)
}

# --- Robustness checks from the peer review (settings in 00_config.R) -------------

# Clip every indicator of the test rows to its range in the training window (the
# limits come from the training rows only, so this stays inside the resampling).
# Works on data frames and matrices; columns in clip_exclude are left as they are.
clip_to_train <- function(Xtr, Xte) {
  for (j in setdiff(colnames(Xte), clip_exclude)) {
    Xte[, j] <- pmin(pmax(Xte[, j], min(Xtr[, j])), max(Xtr[, j]))
  }
  Xte
}

# Random forest tuned on the blocked inner folds: every row of rf_grid is scored by
# its inner-CV MSE (same folds fid as fit_enet), the best one is refit on all rows.
# The chosen setting is attached as $tuned.
fit_rf_tuned <- function(X, y, fid) {
  fit <- function(Xa, ya, share, node) {
    ranger::ranger(x = Xa, y = ya, num.trees = rf_trees, mtry = max(1, floor(ncol(Xa) * share)),
                   min.node.size = node, seed = seed, num.threads = 4)
  }
  cv <- sapply(seq_len(nrow(rf_grid)), function(g) {
    mean(unlist(lapply(sort(unique(fid)), function(k) {
      m <- fit(X[fid != k, , drop = FALSE], y[fid != k], rf_grid$mtry_share[g], rf_grid$min_node[g])
      (predict(m, X[fid == k, , drop = FALSE])$predictions - y[fid == k])^2
    })))
  })
  best <- which.min(cv)
  m <- fit(X, y, rf_grid$mtry_share[best], rf_grid$min_node[best])
  m$tuned <- cbind(rf_grid[best, ], cv_mse = cv[best])
  m
}

# glmnet tuned forward in time (peer review 3.3): fit on all but the last
# forward_val_quarters rows, pick alpha (from alphas) and lambda by the error on those
# last rows, refit on all rows. Predict with predict(m, X, s = m$lambda_best).
fit_glmnet_forward <- function(X, y, alphas) {
  n <- nrow(X); old <- seq_len(n - forward_val_quarters); new <- setdiff(seq_len(n), old)
  scores <- lapply(alphas, function(a) {
    f <- glmnet::glmnet(X[old, , drop = FALSE], y[old], alpha = a)
    err <- colMeans((predict(f, X[new, , drop = FALSE]) - y[new])^2)
    list(alpha = a, lambda = f$lambda[which.min(err)], err = min(err))
  })
  best <- scores[[which.min(sapply(scores, `[[`, "err"))]]
  m <- glmnet::glmnet(X, y, alpha = best$alpha)
  m$alpha_best <- best$alpha; m$lambda_best <- best$lambda
  m
}

# FRED-MD group of every predictor column (data/fred_md_groups.csv, McCracken & Ng
# 2016). Column "<series>_r<k>" belongs to the group of <series>; column names went
# through make.names() in 02, so the series names are matched the same way.
fred_md_group_order <- c("Output & income", "Labour market", "Housing",
                         "Consumption, orders & inventories", "Money & credit",
                         "Interest & exchange rates", "Prices", "Stock market", "Lagged GDP growth")
fred_md_group_of <- function(xs) {
  grp_map <- data.table::fread(here::here("data", "fred_md_groups.csv"))
  g <- ifelse(xs == "GDP_growth_L1", "Lagged GDP growth",
              grp_map$group[match(sub("_r[0-2]$", "", xs), make.names(grp_map$series))])
  if (anyNA(g)) stop("No FRED-MD group for: ", paste(xs[is.na(g)], collapse = ", "))
  g
}

# PCA factor regression (Stock & Watson diffusion index): y ~ GDP_L1 + F1..Fr,
# factors from the standardised training-window predictors, r chosen by BIC.
pca_factor <- function(tr, te, xs, rmax = 10) {
  Z  <- as.matrix(tr[setdiff(xs, "GDP_growth_L1")])
  mu <- colMeans(Z); sdv <- apply(Z, 2, sd); sdv[sdv == 0] <- 1
  pc <- prcomp(scale(Z, mu, sdv), center = FALSE)
  Ftr <- pc$x[, 1:rmax, drop = FALSE]
  Fte <- scale(as.matrix(te[colnames(Z)]), mu, sdv) %*% pc$rotation[, 1:rmax, drop = FALSE]
  fits <- lapply(1:rmax, function(r)
    lm(tr$y ~ ., data = data.frame(L1 = tr$GDP_growth_L1, Ftr[, 1:r, drop = FALSE])))
  r <- which.min(sapply(fits, BIC))
  list(pred = predict(fits[[r]], data.frame(L1 = te$GDP_growth_L1, Fte[, 1:r, drop = FALSE])), r = r)
}

rmse <- function(e) sqrt(mean(e^2))   # e = vector of nowcast errors

# Diebold-Mariano t statistic for squared-error loss with a Newey-West (HAC)
# standard error: Bartlett kernel, no prewhitening, the same as
# sandwich::NeweyWest(lm(d ~ 1), lag = lag, prewhite = FALSE, adjust = FALSE).
# The loss difference is autocorrelated (about 0.3 at lag 1 for most models), so
# the plain t statistic, used until 2026-12, was too confident (peer review 3.1).
# Positive = the model with errors e beats the benchmark (errors e_bench);
# |t| > 1.96 is significant at 5%. NA when the two error series are identical.
# nw_lag(): rule-of-thumb lag floor(4 (n/100)^(2/9)): 3 for 80 quarters, 4 for 100.
nw_lag <- function(n) floor(4 * (n / 100)^(2 / 9))
dm_t <- function(e_bench, e, lag = nw_lag(length(e))) {
  d <- e_bench^2 - e^2; n <- length(d); u <- d - mean(d)
  if (all(u == 0)) return(NA_real_)
  gam <- sapply(0:lag, function(l) sum(u[(l + 1):n] * u[1:(n - l)]) / n)   # autocovariances
  v   <- gam[1] + 2 * sum((1 - seq_len(lag) / (lag + 1)) * gam[-1])      # Bartlett weights
  mean(d) / sqrt(v / n)
}

# Record the software versions behind a run (called by run_all.R).
write_session_info <- function(file = here::here("output", "session_info.txt")) {
  writeLines(c(
    paste("Run finished:", format(Sys.time(), "%Y-%m-%d %H:%M %Z")),
    paste("H2O", as.character(utils::packageVersion("h2o")),
          "; AutoML excluded algorithms:", paste(exclude_algos, collapse = ", "),
          "; H2O threads:", getOption("nowcast.threads", 4)),
    "", utils::capture.output(utils::sessionInfo())
  ), file)
}
