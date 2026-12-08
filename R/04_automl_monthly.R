# GDP nowcasting from MONTHLY data: H2O AutoML in a time-ordered nested CV -----
# Same nested design as 03_automl_quarterly.R, but predictors are the blocked,
# realigned FRED-MD monthly series from 02_features_monthly.R (data setup of
# Arro-Cannarsa & Scheufele 2024). Adds the paper's benchmarks: a PCA factor
# regression (number of factors by BIC) and an elastic net (alpha tuned).
#
# Design (Pargent et al. 2023, lecture 6: nested resampling)
#   Outer loop  expanding window, refit once per year: train on every quarter
#               before year Y, nowcast the four quarters of Y (Y = 2000..2019,
#               20 outer folds, 80 nowcasts). Test data are never seen during
#               training, tuning or model selection.
#   Inner loop  AutoML's own cross-validation on the training window only,
#               with 5 contiguous (blocked, unshuffled) folds via fold_column.
#               AutoML trains/tunes its models and ranks them on this inner
#               CV; the leader is then used for the outer test quarters.
#   Baselines   Mean, AR(1), PCA factor regression, ridge, LASSO, elastic
#               net, random forest refit on the same outer folds; glmnet
#               lambda (and elastic-net alpha) tuned on the same blocked inner
#               folds; PCA standardisation and loadings estimated on the
#               training window only.
#
# Reads   data/raw/FRED-MD-2020-02.csv, FRED-QD-2020-02.csv (via 02_features_monthly.R);
#         settings from 00_config.R
# Writes  output/automl_monthly/ -- same files as 03_automl_quarterly.R, plus
#           folds.csv: enet_alpha (chosen elastic-net alpha), pca_factors (r by BIC)
#           summary.csv: dm_vs_pca (DM t vs the PCA factor benchmark)
# Run     Rscript R/04_automl_monthly.R   (~14 min on 4 H2O threads)
#         Resumable like 03: test years already in folds.csv are skipped.
#         Rscript R/04_automl_monthly.R clip   robustness check from the peer review:
#           every indicator of the test quarters is clipped to its range in the
#           training window (clip_to_train() in 00_helpers.R) before any model sees
#           it -> output/automl_monthly_clipped/ (folds.csv adds n_clipped). The
#           full-sample model is not refit in this mode (it has no test quarters).

suppressPackageStartupMessages({
  library(h2o); library(glmnet); library(data.table)
})
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))

clip    <- "clip" %in% commandArgs(trailingOnly = TRUE)
out_dir <- here::here("output", if (clip) "automl_monthly_clipped" else "automl_monthly")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
test_years <- 2000:2019

df   <- nowcast_features_monthly()
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))

h2o_start()

pred_file <- file.path(out_dir, "predictions.csv")
fold_file <- file.path(out_dir, "folds.csv")
done <- resume_folds(pred_file, fold_file)   # finished test years are skipped

for (Y in setdiff(test_years, done)) {
  t0  <- Sys.time()
  itr <- which(year < Y); ite <- which(year == Y)
  tr  <- df[itr, ]; te <- df[ite, ]
  fid <- blocked_folds(nrow(tr), inner_k)
  if (clip) {
    te_raw <- te[xs]
    te[xs] <- clip_to_train(tr[xs], te[xs])
    n_clipped <- sum(te[xs] != te_raw)
  }

  # --- baselines ---
  p_mean <- rep(mean(tr$y), length(ite))
  ar     <- lm(y ~ GDP_growth_L1, data = tr)
  p_ar   <- predict(ar, te)
  Xtr <- as.matrix(tr[xs]); Xte <- as.matrix(te[xs])
  set.seed(seed)
  ridge  <- cv.glmnet(Xtr, tr$y, alpha = 0, foldid = fid)
  lasso  <- cv.glmnet(Xtr, tr$y, alpha = 1, foldid = fid)
  enet   <- fit_enet(Xtr, tr$y, fid)                 # alpha chosen on the inner folds
  pca    <- pca_factor(tr, te, xs)
  rf     <- fit_rf(tr[xs], tr$y)

  # --- AutoML (inner loop = blocked CV on the training window) ---
  h2o.removeAll()
  trh <- as.h2o(cbind(tr[c("y", xs)], fold = fid - 1L))
  teh <- as.h2o(te[xs])
  aml <- h2o.automl(x = xs, y = "y", training_frame = trh, fold_column = "fold",
                    max_models = max_models, exclude_algos = exclude_algos,
                    sort_metric = "RMSE", seed = seed,
                    project_name = paste0(if (clip) "nowcast_mc_" else "nowcast_m_", Y))
  lb     <- as.data.frame(aml@leaderboard)
  leader <- aml@leader
  p_aml  <- as.vector(h2o.predict(leader, teh)$predict)
  # best single (non-ensemble) model, as a transparency check
  single_id <- lb$model_id[!grepl("^StackedEnsemble", lb$model_id)][1]
  p_single  <- as.vector(h2o.predict(h2o.getModel(single_id), teh)$predict)

  fwrite(data.table(
    quarter = te$quarter, test_year = Y, actual = te$y,
    Mean = p_mean, `AR(1)` = p_ar, `OLS on PCA factors` = pca$pred,
    Ridge = as.vector(predict(ridge, Xte, s = "lambda.min")),
    LASSO = as.vector(predict(lasso, Xte, s = "lambda.min")),
    `Elastic net` = as.vector(predict(enet, Xte, s = "lambda.min")),
    `Random forest` = predict(rf, te[xs])$predictions,
    `AutoML leader` = p_aml, `AutoML best single` = p_single
  ), pred_file, append = file.exists(pred_file))
  fwrite(data.table(
    test_year = Y, n_train = nrow(tr), train_end = tail(tr$quarter, 1),
    leader = leader@model_id, leader_algo = sub("_.*", "", leader@model_id),
    leader_inner_rmse = lb$rmse[1], best_single = single_id,
    lasso_nsel = sum(coef(lasso, s = "lambda.min")[-1] != 0),
    enet_alpha = enet$alpha, pca_factors = pca$r,
    n_clipped = if (clip) n_clipped else NULL,
    minutes = round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2)
  ), fold_file, append = file.exists(fold_file))
  message(Y, ": leader ", leader@model_id, " (", round(lb$rmse[1], 3), ")")
}

# --- outer-loop (honest) performance ---
P <- fread(pred_file)
models <- setdiff(names(P), c("quarter", "test_year", "actual"))
E <- P[, lapply(.SD, function(p) p - actual), .SDcols = models]
gfc <- P$test_year %in% 2008:2009
summ <- data.table(
  model      = models,
  rmse       = sapply(E, rmse),
  mae        = sapply(E, function(e) mean(abs(e))),
  rel_ar     = sapply(E, rmse) / rmse(E[["AR(1)"]]),
  rmse_gfc   = sapply(E, function(e) rmse(e[gfc])),
  rmse_calm  = sapply(E, function(e) rmse(e[!gfc])),
  dm_vs_ar   = sapply(E, function(e) dm_t(E[["AR(1)"]], e)),
  dm_vs_lasso = sapply(E, function(e) dm_t(E[["LASSO"]], e)),
  dm_vs_pca  = sapply(E, function(e) dm_t(E[["OLS on PCA factors"]], e))
)[order(rmse)]
fwrite(summ[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
       file.path(out_dir, "summary.csv"))
print(summ)

# --- final model: AutoML on the full sample (what you would deploy) ---
# Its inner-CV score is optimistic; the honest estimate is the outer RMSE above.
if (!clip && !file.exists(file.path(out_dir, "leaderboard_full.csv"))) {
  h2o.removeAll()
  allh <- as.h2o(cbind(df[c("y", xs)], fold = blocked_folds(nrow(df), inner_k) - 1L))
  aml <- h2o.automl(x = xs, y = "y", training_frame = allh, fold_column = "fold",
                    max_models = max_models, exclude_algos = exclude_algos,
                    sort_metric = "RMSE", seed = seed, project_name = "nowcast_m_full")
  fwrite(as.data.table(as.data.frame(aml@leaderboard)), file.path(out_dir, "leaderboard_full.csv"))
  lb <- as.data.frame(aml@leaderboard)
  single <- h2o.getModel(lb$model_id[!grepl("^StackedEnsemble", lb$model_id)][1])
  vi <- as.data.table(h2o.varimp(single))
  fwrite(cbind(model = single@model_id, head(vi, 20)), file.path(out_dir, "varimp_full.csv"))
}
h2o_stop()
