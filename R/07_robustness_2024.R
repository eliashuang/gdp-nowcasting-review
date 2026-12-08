# Robustness check: the monthly experiment extended to 2024Q4 --------------------
# Same models, folds and settings as 04_automl_monthly.R, but with the
# October 2026 vintages of FRED-MD and FRED-QD and test years 2000..2024
# (25 outer folds, 100 nowcasts). 2025 is left out because October 2025 is
# missing for many series. Differences from the main run beyond the sample:
#   * revised data for all years (one later vintage),
#   * FRED-MD no longer has MZMSL; TWEXMMTH and VXOCLSx are replaced by
#     TWEXAFEGSMTHx and VIXCLSx (same publication lag),
#   * columns with a gap in the sample are dropped (April 2020: CP3Mx, COMPAPFFx).
#
# Reads   data/raw/FRED-MD-2026-10.csv, FRED-QD-2026-10.csv; settings from 00_config.R
# Writes  output/automl_2024/
#           predictions.csv, folds.csv  as in 04_automl_monthly.R
#           summary_by_period.csv       RMSE, MAE and DM t vs AR(1) per model for
#                                       2000-2024, without 2020-21 (COVID), 2000-2019,
#                                       2000-2007, 2008-09 (financial crisis),
#                                       2010-2019, 2020-21 (COVID) and 2022-2024
# Run     Rscript R/07_robustness_2024.R   (~16 min on 4 H2O threads); resumable
#         Robustness modes for COVID and the crisis (peer review, question 3):
#         Rscript R/07_robustness_2024.R nocovid   the COVID years (covid_quarters in
#           00_config.R) are left out of every training window; only the test years
#           after them (2022-2024) change -> output/automl_2024_nocovid/
#         Rscript R/07_robustness_2024.R clip      every indicator of the test quarters
#           clipped to its training range, as in 04 "clip" -> output/automl_2024_clipped/

suppressPackageStartupMessages({
  library(h2o); library(glmnet); library(data.table)
})
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))

mode    <- intersect(commandArgs(trailingOnly = TRUE), c("nocovid", "clip"))[1]   # NA = main run
out_dir <- here::here("output", switch(if (is.na(mode)) "main" else mode,
                                       main = "automl_2024", nocovid = "automl_2024_nocovid",
                                       clip = "automl_2024_clipped"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
test_years <- if (identical(mode, "nocovid")) (max(covid_quarters) + 1):2024 else 2000:2024
lag_k1 <- c(lag_k1, "TWEXAFEGSMTHx", "VIXCLSx")   # successors of TWEXMMTH and VXOCLSx

df   <- nowcast_features_monthly(here::here("data", "raw", "FRED-MD-2026-10.csv"),
                                 here::here("data", "raw", "FRED-QD-2026-10.csv"), end = "2024 Q4")
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))

h2o_start()

pred_file <- file.path(out_dir, "predictions.csv")
fold_file <- file.path(out_dir, "folds.csv")
done <- resume_folds(pred_file, fold_file)   # finished test years are skipped

for (Y in setdiff(test_years, done)) {
  t0  <- Sys.time()
  itr <- which(year < Y); ite <- which(year == Y)
  if (identical(mode, "nocovid")) itr <- setdiff(itr, which(year %in% covid_quarters))
  tr  <- df[itr, ]; te <- df[ite, ]
  fid <- blocked_folds(nrow(tr), inner_k)
  if (identical(mode, "clip")) te[xs] <- clip_to_train(tr[xs], te[xs])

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
                    project_name = paste0("nowcast_ext_", if (!is.na(mode)) paste0(mode, "_"), Y))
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
    minutes = round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2)
  ), fold_file, append = file.exists(fold_file))
  message(Y, ": leader ", leader@model_id, " (", round(lb$rmse[1], 3), ")")
}

# --- outer-loop performance by period ---
P <- fread(pred_file)
models <- setdiff(names(P), c("quarter", "test_year", "actual", "AutoML best single"))
E <- P[, lapply(.SD, function(p) p - actual), .SDcols = models]
yr <- P$test_year
periods <- list(`2000-2024` = yr > 0, `without 2020-21` = !yr %in% 2020:2021, `2000-2019` = yr <= 2019,
                `2000-2007` = yr <= 2007, `2008-09` = yr %in% 2008:2009, `2010-2019` = yr %in% 2010:2019,
                `2020-21` = yr %in% 2020:2021, `2022-2024` = yr >= 2022)
periods <- if (identical(mode, "nocovid")) periods["2022-2024"] else periods   # its only test years
summ <- rbindlist(lapply(names(periods), function(p) { i <- periods[[p]]
  data.table(period = p, n = sum(i), model = models,
             rmse = sapply(E, function(e) rmse(e[i])), mae = sapply(E, function(e) mean(abs(e[i]))),
             dm_vs_ar = sapply(E, function(e) dm_t(E[["AR(1)"]][i], e[i]))) }))
fwrite(summ[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
       file.path(out_dir, "summary_by_period.csv"))
print(summ)
h2o_stop()
