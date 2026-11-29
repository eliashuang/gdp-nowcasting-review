# Extract the model specifications that H2O AutoML suggests -------------------
# so they can be re-implemented and re-assessed independently in mlr3
# (06_mlr3_reassess.R). Two AutoML runs on the monthly (FRED-MD) features:
#   pre2000  trained on 1982Q1-1999Q4 only = the first outer training window.
#            Its specs never saw the 2000-2019 test quarters, so re-assessing
#            them on 2000-2019 is honest.
#   full     trained on 1982Q1-2019Q4 (what you would deploy today). Its specs
#            were chosen with the test quarters, so their 2000-2019 score is
#            optimistic; reported for transparency only.
# For each run we keep the best model of each algorithm family (GLM, GBM,
# XGBoost, DRF) and its hyperparameters.
#
# Reads   data/raw/FRED-MD-2020-02.csv, FRED-QD-2020-02.csv (via 02_features_monthly.R)
# Writes  output/mlr3/
#           automl_specs.json             hyperparameters per run and family
#           automl_spec_leaderboards.csv  the two AutoML leaderboards
#           glm_h2o_fit_{pre2000,full}.csv H2O GLM fitted values, used by 06 to
#                                          check the glmnet translation
# Run     Rscript R/05_automl_specs.R   (~2 min); then 06_mlr3_reassess.R

suppressPackageStartupMessages({ library(h2o); library(data.table); library(jsonlite) })
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))
out_dir <- here::here("output", "mlr3")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

df   <- nowcast_features_monthly()
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))

h2o_start()

# Hyperparameters to keep per family (H2O parameter names)
keep <- list(
  GLM     = c("alpha", "lambda", "standardize"),
  GBM     = c("ntrees", "max_depth", "learn_rate", "sample_rate", "col_sample_rate",
              "col_sample_rate_per_tree", "min_rows", "min_split_improvement"),
  XGBoost = c("ntrees", "max_depth", "learn_rate", "sample_rate", "col_sample_rate",
              "col_sample_rate_per_tree", "min_rows", "reg_lambda", "reg_alpha", "booster"),
  DRF     = c("ntrees", "max_depth", "mtries", "min_rows", "sample_rate")
)

specs <- list(); lbs <- list()
for (run in c("pre2000", "full")) {
  tr  <- if (run == "pre2000") df[year < 2000, ] else df
  h2o.removeAll()
  hf  <- as.h2o(cbind(tr[c("y", xs)], fold = blocked_folds(nrow(tr), inner_k) - 1L))
  aml <- h2o.automl(x = xs, y = "y", training_frame = hf, fold_column = "fold",
                    max_models = max_models, exclude_algos = exclude_algos,
                    sort_metric = "RMSE", seed = seed, project_name = paste0("spec_", run))
  lb  <- as.data.table(as.data.frame(aml@leaderboard))[, .(model_id, rmse, mae)]
  lb[, family := sub("_.*", "", model_id)]
  lbs[[run]] <- cbind(run = run, lb)
  for (fam in names(keep)) {
    id <- lb[family == fam][1, model_id]
    if (is.na(id)) next
    m  <- h2o.getModel(id)
    p  <- m@allparameters[intersect(keep[[fam]], names(m@allparameters))]
    p  <- lapply(p, function(v) if (is.list(v) || length(v) > 1) v[[1]] else v)
    # AutoML GLMs search several alphas and a lambda path, so the parameter list
    # holds all candidates; the selected pair is stored in the model itself.
    if (fam == "GLM") { p$alpha <- m@model$alpha_best; p$lambda <- m@model$lambda_best }
    if (fam %in% c("GBM", "XGBoost", "DRF")) p$ntrees <- m@model$model_summary$number_of_trees[1]
    if (fam == "GLM") {  # keep H2O's fitted values to check the glmnet translation
      stopifnot(length(p$alpha) == 1, length(p$lambda) == 1)
      fwrite(data.table(row = seq_len(nrow(tr)), pred_h2o = as.vector(h2o.predict(m, hf)$predict)),
             file.path(out_dir, paste0("glm_h2o_fit_", run, ".csv")))
    }
    specs[[run]][[fam]] <- c(list(model_id = id, inner_cv_rmse = lb[model_id == id, rmse]), p)
  }
}
write_json(specs, file.path(out_dir, "automl_specs.json"), auto_unbox = TRUE, pretty = TRUE, digits = 8)
fwrite(rbindlist(lbs), file.path(out_dir, "automl_spec_leaderboards.csv"))
print(toJSON(specs, auto_unbox = TRUE, pretty = TRUE))
h2o_stop()
