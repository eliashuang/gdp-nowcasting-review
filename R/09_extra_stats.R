# Extra statistics quoted in the proposal, computed from saved predictions -------
#
# No model is refitted here: everything comes from the CSVs the experiments saved.
#
# Reads   output/automl_{quarterly,monthly}/{predictions,folds}.csv   (03, 04)
#         output/mlr3/mlr3_predictions.csv                  (06)
#         data/raw/FRED-QD-2020-02.csv, FRED-MD-2020-02.csv                 (for the data facts)
# Writes  output/extra_stats/
#           model_stats.csv     RMSE, MAE, crisis/calm split and DM tests per model
#           automl_by_year.csv  AutoML's inner-CV RMSE next to its outer RMSE, per test year
#           mlr3_crisis.csv     nowcasts of the frozen mlr3 specs in four crisis quarters
#           data_facts.csv      sample sizes, predictor counts and correlations
# Run     Rscript R/09_extra_stats.R   (seconds; after 03, 04 and 06)

suppressPackageStartupMessages(library(data.table))
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))
out_dir <- here::here("output", "extra_stats")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# 1. Model statistics, both predictor sets. Crisis = 2008-09 (8 quarters); 2008Q1 is
#    the single worst quarter for AutoML, so RMSE without it is reported too.
stats <- rbindlist(lapply(c("automl_monthly", "automl_quarterly"), function(run) {
  P <- fread(here::here("output", run, "predictions.csv"))
  ms <- setdiff(names(P), c("quarter", "test_year", "actual", "AutoML best single"))
  E <- P[, lapply(.SD, function(p) p - actual), .SDcols = ms]
  g <- P$test_year %in% 2008:2009; worst <- P$quarter == "2008 Q1"
  best <- ms[which.min(sapply(E, rmse))]
  rbindlist(lapply(ms, function(m) data.table(
    run = run, model = m, rmse = rmse(E[[m]]), mae = mean(abs(E[[m]])),
    rmse_crisis = rmse(E[[m]][g]), rmse_calm = rmse(E[[m]][!g]),
    sse_share_crisis = sum(E[[m]][g]^2) / sum(E[[m]]^2),
    rmse_without_2008Q1 = rmse(E[[m]][!worst]),
    dm_vs_ar = dm_t(E[["AR(1)"]], E[[m]]), dm_vs_ar_calm = dm_t(E[["AR(1)"]][!g], E[[m]][!g]),
    best_model = best, dm_best_vs_this = dm_t(E[[m]], E[[best]]))))
}))
fwrite(stats[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)],
       file.path(out_dir, "model_stats.csv"))

# 2. AutoML: inner-CV RMSE (what AutoML ranked on) against outer RMSE (what happened)
#    for each test year: shows whether the inner CV predicted out-of-sample accuracy.
by_year <- rbindlist(lapply(c("automl_monthly", "automl_quarterly"), function(run) {
  P <- fread(here::here("output", run, "predictions.csv"))
  Fo <- fread(here::here("output", run, "folds.csv"))
  o <- P[, .(outer_rmse = rmse(`AutoML leader` - actual)), by = test_year]
  cbind(run = run, merge(Fo[, .(test_year, n_train, leader_algo, leader_inner_rmse, minutes)], o, by = "test_year"))
}))
fwrite(by_year, file.path(out_dir, "automl_by_year.csv"))

# 3. Nowcasts of the frozen mlr3 specifications in the crisis quarters
M <- fread(here::here("output", "mlr3", "mlr3_predictions.csv"))
fwrite(dcast(M[quarter %in% c("2008 Q1", "2008 Q4", "2009 Q1", "2009 Q4")],
             learner_id ~ quarter, value.var = "response"), file.path(out_dir, "mlr3_crisis.csv"))

# 4. Data facts for the proposal's Data section. Correlations are between the
#    monthly predictor columns (_r0/_r1/_r2), over all pairs.
q <- nowcast_features(); m <- nowcast_features_monthly()
k <- grep("_r[0-2]$", names(m)); cc <- abs(cor(m[k])); cc <- cc[upper.tri(cc)]
raw <- read_fred_md(here::here("data", "raw", "FRED-MD-2020-02.csv"))
fwrite(data.table(
  fact = c("quarters", "raw monthly series", "monthly series kept", "monthly predictors",
           "quarterly predictors (without lagged GDP growth)", "share of pairs |r| > 0.5",
           "share of pairs |r| > 0.8", "median |r|", "target sd"),
  value = c(nrow(m), ncol(raw$x), length(k) / 3, length(k), ncol(q) - 3,
            mean(cc > .5), mean(cc > .8), median(cc), sd(m$y))), file.path(out_dir, "data_facts.csv"))
