# Check that H2O AutoML (with XGBoost) is reproducible on this machine -----------
#
# Runs one outer fold of the quarterly experiment (default: test year 2001) twice,
# at the same time, on two separate H2O clusters, with the settings from
# R/00_config.R. Then checks that
#   1. XGBoost models are in the leaderboard (the backend works),
#   2. both runs give the same leaderboard (model types, order, inner-CV RMSE)
#      and the same nowcasts (to 1e-8),
#   3. the leader's inner-CV RMSE equals the committed one in
#      output/automl_quarterly/folds.csv (this machine reproduces the published run),
#   4. no "No active connection" errors appear at shutdown.
# Because the two runs are simultaneous, (2) also shows that running experiments
# in parallel (run_all.R --parallel) doesn't change results.
#
# Run     Rscript tests/check_reproducibility.R [test_year]   (~1-2 min)
# Exit    0 = all checks pass, 1 = a check failed (details printed)
# Needs   Linux or macOS (forking, and H2O's XGBoost backend)

args <- commandArgs(trailingOnly = TRUE)

# --- child mode: fit one fold and save leaderboard + nowcasts ---------------------
if (length(args) >= 1 && args[1] == "--child") {
  Y <- as.integer(args[2]); out <- args[3]
  suppressPackageStartupMessages({ library(h2o); library(data.table) })
  source(here::here("R", "00_config.R")); source(here::here("R", "00_helpers.R"))
  source(here::here("R", "01_features_quarterly.R"))
  df <- nowcast_features(); year <- as.integer(substr(df$quarter, 1, 4))
  xs <- setdiff(names(df), c("quarter", "y"))
  tr <- df[year < Y, ]; te <- df[year == Y, ]
  h2o_start()
  trh <- as.h2o(cbind(tr[c("y", xs)], fold = blocked_folds(nrow(tr), inner_k) - 1L))
  teh <- as.h2o(te[xs])
  aml <- h2o.automl(x = xs, y = "y", training_frame = trh, fold_column = "fold",
                    max_models = max_models, exclude_algos = exclude_algos,
                    sort_metric = "RMSE", seed = seed, project_name = paste0("check_", Y))
  lb <- as.data.table(as.data.frame(aml@leaderboard))
  # Model ids contain a timestamp, so compare them without it
  lb[, model := sub("_AutoML_[0-9]+_[0-9_]+", "", model_id)]
  lb[, pred := list(lapply(model_id, function(id) as.vector(h2o.predict(h2o.getModel(id), teh)$predict)))]
  saveRDS(lb[, .(model, rmse, pred)], out)
  h2o_stop()
  quit(save = "no")
}

# --- parent mode: launch two runs in parallel and compare -------------------------
Y <- if (length(args)) as.integer(args[1]) else 2001L
tmp <- tempfile("repro_"); dir.create(tmp)
rscript <- file.path(R.home("bin"), "Rscript")
self <- here::here("tests", "check_reproducibility.R")
message("Running test year ", Y, " twice in parallel (two H2O clusters) ...")
st <- parallel::mclapply(1:2, function(i) {
  log <- file.path(tmp, paste0("run", i, ".log"))
  system2(rscript, c(self, "--child", Y, file.path(tmp, paste0("run", i, ".rds"))),
          stdout = log, stderr = log, env = c(paste0("NOWCAST_PORT=", 54421 + 10 * i), "NOWCAST_MEM=4g"))
}, mc.cores = 2)

ok <- TRUE
check <- function(cond, msg) {
  message(if (cond) "PASS  " else "FAIL  ", msg)
  if (!cond) ok <<- FALSE
}
check(all(unlist(st) == 0), "both runs finished without error")
if (ok) {
  a <- readRDS(file.path(tmp, "run1.rds")); b <- readRDS(file.path(tmp, "run2.rds"))
  check(any(grepl("^XGBoost", a$model)),
        sprintf("XGBoost in the leaderboard (%d of %d models)", sum(grepl("^XGBoost", a$model)), nrow(a)))
  check(identical(a$model, b$model), "same models in the same leaderboard order")
  check(isTRUE(all.equal(a$rmse, b$rmse, tolerance = 1e-10)), "same inner-CV RMSE for every model")
  d <- max(abs(unlist(a$pred) - unlist(b$pred)))
  check(d < 1e-8, sprintf("same nowcasts for every model (max abs difference %.1e)", d))
  message("      leader: ", a$model[1], ", inner-CV RMSE ", signif(a$rmse[1], 6))
  committed <- here::here("output", "automl_quarterly", "folds.csv")
  ref <- if (file.exists(committed)) data.table::fread(committed)[test_year == Y, leader_inner_rmse]
  if (length(ref) == 1) {
    check(abs(a$rmse[1] - ref) < 1e-8,
          sprintf("leader's inner-CV RMSE matches the committed results (%.6f vs %.6f)", a$rmse[1], ref))
  } else message("SKIP  no committed result for ", Y, " in output/automl_quarterly/folds.csv")
}
logs <- unlist(lapply(file.path(tmp, c("run1.log", "run2.log")), readLines))
check(!any(grepl("No active connection", logs)), "clean H2O shutdown (no connection errors)")
if (!ok) message("Logs: ", tmp)
quit(save = "no", status = if (ok) 0 else 1)
