# Re-assess the AutoML-suggested specifications with mlr3 ----------------------
# Takes the hyperparameters H2O AutoML chose (05_automl_specs.R), re-implements
# them as ordinary mlr3 learners (glmnet, xgboost, ranger), and evaluates them
# with an mlr3 benchmark on the same expanding-window outer folds
# (train on all quarters before year Y, test on year Y, Y = 2000..2019).
#
# Two sets of specs:
#   pre2000  chosen by AutoML on 1982-1999 only -> honest out-of-sample test
#   full     chosen by AutoML on 1982-2019      -> optimistic (spec saw the test
#            quarters); shown only to quantify that optimism
# The hyperparameters are frozen; only the model parameters are refit in each
# outer fold, so no tuning happens on test data.
#
# Next to the frozen specs, the same three model families are TUNED in mlr3 by grid
# search (mlr3tuning AutoTuner, grids in 00_config.R): in every outer fold the grid
# is scored on blocked inner folds of the training window only (contiguous blocks in
# time order, as everywhere else in the project), the best setting is refit on the
# whole training window and nowcasts the test year. This is nested resampling, so
# the tuned learners' outer RMSE is honest.
#
# Reads   output/mlr3/automl_specs.json, glm_h2o_fit_*.csv   (05)
#         data/raw/FRED-MD-2020-02.csv, FRED-QD-2020-02.csv                  (via 04)
# Writes  output/mlr3/
#           glm_translation_check.csv  GLM translation vs H2O's fitted values
#           mlr3_benchmark.csv         pooled RMSE, MAE, crisis/calm RMSE, DM vs AR(1)
#           mlr3_predictions.csv       every outer-fold nowcast, per learner
#           mlr3_tuning_choices.csv    the grid setting chosen in each outer fold
#         output/figures/mlr3/rmse_mlr3.png
# Run     Rscript R/06_mlr3_reassess.R   (~5 min on 32 cores; after 05)

suppressPackageStartupMessages({
  library(mlr3); library(mlr3learners); library(mlr3tuning); library(paradox); library(data.table)
  library(jsonlite); library(R6)
})
lgr::get_logger("mlr3")$set_threshold("warn")
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))
out_dir <- here::here("output", "mlr3")
specs   <- fromJSON(file.path(out_dir, "automl_specs.json"))
set.seed(seed)

df   <- nowcast_features_monthly()
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))
dat  <- df[c("y", xs)]

task    <- as_task_regr(dat, target = "y", id = "gdp_monthly")
task_ar <- as_task_regr(dat[c("y", "GDP_growth_L1")], target = "y", id = "gdp_ar1")

# Outer resampling: expanding window, refit once a year (same as the H2O runs)
test_years <- 2000:2019
outer <- rsmp("custom")
outer$instantiate(task,
  train_sets = lapply(test_years, function(Y) which(year <  Y)),
  test_sets  = lapply(test_years, function(Y) which(year == Y)))

# --- H2O GLM spec as an mlr3 learner -------------------------------------------
# glmnet standardises y internally, which rescales the L2 part of the penalty but
# not the L1 part. The equivalent glmnet penalty is therefore
#   l1 = lambda_h2o * alpha,  l2 = lambda_h2o * (1 - alpha) * sd(y_train),
#   lambda = l1 + l2,  alpha = l1 / (l1 + l2)
# (for ridge this reduces to lambda_h2o * sd(y)). glm_translation_check.csv
# reports the difference from H2O's own fitted values.
LearnerRegrH2oGlm <- R6Class("LearnerRegrH2oGlm", inherit = LearnerRegr,
  public = list(initialize = function() {
    super$initialize(id = "regr.h2o_glm_spec", feature_types = c("numeric", "integer"),
      predict_types = "response", packages = "glmnet",
      param_set = ps(alpha = p_dbl(0, 1), lambda_h2o = p_dbl(0)))
  }),
  private = list(
    .train = function(task) {
      pv <- self$param_set$get_values()
      y  <- task$truth(); sdy <- sqrt(mean((y - mean(y))^2))
      l1 <- pv$lambda_h2o * pv$alpha; l2 <- pv$lambda_h2o * (1 - pv$alpha) * sdy
      lam <- l1 + l2   # fit a path ending at lam; glmnet advises against a single lambda
      glmnet::glmnet(as.matrix(task$data(cols = task$feature_names)), y, alpha = l1 / lam,
                     lambda = lam * 10^seq(2, 0, length.out = 50), standardize = TRUE,
                     control = list(thresh = 1e-12, maxit = 1e6))
    },
    .predict = function(task) {
      X <- as.matrix(task$data(cols = task$feature_names))
      list(response = as.vector(predict(self$model, X, s = min(self$model$lambda))))
    }))

# Turn one set of AutoML specs (a list with optional GLM/GBM/XGBoost/DRF entries,
# as stored in automl_specs.json) into mlr3 learners with those hyperparameters
# frozen. tag ends up in the learner ids, e.g. "GLM (alpha=0) [spec 1982-99]".
make_learners <- function(s, tag) {
  p <- length(xs); L <- list()
  if (!is.null(s$GLM)) {
    L$glm <- LearnerRegrH2oGlm$new()
    L$glm$param_set$set_values(alpha = s$GLM$alpha, lambda_h2o = s$GLM$lambda)
    L$glm$id <- sprintf("GLM (alpha=%g) [%s]", s$GLM$alpha, tag)
  }
  if (!is.null(s$GBM)) {   # H2O GBM -> xgboost (no L1/L2 penalty, like H2O GBM)
    g <- s$GBM
    L$gbm <- lrn("regr.xgboost", booster = "gbtree", nrounds = g$ntrees, max_depth = g$max_depth, eta = g$learn_rate,
                 subsample = g$sample_rate, colsample_bynode = g$col_sample_rate,
                 colsample_bytree = g$col_sample_rate_per_tree, min_child_weight = g$min_rows,
                 lambda = 0, alpha = 0, nthread = 4)
    L$gbm$id <- sprintf("GBM (depth %d, %d trees) [%s]", g$max_depth, g$ntrees, tag)
  }
  # H2O XGBoost -> xgboost. Same library underneath, but H2O's names differ:
  # col_sample_rate = colsample_bylevel (per tree level, not per split as in H2O
  # GBM), col_sample_rate_per_tree = colsample_bytree, min_rows = min_child_weight,
  # reg_lambda/reg_alpha = lambda/alpha. Only the gbtree booster is translated: a
  # dart spec would also need dart's drop-out settings (not extracted by 05), and
  # mlr3 accepts colsample_bylevel only with gbtree.
  if (!is.null(s$XGBoost) && !identical(s$XGBoost$booster, "gbtree")) {
    message("XGBoost spec [", tag, "] uses booster '", s$XGBoost$booster,
            "'; only gbtree is translated, so it is left out of the mlr3 benchmark.")
  } else if (!is.null(s$XGBoost)) {
    g <- s$XGBoost
    L$xgb <- lrn("regr.xgboost", booster = g$booster, nrounds = g$ntrees, max_depth = g$max_depth, eta = g$learn_rate,
                 subsample = g$sample_rate, colsample_bylevel = g$col_sample_rate,
                 colsample_bytree = g$col_sample_rate_per_tree, min_child_weight = g$min_rows,
                 lambda = g$reg_lambda, alpha = g$reg_alpha, nthread = 4)
    L$xgb$id <- sprintf("XGBoost (depth %d, %d trees) [%s]", g$max_depth, g$ntrees, tag)
  }
  if (!is.null(s$DRF)) {   # H2O DRF -> ranger; mtries = -1 means p/3 for regression
    g <- s$DRF
    L$drf <- lrn("regr.ranger", num.trees = g$ntrees, mtry = max(1, floor(p / 3)),
                 min.node.size = g$min_rows, max.depth = g$max_depth,
                 sample.fraction = g$sample_rate, replace = FALSE, num.threads = 4, seed = seed)
    L$drf$id <- sprintf("Random forest (%d trees) [%s]", g$ntrees, tag)
  }
  L
}

# Check the GLM translation: refit on the same rows as H2O and compare fitted values
chk <- rbindlist(lapply(names(specs), function(run) {
  f <- file.path(out_dir, paste0("glm_h2o_fit_", run, ".csv"))
  if (is.null(specs[[run]]$GLM) || !file.exists(f)) return(NULL)
  h <- fread(f); t_run <- task$clone()$filter(h$row)
  l <- make_learners(specs[[run]]["GLM"], run)$glm
  l$train(t_run)
  d <- l$predict(t_run)$response - h$pred_h2o
  data.table(run = run, alpha = specs[[run]]$GLM$alpha, lambda_h2o = specs[[run]]$GLM$lambda,
             mean_abs_diff = mean(abs(d)), max_abs_diff = max(abs(d)))
}))
fwrite(chk, file.path(out_dir, "glm_translation_check.csv")); print(chk)

lrn_mean <- lrn("regr.featureless"); lrn_mean$id <- "Mean"
lrn_ar   <- lrn("regr.lm");          lrn_ar$id   <- "AR(1)"
L_pre  <- make_learners(specs$pre2000, "spec 1982-99")
L_full <- make_learners(specs$full,    "spec 1982-2019")

design <- rbind(
  data.table(task = list(task),    learner = c(list(lrn_mean), unname(L_pre), unname(L_full)), resampling = list(outer)),
  data.table(task = list(task_ar), learner = list(lrn_ar), resampling = list(outer)))
bmr <- benchmark(design, store_models = FALSE)

# --- Learners tuned by grid search, nested in the outer folds -------------------------
# Inner resampling: contiguous blocks in time order (mlr3's own "cv" shuffles rows).
# The task's rows are in time order, so sorting the row ids keeps the time order.
ResamplingBlockedCV <- R6Class("ResamplingBlockedCV", inherit = Resampling,
  public = list(initialize = function() {
    ps <- ps(folds = p_int(2L, tags = "required")); ps$set_values(folds = inner_k)
    super$initialize(id = "blocked_cv", param_set = ps, label = "Blocked CV (time order)")
  }),
  active = list(iters = function(rhs) as.integer(self$param_set$values$folds)),
  private = list(
    .sample = function(ids, ...) {   # same blocks as blocked_folds() in 00_helpers.R, written
      ids <- sort(ids)                 # out here because parallel workers don't have that function
      k <- self$param_set$values$folds; n <- length(ids)
      data.table(row_id = ids, fold = as.integer(ceiling(seq_len(n) / (n / k))), key = "fold")
    },
    .get_train = function(i) self$instance[!list(i), "row_id", on = "fold"][[1L]],
    .get_test  = function(i) self$instance[list(i), "row_id", on = "fold"][[1L]],
    .combine   = function(instances) rbindlist(instances, use.names = TRUE),
    deep_clone = function(name, value) switch(name, instance = copy(value),
                                              .param_set = value$clone(deep = TRUE), value)))

# Wrap a learner in an AutoTuner that tries every row of grid (a grid search) on the
# blocked inner folds and refits the best one on the whole training window.
tuned <- function(learner, space, grid, id) {
  at <- auto_tuner(tuner = tnr("design_points", design = as.data.table(grid)), learner = learner,
                   resampling = ResamplingBlockedCV$new(), measure = msr("regr.mse"),
                   search_space = space, terminator = trm("none"))
  at$id <- id
  at
}
L_tuned <- list(
  tuned(lrn("regr.glmnet"), ps(alpha = p_dbl(0, 1), s = p_dbl(0)), mlr3_grid_glmnet,
        "GLM (alpha, lambda) [tuned in mlr3]"),
  tuned(lrn("regr.xgboost", booster = "gbtree", subsample = 1, colsample_bytree = 1, nthread = 4),
        ps(nrounds = p_int(1), max_depth = p_int(1), eta = p_dbl(0, 1)),
        transform(mlr3_grid_xgb, nrounds = as.integer(nrounds), max_depth = as.integer(max_depth)),
        "XGBoost [tuned in mlr3]"),
  tuned(lrn("regr.ranger", num.trees = rf_trees, seed = seed, num.threads = 4),
        ps(mtry.ratio = p_dbl(0, 1), min.node.size = p_int(1)),
        data.frame(mtry.ratio = rf_grid$mtry_share, min.node.size = as.integer(rf_grid$min_node)),
        "Random forest [tuned in mlr3]"))
message("Tuning ", length(L_tuned), " learners by grid search in ", length(test_years), " outer folds ...")
# Outer folds in parallel, in separate R sessions ("multisession"): forked workers
# ("multicore") hang once xgboost's OpenMP threads have started in this session.
future::plan("multisession", workers = n_workers())
bmr_tuned <- benchmark(data.table(task = list(task), learner = L_tuned, resampling = list(outer)),
                       store_models = TRUE)
future::plan("sequential")
choices <- as.data.table(extract_inner_tuning_results(bmr_tuned))
choices[, test_year := test_years[iteration]]
keep_cols <- intersect(c("learner_id", "test_year", "alpha", "s", "nrounds", "max_depth", "eta",
                         "mtry.ratio", "min.node.size", "regr.mse"), names(choices))
fwrite(choices[, ..keep_cols][, lapply(.SD, function(v) if (is.numeric(v)) signif(v, 4) else v)],
       file.path(out_dir, "mlr3_tuning_choices.csv"))
bmr$combine(bmr_tuned)

# Pooled ("micro") RMSE over the 80 outer test quarters, like the H2O analysis
rmse_micro <- msr("regr.rmse", average = "micro"); rmse_micro$id <- "rmse"
mae_micro  <- msr("regr.mae",  average = "micro"); mae_micro$id  <- "mae"
res <- bmr$aggregate(list(rmse_micro, mae_micro))[, .(learner_id, rmse, mae)]

# Per-quarter predictions for DM tests (dm_t() from 00_helpers.R) and the
# crisis (2008-09) / calm split
preds <- rbindlist(lapply(seq_len(nrow(res)), function(i) {
  rr <- bmr$resample_result(i)
  p  <- as.data.table(rr$prediction())
  data.table(learner_id = rr$learner$id, row_ids = p$row_ids, truth = p$truth, response = p$response)
}))
preds[, quarter := df$quarter[row_ids]]
ar_err <- preds[learner_id == "AR(1)", .(row_ids, e_ar = response - truth)]
preds  <- merge(preds, ar_err, by = "row_ids")
gfc    <- as.integer(substr(preds$quarter, 1, 4)) %in% 2008:2009
preds[, gfc := gfc]
stats <- preds[, {
  e <- response - truth
  .(rmse_gfc = rmse(e[gfc]), rmse_calm = rmse(e[!gfc]), dm_vs_ar = dm_t(e_ar, e))
}, by = learner_id]
res <- merge(res, stats, by = "learner_id")
res[, rel_ar := rmse / res[learner_id == "AR(1)", rmse]]
res <- res[order(rmse)]
fwrite(res[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
       file.path(out_dir, "mlr3_benchmark.csv"))
fwrite(preds[, .(learner_id, quarter, truth = round(truth, 3), response = round(response, 3))],
       file.path(out_dir, "mlr3_predictions.csv"))
print(res)

# Figure: outer-loop RMSE of the mlr3 re-implementations
suppressPackageStartupMessages(library(ggplot2))
fig_dir <- here::here("output", "figures", "mlr3")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
R <- copy(res)[, learner_id := factor(learner_id, levels = rev(learner_id))]
R[, spec := fcase(grepl("1982-99", learner_id),   "AutoML spec, chosen on 1982-99 (honest)",
                  grepl("1982-2019", learner_id), "AutoML spec, chosen on 1982-2019 (optimistic)",
                  grepl("tuned", learner_id),     "Tuned in mlr3 by grid search (nested, honest)",
                  default = "Benchmark")]
p <- ggplot(R, aes(rmse, learner_id, fill = spec)) + geom_col(width = .65) +
  geom_text(aes(label = sprintf("%.2f", rmse)), hjust = -.15, size = 3.3) +
  scale_fill_manual(values = c("AutoML spec, chosen on 1982-99 (honest)" = "#2a6fdb",
                               "AutoML spec, chosen on 1982-2019 (optimistic)" = "#9fc0f0",
                               "Tuned in mlr3 by grid search (nested, honest)" = "#f47230",
                               Benchmark = "#9aa5b1"), name = NULL) +
  scale_x_continuous(expand = expansion(mult = c(0, .12))) +
  labs(x = "Outer-loop RMSE (pp, annualised), 2000Q1-2019Q4", y = NULL,
       title = "AutoML specifications re-assessed in mlr3, and learners tuned in mlr3",
       subtitle = "Monthly FRED-MD, expanding window. AutoML specs: hyperparameters frozen; tuned: grid search per fold") +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom", legend.direction = "vertical", plot.title.position = "plot")
ggsave(file.path(fig_dir, "rmse_mlr3.png"), p, width = 7.5, height = 5.4, dpi = 200)
