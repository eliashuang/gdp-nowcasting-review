# Shared settings, sourced by every script in R/ ------------------------------------
# Change settings here, not in the individual scripts, so all runs stay comparable.
# The shared functions are in 00_helpers.R (source this file first).
#
# Machine-specific overrides (memory, threads) go in your own ~/.Rprofile or at the
# top of an R session, e.g.  options(nowcast.mem = "12g")

seed       <- 2026
max_models <- 15        # AutoML models per run; a model count (not a time budget) keeps runs reproducible
inner_k    <- 5         # contiguous inner CV blocks

# DeepLearning: slow, non-reproducible and weak on ~100 rows.
# XGBoost is INCLUDED. H2O ships no XGBoost backend on Windows, so the AutoML
# scripts need Linux or macOS (or WSL / Docker on Windows); h2o_start() stops with
# an error instead of silently running a smaller set of models. Results before
# 2026-11-29 were produced on Windows without XGBoost (original project repository).
exclude_algos <- c("DeepLearning")

# Benchmarks (used by 03, 04, 07 and refit identically in 11)
enet_alphas <- c(.1, .25, .5, .75, .9)   # elastic-net alpha grid; best by inner-CV error
rf_trees    <- 500                       # random forest: number of trees,
rf_min_node <- 5                         #   minimum node size; mtry = p/3

# Robustness checks suggested in Group 3's peer review (12_review_checks.R, 13 and
# 04 run with "clip"). They were chosen after the 2000-2019 results were known, so
# they are reported as checks next to the main results, not as the main spec.
clip_exclude     <- "GDP_growth_L1"                  # not clipped: lagged target, not an indicator
enet_alphas_wide <- c(.01, .025, .05, enet_alphas)   # alpha grid extended below 0.1
rf_grid <- expand.grid(mtry_share = c(.1, 1/3, .5),  # random forest tuning grid: mtry as a
                       min_node   = c(3, 5, 10))     #   share of the predictors x min node size
forward_val_quarters <- 20                           # forward validation: last 5 years of the window
covid_quarters <- 2020:2021                          # COVID years: left out of training in 07 "nocovid"

# Tuned mlr3 learners (06_mlr3_reassess.R): grid search on the blocked inner folds,
# nested in the expanding-window outer folds. Every grid row is tried.
mlr3_grid_glmnet <- expand.grid(alpha = c(0, .1, .25, .5, .75, .9, 1),   # 0 = ridge, 1 = LASSO
                                s     = 10^seq(-2, 1, length.out = 10))  # lambda (penalty)
mlr3_grid_xgb <- expand.grid(nrounds = c(100, 300), max_depth = c(2, 4),  # boosting; no row/column
                             eta = c(.05, .1))                           #   subsampling -> deterministic
# random forest: rf_grid above (mtry share x min node size), 500 trees
