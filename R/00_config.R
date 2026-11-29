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
