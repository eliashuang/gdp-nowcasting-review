# Why did AutoML nowcast +9.4% for 2008 Q1? -----------------------------------------
#
# Answers two points of Group 3's peer review (3.4, 3.5 and question 5):
#   * Does the +9.4% nowcast disappear without NONBORRES (non-borrowed reserves)? The
#     series fell below zero in January 2008, so its transformed value (change of the
#     % change, FRED-MD code 7) in the 2008 Q1 row is 21.3, while it stayed between
#     -0.15 and 0.10 in the training window.
#   * What drove the nowcast of the AutoML leader? The fold-2008 leader is a GLM, so
#     its group contributions are exact: for a linear model the Shapley value of a
#     group of columns is sum_j b_j (x_j - mean of x_j over the background), with the
#     same 9 groups and 50-quarter background as 11_interpretation.R.
# The 2008 outer fold (train 1982-2007, test the 4 quarters of 2008) is rerun three
# times with the settings of 04_automl_monthly.R: as in 04 (must reproduce 04's
# nowcasts: AutoML is deterministic here), without the NONBORRES columns, and with
# every indicator clipped to its training range.
#
# Reads   data/raw/FRED-MD-2020-02.csv, FRED-QD-2020-02.csv; data/fred_md_groups.csv
#         output/automl_monthly/predictions.csv (04, to check the rerun)
# Writes  output/review_checks/
#           automl_2008q1.csv               leader and 2008 nowcasts per run
#           automl_glm_2008q1_groups.csv    group contributions of the GLM leader, 2008 Q1
#           automl_glm_2008q1_columns.csv   the 10 largest single-column contributions
#         output/figures/review_checks/automl_glm_2008q1.png
# Run     Rscript R/13_automl_2008q1.R   (~3 min on 4 H2O threads)

suppressPackageStartupMessages({
  library(h2o); library(data.table); library(ggplot2)
})
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))

out_dir <- here::here("output", "review_checks")
fig_dir <- here::here("output", "figures", "review_checks")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

df   <- nowcast_features_monthly()
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))
Y    <- 2008
tr   <- df[year < Y, ]; te <- df[year == Y, ]
fid  <- blocked_folds(nrow(tr), inner_k)

h2o_start()
# One AutoML run on the 2008 fold, exactly as in 04 (same folds, budget and seed).
run_fold <- function(cols, te_rows, project) {
  h2o.removeAll()
  trh <- as.h2o(cbind(tr[c("y", cols)], fold = fid - 1L))
  aml <- h2o.automl(x = cols, y = "y", training_frame = trh, fold_column = "fold",
                    max_models = max_models, exclude_algos = exclude_algos,
                    sort_metric = "RMSE", seed = seed, project_name = project)
  list(leader = aml@leader, pred = as.vector(h2o.predict(aml@leader, as.h2o(te_rows[cols]))$predict))
}
no_nb <- xs[!grepl("^NONBORRES_", xs)]
te_clip <- te; te_clip[xs] <- clip_to_train(tr[xs], te[xs])

main <- run_fold(xs, te, "nowcast_m_2008")     # same project name as in 04
# Keep the main leader's coefficients and background predictions before the next runs
# clear the cluster.
glm_main <- main$leader@algorithm == "glm"
if (glm_main) {
  b  <- h2o.coef(main$leader)                  # coefficients on the original scale
  X_all <- as.matrix(df[xs]); itr <- which(year < Y)
  bg <- X_all[itr[unique(round(seq(1, length(itr), length.out = 50)))], , drop = FALSE]   # as in 11
  bg_pred <- as.vector(h2o.predict(main$leader, as.h2o(as.data.frame(bg)))$predict)
}
runs <- list(`As in 04` = main,
             `Without NONBORRES` = run_fold(no_nb, te, "check_no_nonborres"),
             `Clipped to training range` = run_fold(xs, te_clip, "check_clipped"))

# Check: the rerun reproduces 04's AutoML nowcasts for 2008
P04 <- fread(here::here("output", "automl_monthly", "predictions.csv"))[test_year == Y]
gap <- max(abs(runs$`As in 04`$pred - P04$`AutoML leader`))
summary_runs <- rbindlist(lapply(names(runs), function(r) data.table(
  run = r, leader = sub("_AutoML_[0-9]+_[0-9_]+", "", runs[[r]]$leader@model_id),
  leader_algo = runs[[r]]$leader@algorithm, quarter = te$quarter, actual = te$y, nowcast = runs[[r]]$pred)))
fwrite(cbind(summary_runs[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
             rerun_matches_04 = gap < 1e-6),
       file.path(out_dir, "automl_2008q1.csv"))
print(summary_runs[quarter == "2008 Q1"]); message("rerun vs 04, max abs difference: ", signif(gap, 3))
if (gap > 1e-6) stop("The 2008 rerun doesn't reproduce 04's nowcasts (difference ", signif(gap, 3), ")")

# --- Group contributions of the GLM leader, 2008 Q1 -----------------------------------
if (glm_main) {
  x  <- unlist(te[te$quarter == "2008 Q1", xs])
  bj <- b[xs]; bj[is.na(bj)] <- 0                       # columns the GLM dropped count as 0
  contrib <- bj * (x - colMeans(bg))                     # per column; they sum to nowcast - base
  base <- mean(bg_pred); nowcast <- runs$`As in 04`$pred[te$quarter == "2008 Q1"]
  stopifnot(abs(sum(contrib) - (nowcast - base)) < 1e-6)   # exact for a linear model
  col_group <- fred_md_group_of(xs)
  G <- data.table(group = col_group, contrib = contrib)[, .(phi = sum(contrib)), by = group]
  G <- G[match(fred_md_group_order, group)][, `:=`(base = base, nowcast = nowcast, actual = te$y[te$quarter == "2008 Q1"])]
  fwrite(G[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)],
         file.path(out_dir, "automl_glm_2008q1_groups.csv"))
  top <- data.table(column = xs, group = col_group, coef = bj, value = x, background_mean = colMeans(bg),
                    contrib = contrib)[order(-abs(contrib))][1:10]
  fwrite(top[, lapply(.SD, function(v) if (is.numeric(v)) signif(v, 4) else v)],
         file.path(out_dir, "automl_glm_2008q1_columns.csv"))
  print(G); print(top)

  G[, group := factor(group, levels = rev(fred_md_group_order))]
  p <- ggplot(G, aes(phi, group, fill = phi > 0)) +
    geom_vline(xintercept = 0, colour = "#c2c2c2", linewidth = .4) +
    geom_col(width = .7) +
    geom_text(data = G[abs(phi) >= .05], aes(label = sprintf("%+.1f", phi), hjust = ifelse(phi > 0, -.15, 1.15)),
              size = 3, colour = "#666666") +
    scale_fill_manual(values = c(`TRUE` = "#257de0", `FALSE` = "#ec4647"), guide = "none") +
    scale_x_continuous(expand = expansion(mult = .25)) +
    labs(x = "Contribution to the nowcast (pp)", y = NULL,
         title = sprintf("AutoML's GLM, 2008 Q1: nowcast %+.1f = average %+.1f %+.1f;  actual %.1f",
                         nowcast, base, nowcast - base, te$y[te$quarter == "2008 Q1"]),
         subtitle = sprintf("Exact group contributions of the linear leader (trained on 1982-2007). Largest single column: %s (%+.1f)",
                            top$column[1], top$contrib[1]),
         caption = "Same groups and 50-quarter background as the Shapley values in 11_interpretation.R.") +
    theme_minimal(base_size = 10) +
    theme(panel.grid.minor = element_blank(), plot.title.position = "plot",
          plot.caption = element_text(hjust = 0, colour = "#666666"))
  ggsave(file.path(fig_dir, "automl_glm_2008q1.png"), p, width = 8, height = 4.2, dpi = 200, bg = "white")
} else {
  message("The fold-2008 leader is not a GLM (", main$leader@algorithm, "); no exact group contributions.")
}
rm(runs, main)   # H2O models inside lists, which h2o_stop() does not look into
h2o_stop()
