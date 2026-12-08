# GDP nowcasting: figures from one nested AutoML run ---------------------------
#
# Run     Rscript R/08_run_figures.R [run]     (seconds; after 03 or 04)
#           run = automl_quarterly          quarterly FRED-QD predictors (default, from 03)
#                 automl_monthly  monthly FRED-MD predictors (from 04)
# Reads   output/<run>/{summary,predictions,folds,varimp_full}.csv
# Writes  output/figures/<run>/
#           rmse_outer.png       outer-loop RMSE by model
#           nowcasts.png         nowcasts of AR(1), LASSO and AutoML vs actual GDP growth
#           leader_per_fold.png  which algorithm AutoML picked in each outer fold
#           rmse_by_year.png     spread of each model's RMSE over the 20 test years
#           varimp_full.png      top-15 predictors of the full-sample model (if saved)

suppressPackageStartupMessages({ library(data.table); library(ggplot2) })
args    <- commandArgs(trailingOnly = TRUE)
run     <- if (length(args)) args[1] else "automl_quarterly"
out_dir <- here::here("output", run)
fig_dir <- here::here("output", "figures", run)   # same folder name as the results
data_lab <- if (grepl("monthly", run)) "monthly FRED-MD, blocked + realigned" else "quarterly FRED-QD"
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

S <- fread(file.path(out_dir, "summary.csv"))
P <- fread(file.path(out_dir, "predictions.csv"))
Fo <- fread(file.path(out_dir, "folds.csv"))
theme_set(theme_minimal(base_size = 11))

# 1. Outer-loop RMSE by model
S[, model := factor(model, levels = rev(model))]
S[, grp := fifelse(grepl("AutoML", model), "H2O AutoML", "Baseline")]
p1 <- ggplot(S, aes(rmse, model, fill = grp)) + geom_col(width = .65) +
  geom_text(aes(label = sprintf("%.2f", rmse)), hjust = -.15, size = 3.4) +
  scale_fill_manual(values = c("H2O AutoML" = "#2a6fdb", Baseline = "#9aa5b1"), name = NULL) +
  scale_x_continuous(expand = expansion(mult = c(0, .12))) +
  labs(x = "Outer-loop RMSE (pp, annualised), 2000Q1-2019Q4", y = NULL,
       title = "Nowcast accuracy, expanding window, 80 quarters", subtitle = paste("Predictors:", data_lab)) +
  theme(legend.position = "bottom")
ggsave(file.path(fig_dir, "rmse_outer.png"), p1, width = 7, height = 4, dpi = 200)

# 2. Nowcasts vs actual
L <- melt(P[, .(quarter, actual, `AR(1)`, LASSO, `AutoML leader`)], id.vars = "quarter")
# "2001 Q3" -> 2001-08-15, the middle of the quarter
L[, date := as.Date(paste0(substr(quarter, 1, 4), "-", (as.integer(substr(quarter, 7, 7)) - 1) * 3 + 2, "-15"))]
p2 <- ggplot(L, aes(date, value, colour = variable, linewidth = variable)) + geom_line() +
  scale_colour_manual(values = c(actual = "black", `AR(1)` = "#9aa5b1", LASSO = "#e07b39", `AutoML leader` = "#2a6fdb"),
                      labels = c(actual = "Actual"), name = NULL) +
  scale_linewidth_manual(values = c(actual = .8, `AR(1)` = .5, LASSO = .6, `AutoML leader` = .6), guide = "none") +
  labs(x = NULL, y = "Real GDP growth, % q/q annualised", title = paste0("Out-of-sample nowcasts (", data_lab, ")")) +
  theme(legend.position = "bottom")
ggsave(file.path(fig_dir, "nowcasts.png"), p2, width = 8, height = 4, dpi = 200)

# 3. Which algorithm AutoML picked in each outer fold
Fo[, algo := factor(leader_algo)]
p3 <- ggplot(Fo, aes(test_year, leader_inner_rmse, fill = algo)) + geom_col(width = .8) +
  labs(x = "Outer fold (test year)", y = "Leader's inner-CV RMSE", fill = "Leader",
       title = "AutoML leader per outer fold") + theme(legend.position = "bottom")
ggsave(file.path(fig_dir, "leader_per_fold.png"), p3, width = 7, height = 3.6, dpi = 200)

# 4. Spread over the test years (peer review 3.1): one RMSE per model and test year
#    (4 quarters each). Overlapping boxes = the ranking rests on a few years.
Y <- melt(P[, c("test_year", "actual", as.character(S$model)), with = FALSE],
          id.vars = c("test_year", "actual"), variable.name = "model")
Y <- Y[, .(rmse = sqrt(mean((value - actual)^2))), by = .(model, test_year)]
Y[, model := factor(model, levels = levels(S$model))]
p5 <- ggplot(Y, aes(rmse, model)) +
  geom_boxplot(width = .55, outlier.shape = NA, fill = "#dbe7f8", colour = "#2a6fdb") +
  geom_point(size = 1.1, alpha = .55, colour = "#2a6fdb", position = position_jitter(height = .12, seed = 1)) +
  geom_text(data = Y[rmse > 6], aes(label = test_year), size = 2.6, vjust = -.8, colour = "grey40") +
  labs(x = "RMSE within one test year (pp, annualised; 4 nowcasts)", y = NULL,
       title = "How much the ranking depends on single years",
       subtitle = paste0("One dot per model and test year, 2000-2019\nPredictors: ", data_lab)) +
  theme(plot.title.position = "plot")
ggsave(file.path(fig_dir, "rmse_by_year.png"), p5, width = 7, height = 4.4, dpi = 200)

# 5. Variable importance of the best single model on the full sample
vf <- file.path(out_dir, "varimp_full.csv")
if (file.exists(vf)) {
  V <- fread(vf)[1:15]
  V[, variable := factor(variable, levels = rev(variable))]
  p4 <- ggplot(V, aes(scaled_importance, variable)) + geom_col(fill = "#2a6fdb", width = .65) +
    labs(x = "Scaled importance", y = NULL, title = paste("Top predictors:", sub("_AutoML.*", "", V$model[1])))
  ggsave(file.path(fig_dir, "varimp_full.png"), p4, width = 6, height = 4.2, dpi = 200)
}
