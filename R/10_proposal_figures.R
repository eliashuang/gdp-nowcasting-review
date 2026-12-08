# Figures 1-3 of the proposal, drawn from the saved results ----------------------
#
# Reads   output/extra_stats/model_stats.csv          (09_extra_stats.R)
#         output/automl_monthly/predictions.csv (04_automl_monthly.R)
#         output/mlr3/mlr3_predictions.csv      (06_mlr3_reassess.R)
# Writes  output/figures/proposal/f1.png  outer-loop RMSE by model, monthly predictors
#         output/figures/proposal/f2.png  nowcasts vs actual GDP growth, 2000-2019
#         output/figures/proposal/f3.png  RMSE of AutoML's specs re-assessed in mlr3
# Run     Rscript R/10_proposal_figures.R   (seconds; after 04, 06 and 09)
#
# Sized for an A4 page (6.27 in wide) in Times New Roman to match the proposal's
# body text; the proposal document (not in this repository) embeds these files.

suppressPackageStartupMessages({ library(data.table); library(ggplot2) })
o   <- here::here("output")
out <- here::here("output", "figures", "proposal")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

theme_set(theme_minimal(base_size = 10, base_family = "Times New Roman") +
            theme(panel.grid.minor = element_blank(), legend.position = "bottom",
                  axis.text = element_text(colour = "grey20")))

# Save a figure at full text width; ragg gives the same font rendering on every OS.
sv <- function(file, plot, height) {
  ggsave(file.path(out, file), plot, width = 6.27, height = height, dpi = 300,
         device = ragg::agg_png, bg = "white")
}

# Horizontal RMSE bar chart with the value printed next to each bar.
# D needs columns rmse, model (factor, in plotting order) and grp (fill group).
bar <- function(D) {
  ggplot(D, aes(rmse, model, fill = grp)) +
    geom_col(width = .62) +
    geom_text(aes(label = sprintf("%.2f", rmse)), hjust = -.2, size = 3, family = "Times New Roman") +
    scale_x_continuous(limits = c(0, 2.8), expand = c(0, 0)) +
    labs(x = "Outer-loop RMSE (percentage points, annualised), 2000Q1-2019Q4", y = NULL, fill = NULL) +
    theme(panel.grid.major.y = element_blank())
}

# --- Figure 1: RMSE by model, monthly predictors --------------------------------
S <- fread(file.path(o, "extra_stats", "model_stats.csv"))[run == "automl_monthly"][order(rmse)]
S[model == "Mean", model := "Historical mean"][model == "AutoML leader", model := "H2O AutoML (leader)"]
S[, grp := fcase(model %in% c("Historical mean", "AR(1)", "OLS on PCA factors"), "Benchmark",
                 model %in% c("Ridge", "LASSO", "Elastic net"),        "Penalised linear",
                 default = "Non-linear / AutoML")]
S[, model := factor(model, levels = rev(model))]   # best model on top
sv("f1.png", bar(S) + scale_fill_manual(values = c(Benchmark = "#8a8a8a", "Penalised linear" = "#E69F00",
                                                   "Non-linear / AutoML" = "#0072B2")), 2.7)

# --- Figure 2: nowcasts vs actual -----------------------------------------------
P <- fread(file.path(o, "automl_monthly", "predictions.csv"))
L <- melt(P[, .(quarter, Actual = actual, `AR(1)`, `Elastic net`, `H2O AutoML` = `AutoML leader`)],
          id.vars = "quarter")
L[, x := as.integer(substr(quarter, 1, 4)) + (as.integer(substr(quarter, 7, 7)) - 1) / 4]   # "2001 Q3" -> 2001.5
f2 <- ggplot(L, aes(x, value, colour = variable, linetype = variable, linewidth = variable)) +
  geom_hline(yintercept = 0, colour = "grey70", linewidth = .3) +
  geom_line() +
  scale_colour_manual(values = c(Actual = "black", `AR(1)` = "#8a8a8a", `Elastic net` = "#E69F00",
                                 `H2O AutoML` = "#0072B2")) +
  scale_linetype_manual(values = c("solid", "solid", "solid", "longdash")) +
  scale_linewidth_manual(values = c(.7, .6, .6, .5)) +
  scale_x_continuous(breaks = seq(2000, 2020, 4)) +
  labs(x = NULL, y = "Real GDP growth (%, annualised)", colour = NULL, linetype = NULL, linewidth = NULL)
sv("f2.png", f2, 2.8)

# --- Figure 3: AutoML's specifications re-assessed in mlr3 -----------------------
# Pooled RMSE over the 80 outer test quarters. [h] = spec chosen on 1982-1999 only
# (honest), [o] = spec chosen on 1982-2019, i.e. with the test years (optimistic).
B <- fread(file.path(o, "mlr3", "mlr3_predictions.csv"))[
  !grepl("tuned", learner_id)                      # the proposal shows the frozen AutoML specs only
][, .(rmse = sqrt(mean((response - truth)^2))), by = learner_id][order(rmse)]
print(B)
B[, grp := fcase(grepl("1982-99", learner_id),   "Specification chosen on 1982-1999 (honest)",
                 grepl("1982-2019", learner_id), "Specification chosen on 1982-2019 (optimistic)",
                 default = "Benchmark")]
B[, model := sub(" [[].*", "", learner_id)]                       # drop the "[spec ...]" suffix
B[model == "Mean", model := "Historical mean"]
B[, model := sub("^Random forest", "DRF", model)]
B[, model := fcase(grepl("1982-99", learner_id),   paste0(model, " [h]"),
                   grepl("1982-2019", learner_id), paste0(model, " [o]"),
                   default = model)]
B[, model := sub("GLM \\(alpha=0\\)", "GLM (ridge)", model)]
B[, model := factor(model, levels = rev(model))]
sv("f3.png", bar(B) +
     scale_fill_manual(values = c("Benchmark" = "#8a8a8a",
                                  "Specification chosen on 1982-1999 (honest)" = "#0072B2",
                                  "Specification chosen on 1982-2019 (optimistic)" = "#8ec4e8")) +
     guides(fill = guide_legend(nrow = 3)), 3.0)
