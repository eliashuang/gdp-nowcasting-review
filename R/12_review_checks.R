# Robustness checks suggested in Group 3's peer review ----------------------------
#
# Group 3 reviewed the repository (commit 9812fe8 of gdp-nowcasting-review) and made
# suggestions that change how the models are fit. They were chosen after the
# 2000-2019 results were known, so they are reported here as checks next to the
# main results (04_automl_monthly.R), not as a new main specification:
#   Clipped to training range   every indicator of a test quarter capped at its range
#                               in the training window (review 3.4); all 8 models,
#                               from 04_automl_monthly.R run with "clip"
#   Wider alpha grid            elastic net with alpha down to 0.01 (review 3.2)
#   Tuned random forest         mtry and min node size tuned on the same blocked inner
#                               folds as the penalties (review 3.2)
#   Forward-in-time validation  ridge, LASSO, elastic net tuned on the newest 5 years
#                               of each training window instead of blocked CV (3.3)
# and one change of the yardstick, with no refit:
#   First-release target        the 80 nowcasts scored against the first published
#                               GDP growth (Philadelphia Fed Real-Time Data Set,
#                               review 3.4) instead of the revised 2020-02 vintage
# Same outer folds as the main run (train on all quarters before Y, test on Y,
# Y = 2000..2019). The DM statistic is the Newey-West version (dm_t()).
# Crisis and COVID: every check is also split into 2000-2007, 2008-09 (financial
# crisis) and 2010-2019; for the extension to 2024 (07_robustness_2024.R) the main
# run, the run with clipped indicators and the run without the COVID years in the
# training windows are compared for 2020-21 (COVID) and 2022-2024.
#
# Reads   data/raw/FRED-MD-2020-02.csv, FRED-QD-2020-02.csv (via 02_features_monthly.R)
#         data/raw/routput_first_second_third.xlsx (first-release GDP growth)
#         output/automl_monthly/predictions.csv           (04, main run)
#         output/automl_monthly_clipped/predictions.csv   (04 with "clip")
#         output/automl_2024{,_clipped,_nocovid}/summary_by_period.csv   (07, its modes)
# Writes  output/review_checks/
#           variants.csv         RMSE, MAE, crisis/calm RMSE, DM t vs AR(1), per check and model
#           predictions.csv      every nowcast of the refit checks
#           alpha_choice.csv     elastic-net alpha chosen per fold, main grid vs wider grid
#           rf_choice.csv        tuned forest setting per fold
#           by_period.csv        every check: RMSE, MAE, DM t in 2000-07, 2008-09, 2010-19
#           covid.csv            2024 extension: main / clipped / no-COVID-training runs by period
#           realtime_scores.csv  RMSE / MAE against revised and first-release GDP growth
#           validation.csv       the main-run refit reproduces 04's nowcasts
#         output/figures/review_checks/variants.png, covid.png
# Run     Rscript R/12_review_checks.R   (~1 min on 32 cores; after 04, 04 clip and the 07 modes)

suppressPackageStartupMessages({
  library(glmnet); library(data.table); library(ggplot2)
})
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))

out_dir <- here::here("output", "review_checks")
fig_dir <- here::here("output", "figures", "review_checks")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
test_years <- 2000:2019

df   <- nowcast_features_monthly()
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))

# --- Refit checks, one outer fold at a time (folds run in parallel) ---------------
# Each fold refits the main-run baselines too, to check they reproduce 04 exactly.
one_fold <- function(Y) {
  itr <- which(year < Y); ite <- which(year == Y)
  tr  <- df[itr, ]; te <- df[ite, ]
  Xtr <- as.matrix(tr[xs]); Xte <- as.matrix(te[xs])
  fid <- blocked_folds(nrow(tr), inner_k)
  enet  <- fit_enet(Xtr, tr$y, fid)
  rf    <- fit_rf(tr[xs], tr$y)
  wide  <- fit_enet(Xtr, tr$y, fid, alphas = enet_alphas_wide)
  rf_t  <- fit_rf_tuned(tr[xs], tr$y, fid)
  fw    <- list(Ridge = fit_glmnet_forward(Xtr, tr$y, 0),
                LASSO = fit_glmnet_forward(Xtr, tr$y, 1),
                `Elastic net` = fit_glmnet_forward(Xtr, tr$y, enet_alphas))
  pr <- function(check, model, p) data.table(check = check, model = model, quarter = te$quarter,
                                             test_year = Y, actual = te$y, pred = as.vector(p))
  list(
    pred = rbind(
      pr("Main run (refit)", "Elastic net", predict(enet, Xte, s = "lambda.min")),
      pr("Main run (refit)", "Random forest", predict(rf, te[xs])$predictions),
      pr("Wider alpha grid", "Elastic net", predict(wide, Xte, s = "lambda.min")),
      pr("Tuned random forest", "Random forest", predict(rf_t, te[xs])$predictions),
      rbindlist(lapply(names(fw), function(m)
        pr("Forward-in-time validation", m, predict(fw[[m]], Xte, s = fw[[m]]$lambda_best))))),
    alpha = data.table(test_year = Y, alpha_main = enet$alpha, alpha_wide = wide$alpha,
                       alpha_forward = fw$`Elastic net`$alpha_best),
    rf = data.table(test_year = Y, rf_t$tuned))
}
message("Refitting the checks in ", length(test_years), " outer folds ...")
res <- parallel::mclapply(test_years, one_fold, mc.cores = n_workers(), mc.preschedule = FALSE)
if (any(vapply(res, inherits, logical(1), "try-error"))) stop("A fold failed: ", res[[which(vapply(res, inherits, logical(1), "try-error"))[1]]])
refit <- rbindlist(lapply(res, `[[`, "pred"))
fwrite(refit[, .(check, model, quarter, test_year, actual, pred = round(pred, 6))],
       file.path(out_dir, "predictions.csv"))
fwrite(rbindlist(lapply(res, `[[`, "alpha")), file.path(out_dir, "alpha_choice.csv"))
fwrite(rbindlist(lapply(res, `[[`, "rf")), file.path(out_dir, "rf_choice.csv"))

# Check: the main-run refit reproduces 04's saved nowcasts
P04  <- fread(here::here("output", "automl_monthly", "predictions.csv"))
main <- refit[check == "Main run (refit)"]
validation <- main[, .(check = paste("refit vs 04 nowcasts, max abs difference:", model[1]),
                       value = max(abs(pred - P04[[model[1]]][match(quarter, P04$quarter)]))), by = model][, .(check, value)]
print(validation)
if (any(validation$value > 1e-6)) stop("The refits don't reproduce 04's nowcasts; is 04's output current?")

# --- All checks next to the main run -------------------------------------------------
long <- function(P, check) {
  ms <- setdiff(names(P), c("quarter", "test_year", "actual", "AutoML best single"))
  melt(P[, c("quarter", "test_year", "actual", ms), with = FALSE],
       id.vars = c("quarter", "test_year", "actual"), variable.name = "model", value.name = "pred")[
    , `:=`(check = check, model = as.character(model))]
}
clip_file <- here::here("output", "automl_monthly_clipped", "predictions.csv")
if (!file.exists(clip_file)) stop("Run Rscript R/04_automl_monthly.R clip first.")
all_pred <- rbind(long(P04, "Main run"), long(fread(clip_file), "Clipped to training range"),
                  refit[check != "Main run (refit)"], use.names = TRUE)
ar_err <- all_pred[check == "Main run" & model == "AR(1)", .(quarter, e_ar = pred - actual)]
all_pred <- merge(all_pred, ar_err, by = "quarter")
crisis <- function(q) as.integer(substr(q, 1, 4)) %in% 2008:2009
variants <- all_pred[, {
  e <- pred - actual; g <- crisis(quarter)
  .(rmse = rmse(e), mae = mean(abs(e)), rmse_crisis = rmse(e[g]), rmse_calm = rmse(e[!g]),
    dm_vs_ar = dm_t(e_ar, e))
}, by = .(check, model)]
check_order <- c("Main run", "Clipped to training range", "Wider alpha grid", "Tuned random forest",
                 "Forward-in-time validation")
variants <- variants[order(match(check, check_order), rmse)]
fwrite(variants[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
       file.path(out_dir, "variants.csv"))
print(variants)

# --- Financial crisis: every check in three periods -----------------------------------
period_of <- function(q) { y <- as.integer(substr(q, 1, 4))
  fcase(y <= 2007, "2000-2007", y <= 2009, "2008-09 (financial crisis)", default = "2010-2019") }
by_period <- all_pred[, .(n = .N, rmse = rmse(pred - actual), mae = mean(abs(pred - actual)),
                          dm_vs_ar = dm_t(e_ar, pred - actual)),
                      by = .(check, model, period = period_of(quarter))][
  order(match(check, check_order), model, period)]
fwrite(by_period[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
       file.path(out_dir, "by_period.csv"))

# --- COVID: the extension to 2024 with and without the COVID years ------------------
runs_2024 <- c(`Main run` = "automl_2024", `Clipped to training range` = "automl_2024_clipped",
               `COVID years left out of training` = "automl_2024_nocovid")
covid_files <- here::here("output", runs_2024, "summary_by_period.csv")
if (!all(file.exists(covid_files))) stop("Run 07_robustness_2024.R, with \"clip\" and with \"nocovid\", first.")
covid <- rbindlist(lapply(seq_along(runs_2024), function(i)
  cbind(run = names(runs_2024)[i], fread(covid_files[i]))))
covid <- covid[period %in% c("2000-2024", "without 2020-21", "2008-09", "2020-21", "2022-2024")]
covid <- covid[run != "COVID years left out of training" | period == "2022-2024"]   # its only test years
fwrite(covid, file.path(out_dir, "covid.csv"))

# --- First-release target (no refit) -------------------------------------------------
# The Philadelphia Fed reports annualised growth as 100 * ((X_t / X_{t-1})^4 - 1); our
# target is 400 * dlog(X), so first-release growth is converted with 100 * log(1 + g/100).
rt <- as.data.table(readxl::read_excel(here::here("data", "raw", "routput_first_second_third.xlsx"),
                                       sheet = "DATA", skip = 4, na = "#N/A"))
setnames(rt, 1, "date")
rt[, quarter := sub(":Q", " Q", date)]
rt[, y_first := 100 * log(1 + as.numeric(First) / 100)]
realtime <- merge(all_pred[check %in% c("Main run", "Clipped to training range")],
                  rt[, .(quarter, y_first)], by = "quarter")
stopifnot(nrow(realtime) == 2 * 80 * 8, !anyNA(realtime$y_first))
realtime_scores <- realtime[, .(rmse_revised = rmse(pred - actual), mae_revised = mean(abs(pred - actual)),
                                rmse_first = rmse(pred - y_first), mae_first = mean(abs(pred - y_first)),
                                nowcast_2008Q1 = pred[quarter == "2008 Q1"]), by = .(check, model)][
  order(match(check, check_order), rmse_first)]
target_gap <- realtime[check == "Main run" & model == "AR(1)",
                       .(rmse_revision = rmse(actual - y_first), revised_2008Q1 = actual[quarter == "2008 Q1"],
                         first_2008Q1 = y_first[quarter == "2008 Q1"])]
fwrite(realtime_scores[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 3) else v)],
       file.path(out_dir, "realtime_scores.csv"))
print(realtime_scores); print(target_gap)
validation <- rbind(validation, data.table(
  check = c("first release vs revised target, RMSE over the 80 quarters",
            "first-release growth 2008 Q1 (BEA advance estimate: +0.6)"),
  value = c(target_gap$rmse_revision, target_gap$first_2008Q1)))
fwrite(validation[, value := signif(value, 3)], file.path(out_dir, "validation.csv"))

# --- Figure: every check against the main run ----------------------------------------
# Grey = the model's main-run RMSE, blue = the same model under the check.
base <- variants[check == "Main run", .(model, rmse_main = rmse)]
V <- merge(variants[check != "Main run"], base, by = "model")
V[, check := factor(check, levels = check_order[-1])]
V[, model := factor(model, levels = rev(base[order(rmse_main), model]))]
p <- ggplot(V, aes(y = model)) +
  geom_segment(aes(x = rmse_main, xend = rmse, yend = model), colour = "#c2c2c2", linewidth = .6) +
  geom_point(aes(x = rmse_main), colour = "#9a9a9a", size = 2.2) +
  geom_point(aes(x = rmse), colour = "#257de0", size = 2.4) +
  geom_text(aes(x = rmse, label = sprintf("%.2f", rmse)), colour = "#191919", size = 2.8, vjust = -.9) +
  facet_wrap(~check, ncol = 2, scales = "free_y") +
  scale_x_continuous(expand = expansion(mult = .08)) +
  labs(x = "Outer-loop RMSE (pp, annualised), 80 nowcasts 2000-2019", y = NULL,
       title = "Robustness checks from the peer review",
       subtitle = "Grey: main run. Blue: the same model under the check. Checks were chosen after seeing the results.",
       caption = "Clipping applies to all 8 models (AutoML rerun); the other checks refit only the models they concern.") +
  theme_minimal(base_size = 10) +
  theme(panel.grid.minor = element_blank(), strip.text = element_text(face = "bold", hjust = 0),
        plot.title.position = "plot", plot.caption = element_text(hjust = 0, colour = "#666666"))
ggsave(file.path(fig_dir, "variants.png"), p, width = 8.5, height = 6.2, dpi = 200, bg = "white")

# --- Figure: COVID -------------------------------------------------------------------
C <- covid[period %in% c("2020-21", "2022-2024")]
C[, period := factor(period, levels = c("2020-21", "2022-2024"),
                     labels = c("2020-21: COVID quarters", "2022-2024: after COVID"))]
C[, run := factor(run, levels = names(runs_2024))]
C[, model := factor(model, levels = rev(covid[run == "Main run" & period == "2022-2024"][order(rmse), model]))]
p2 <- ggplot(C, aes(rmse, model, colour = run, shape = run)) +
  geom_point(size = 2.4, position = position_dodge(width = .5)) +
  facet_wrap(~period, scales = "free_x") +
  scale_colour_manual(values = c(`Main run` = "#9a9a9a", `Clipped to training range` = "#257de0",
                                 `COVID years left out of training` = "#f47230"), name = NULL) +
  scale_shape_manual(values = c(16, 17, 15), name = NULL) +
  labs(x = "RMSE (pp, annualised), October 2026 vintages", y = NULL,
       title = "COVID: clipping and leaving the COVID years out of training",
       subtitle = "Extension to 2024 (07_robustness_2024.R). The no-COVID run only changes the test years 2022-2024.",
       caption = "Checks chosen after seeing the results; the main specification is unchanged.") +
  theme_minimal(base_size = 10) +
  theme(legend.position = "top", panel.grid.minor = element_blank(), plot.title.position = "plot",
        strip.text = element_text(face = "bold", hjust = 0), plot.caption = element_text(hjust = 0, colour = "#666666"))
ggsave(file.path(fig_dir, "covid.png"), p2, width = 8.5, height = 4.6, dpi = 200, bg = "white")
message("done.")
