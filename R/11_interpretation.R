# Interpreting the nowcasting models ----------------------------------------------
#
# Follows Molnar, "Interpretable Machine Learning" (3rd ed.),
# https://christophm.github.io/interpretable-ml-book/ . Which predictors drive the
# nowcasts, how, and why did the models miss the 2008 recession?
#
# Models   The two benchmark families that AutoML's leaders belong to, refit exactly
#          as in 04_automl_monthly.R (monthly FRED-MD predictors):
#            Elastic net    the best model overall; AutoML's leader was a GLM in most
#                           outer folds, so this also stands for AutoML's choice
#            Random forest  the tree-based family (AutoML's GBM/XGBoost/DRF)
#          H2O isn't needed: everything below runs in plain R.
#
# Methods (book chapter in brackets)
#   1 Grouped permutation feature importance [23], on the 80 out-of-sample quarters,
#     because importance on training data rewards overfitting. The 378 predictors are
#     strongly correlated, so they're permuted in the 8 FRED-MD groups (McCracken & Ng
#     2016, data/fred_md_groups.csv) plus lagged GDP growth; all columns of a group
#     share one permutation. Shown as the ratio permuted / original RMSE: mean of 50
#     permutations and their 5-95% range.
#   2 Elastic-net coefficients [sparse linear models]: which predictors are selected
#     in each outer fold, and with which sign (standardised: per 1 sd of the predictor).
#   3 Accumulated local effects (ALE) [20] of the most often selected predictors, for
#     the models fit on 1982-2019. ALE rather than PDP because the predictors are
#     correlated. Read as: change in the nowcast relative to the average nowcast.
#   4 Shapley values with feature groups as players [17]: an exact computation over all
#     2^9 coalitions, with 50 quarters of the fold's training window as background
#     data. The 9 values sum to (nowcast - average nowcast over the background). For
#     the linear elastic net this equals the closed form sum_j b_j (x_j - mean(x_j));
#     the script checks that. Done for each of the 80 test quarters.
#   Caveats from the book: permuting groups reduces, not removes, the correlation
#   problem (groups are correlated with each other too); all of this explains the
#   *models*, not the economy.
#
# Reads   data/raw/FRED-MD-2020-02.csv, FRED-QD-2020-02.csv; data/fred_md_groups.csv;
#         output/automl_monthly/predictions.csv (to check the refits)
# Writes  output/interpretation/
#           validation.csv       refits vs 04's nowcasts; Shapley checks
#           pfi_grouped.csv      grouped permutation importance (mean, 5%, 95%)
#           enet_coefficients.csv standardised coefficients, every fold and predictor
#           ale.csv              ALE curves
#           shap_groups.csv      group Shapley values, every test quarter and model
#         output/figures/interpretation/
#           pfi_grouped.png, enet_coefficients.png, ale_top_predictors.png,
#           shap_over_time_elastic_net.png, shap_over_time_random_forest.png,
#           shap_2008.png
# Run     Rscript R/11_interpretation.R   (~3 min; after 04)

suppressPackageStartupMessages({
  library(glmnet); library(data.table); library(ggplot2); library(iml)
})
source(here::here("R", "00_config.R"))    # settings (seed, AutoML budget, benchmarks)
source(here::here("R", "00_helpers.R"))   # shared functions
source(here::here("R", "01_features_quarterly.R"))
source(here::here("R", "02_features_monthly.R"))

out_dir <- here::here("output", "interpretation")
fig_dir <- here::here("output", "figures", "interpretation")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(seed)
t_start <- Sys.time()
step <- function(...) message(sprintf("[%4.1f min] ", as.numeric(difftime(Sys.time(), t_start, units = "mins"))), ...)

df   <- nowcast_features_monthly()
year <- as.integer(substr(df$quarter, 1, 4))
xs   <- setdiff(names(df), c("quarter", "y"))
test_years <- 2000:2019

# --- Feature groups ----------------------------------------------------------------
# Column "<series>_r<k>" belongs to the FRED-MD group of <series>; column names went
# through make.names() in 02, so the series names are matched the same way.
grp_map <- fread(here::here("data", "fred_md_groups.csv"))
grp_map[, col := make.names(series)]
col_series <- sub("_r[0-2]$", "", xs)
col_group  <- ifelse(xs == "GDP_growth_L1", "Lagged GDP growth", grp_map$group[match(col_series, grp_map$col)])
if (anyNA(col_group)) stop("No FRED-MD group for: ", paste(xs[is.na(col_group)], collapse = ", "))
groups <- split(xs, col_group)
group_order <- c("Output & income", "Labour market", "Housing", "Consumption, orders & inventories",
                 "Money & credit", "Interest & exchange rates", "Prices", "Stock market", "Lagged GDP growth")
groups <- groups[group_order]

# Readable predictor names: "PAYEMS (m-1)" = payrolls, one month before the latest
# available month. The original series names come from data/fred_md_groups.csv.
lag_lab   <- c(r0 = "latest", r1 = "m-1", r2 = "m-2")
col_label <- ifelse(xs == "GDP_growth_L1", "GDP growth (last quarter)",
                    paste0(grp_map$series[match(col_series, grp_map$col)], " (",
                           lag_lab[sub(".*_(r[0-2])$", "\\1", xs)], ")"))
names(col_label) <- xs

# --- Models: refit exactly as in 04 (same helpers from 00_helpers.R) ------------------
fit_models <- function(tr) {
  list(`Elastic net`   = fit_enet(as.matrix(tr[xs]), tr$y, blocked_folds(nrow(tr), inner_k)),
       `Random forest` = fit_rf(tr[xs], tr$y))
}
# Prediction for either model type; newdata is a data frame or matrix with columns xs
predict_model <- function(m, newdata) {
  if (inherits(m, "cv.glmnet")) as.vector(predict(m, as.matrix(newdata[, xs, drop = FALSE]), s = "lambda.min"))
  else predict(m, as.data.frame(newdata[, xs, drop = FALSE]), num.threads = 4)$predictions
}
models <- c("Elastic net", "Random forest")

step("refitting both models in the 20 outer folds ...")
fits <- lapply(setNames(test_years, test_years), function(Y) fit_models(df[year < Y, ]))
te   <- which(year %in% test_years)
fold <- year[te]
# Nowcasts for the 80 test quarters, each from the model of its own fold
nowcast <- function(m, D) {
  p <- numeric(nrow(D))
  for (Y in test_years) { i <- fold == Y; p[i] <- predict_model(fits[[as.character(Y)]][[m]], D[i, , drop = FALSE]) }
  p
}
base_pred <- sapply(models, function(m) nowcast(m, df[te, ]))

# Check: the refits reproduce 04's saved nowcasts
P04 <- fread(here::here("output", "automl_monthly", "predictions.csv"))
stopifnot(identical(P04$quarter, df$quarter[te]))
validation <- data.table(check = paste("refit vs 04 nowcasts, max abs difference:", models),
                         value = sapply(models, function(m) max(abs(base_pred[, m] - P04[[m]]))))
print(validation)
if (any(validation$value > 1e-6)) stop("The refits don't reproduce 04's nowcasts; is 04's output current?")

# --- 1 Grouped permutation feature importance --------------------------------------
step("grouped permutation feature importance (50 permutations x 9 groups x 2 models) ...")
n_perm <- 50
pfi <- rbindlist(lapply(models, function(m) {
  e0 <- rmse(base_pred[, m] - df$y[te])
  rbindlist(lapply(names(groups), function(g) {
    ratio <- replicate(n_perm, {
      D <- df[te, ]
      D[groups[[g]]] <- D[sample(nrow(D)), groups[[g]]]     # one permutation for the whole group
      rmse(nowcast(m, D) - df$y[te]) / e0
    })
    data.table(model = m, group = g, n_columns = length(groups[[g]]),
               ratio_mean = mean(ratio), ratio_q05 = quantile(ratio, .05), ratio_q95 = quantile(ratio, .95))
  }))
}))
fwrite(pfi[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 4) else v)], file.path(out_dir, "pfi_grouped.csv"))

# --- 2 Elastic-net coefficients by fold --------------------------------------------
step("elastic-net coefficients ...")
coefs <- rbindlist(lapply(test_years, function(Y) {
  m  <- fits[[as.character(Y)]][["Elastic net"]]
  b  <- as.vector(coef(m, s = "lambda.min"))[-1]
  sx <- apply(as.matrix(df[year < Y, xs]), 2, sd)
  data.table(test_year = Y, feature = xs, label = col_label[xs], group = col_group,
             coef_std = b * sx, alpha = m$alpha)
}))
fwrite(copy(coefs)[, coef_std := round(coef_std, 5)], file.path(out_dir, "enet_coefficients.csv"))
sel <- coefs[, .(share_selected = mean(coef_std != 0), mean_abs = mean(abs(coef_std))), by = .(feature, label, group)][
  order(-share_selected, -mean_abs)]

# --- 3 ALE of the most often selected predictors (models fit on 1982-2019) ----------
step("accumulated local effects ...")
fits_full <- fit_models(df)
ale_feats <- sel[!duplicated(sub("_r[0-2]$", "", feature))][feature != "GDP_growth_L1"][1:4, feature]
ale <- rbindlist(lapply(models, function(m) {
  pr <- Predictor$new(fits_full[[m]], data = df[xs], y = df$y,
                      predict.function = function(model, newdata) predict_model(model, newdata))
  rbindlist(lapply(ale_feats, function(f) {
    r <- as.data.table(FeatureEffect$new(pr, feature = f, method = "ale", grid.size = 10)$results)
    data.table(model = m, feature = f, label = col_label[[f]], x = r[[f]], ale = r$.value)
  }))
}))
fwrite(ale, file.path(out_dir, "ale.csv"))

# --- 4 Group Shapley values ----------------------------------------------------------
# Exact Shapley values with the 9 groups as players. v(S) = average prediction when the
# groups in S take the explained quarter's values and all other columns come from a
# background quarter (marginal / "interventional" value function). Returns the group
# values, the base value v(empty) and v(all groups) = the nowcast itself.
group_shapley <- function(m, x, background) {
  M <- length(groups); K <- 2^M; nb <- nrow(background)
  S <- sapply(seq_len(M), function(g) bitwAnd(0:(K - 1), 2^(g - 1)) > 0)   # K x M: is group g in coalition k?
  coal <- rep(seq_len(K), each = nb)
  Z <- background[rep(seq_len(nb), times = K), xs, drop = FALSE]          # one copy of the background per coalition
  for (g in seq_len(M)) {
    rows <- S[coal, g]; cols <- groups[[g]]
    Z[rows, cols] <- matrix(x[cols], nrow = sum(rows), ncol = length(cols), byrow = TRUE)
  }
  v  <- as.vector(tapply(predict_model(m, Z), coal, mean))
  sz <- rowSums(S)
  # Shapley weight |S|! (M-|S|-1)! / M! of a coalition S without g. pmax() only keeps the
  # (never used) full coalition from evaluating factorial(-1).
  w  <- factorial(sz) * factorial(pmax(M - sz - 1, 0)) / factorial(M)
  phi <- sapply(seq_len(M), function(g) { k <- which(!S[, g]); sum(w[k] * (v[k + 2^(g - 1)] - v[k])) })
  list(phi = setNames(phi, names(groups)), base = v[1], full = v[K])
}

step("group Shapley values for 80 quarters x 2 models ...")
X_all <- as.matrix(df[xs])
shap <- rbindlist(lapply(seq_along(te), function(i) {
  Y  <- fold[i]; tr <- which(year < Y)
  bg <- X_all[tr[unique(round(seq(1, length(tr), length.out = 50)))], , drop = FALSE]   # 50 quarters, evenly spaced
  rbindlist(lapply(models, function(m) {
    s <- group_shapley(fits[[as.character(Y)]][[m]], X_all[te[i], ], bg)
    data.table(model = m, quarter = df$quarter[te[i]], test_year = Y, group = names(s$phi), phi = s$phi,
               base = s$base, nowcast = s$full, actual = df$y[te[i]])
  }))
}))
fwrite(shap[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 5) else v)], file.path(out_dir, "shap_groups.csv"))

# Checks: values add up to nowcast - base; the nowcast equals the refit's nowcast; for the
# linear model the group values equal the closed form sum_j b_j (x_j - mean_bg(x_j)).
chk <- shap[, .(gap = abs(sum(phi) - (nowcast[1] - base[1])), nowcast = nowcast[1]), by = .(model, quarter)]
chk[, refit := base_pred[cbind(match(quarter, df$quarter[te]), match(model, models))]]
Y <- 2008; tr <- which(year < Y); i <- which(df$quarter[te] == "2008 Q4")
bg <- X_all[tr[unique(round(seq(1, length(tr), length.out = 50)))], , drop = FALSE]
b  <- as.vector(coef(fits[["2008"]][["Elastic net"]], s = "lambda.min"))[-1]; names(b) <- xs
closed <- sapply(groups, function(cols) sum(b[cols] * (X_all[te[i], cols] - colMeans(bg[, cols, drop = FALSE]))))
validation <- rbind(validation, data.table(
  check = c("Shapley: max |sum of group values - (nowcast - base)|",
            "Shapley: max |nowcast from coalitions - refit nowcast|",
            "Shapley: elastic net 2008 Q4, max |coalitions - closed form|"),
  value = c(max(chk$gap), max(abs(chk$nowcast - chk$refit)),
            max(abs(shap[model == "Elastic net" & quarter == "2008 Q4", phi] - closed)))))
fwrite(validation[, value := signif(value, 3)], file.path(out_dir, "validation.csv"))
print(validation)
if (any(validation$value > 1e-6)) stop("A Shapley check failed, see validation.csv")

# --- Figures ---------------------------------------------------------------------------
# Colours: categorical slot 1 (blue) / 2 (orange) for the two models; diverging blue-red
# with a grey midpoint for signed values (positive = raises the nowcast).
step("figures ...")
col_model <- c(`Elastic net` = "#257de0", `Random forest` = "#f47230")
col_pos <- "#257de0"; col_neg <- "#ec4647"; col_mid <- "#efefef"
ink <- "#191919"; ink2 <- "#666666"; grid_col <- "#e7e7e7"; axis_col <- "#c2c2c2"
theme_set(theme_minimal(base_size = 11) +
  theme(text = element_text(colour = ink), axis.text = element_text(colour = ink2),
        plot.subtitle = element_text(colour = ink2), plot.caption = element_text(colour = ink2, hjust = 0),
        panel.grid.major = element_line(colour = grid_col, linewidth = .3), panel.grid.minor = element_blank(),
        axis.line.x = element_line(colour = axis_col, linewidth = .3),
        strip.text = element_text(colour = ink, hjust = 0, face = "bold"), legend.position = "top",
        plot.title.position = "plot", plot.caption.position = "plot"))
save <- function(file, p, w, h) ggsave(file.path(fig_dir, file), p, width = w, height = h, dpi = 200, bg = "white")

# 1 Grouped PFI: dot = mean, line = 5-95% of the permutations
P <- copy(pfi)[, group := factor(group, levels = pfi[model == "Elastic net"][order(ratio_mean), group])]
save("pfi_grouped.png", ggplot(P, aes(ratio_mean, group, colour = model)) +
  geom_vline(xintercept = 1, colour = axis_col, linewidth = .5) +
  geom_linerange(aes(xmin = ratio_q05, xmax = ratio_q95), linewidth = .9,
                 position = position_dodge(width = .6)) +
  geom_point(size = 2.6, position = position_dodge(width = .6)) +
  scale_colour_manual(values = col_model, name = NULL) +
  labs(x = "Out-of-sample RMSE with the group permuted ÷ RMSE without permuting", y = NULL,
       title = "Which groups of predictors do the nowcasts depend on?",
       subtitle = "Grouped permutation feature importance, 80 out-of-sample quarters 2000-2019 (monthly predictors)",
       caption = "Dot: mean of 50 permutations; line: 5-95% range. 1 = no loss in accuracy when the group is scrambled."), 8, 4.6)

# 2 Elastic-net coefficients of the 20 most often selected predictors, per fold
top <- sel[1:20]
C <- coefs[feature %in% top$feature][, label := factor(label, levels = rev(top$label))]
C[, fill := fifelse(coef_std == 0, NA_real_, coef_std)]   # not selected -> blank tile
lim <- max(abs(C$coef_std))
save("enet_coefficients.png", ggplot(C, aes(factor(test_year), label, fill = fill)) +
  geom_tile(colour = "white", linewidth = .6) +
  scale_fill_gradient2(low = col_neg, mid = col_mid, high = col_pos, midpoint = 0, limits = c(-lim, lim), na.value = "white",
                       name = "Effect of +1 sd on the nowcast (pp)") +
  scale_y_discrete(labels = function(l) paste0(l, "  · ", top$group[match(l, top$label)])) +
  labs(x = "Outer fold (test year); model trained on all earlier quarters", y = NULL,
       title = "What the elastic net uses, fold by fold",
       subtitle = "Standardised coefficients of the 20 most often selected predictors; blank = not selected in that fold",
       caption = "\"latest\" = latest month published at the nowcast date, \"m-1\"/\"m-2\" = one/two months earlier. Names: FRED-MD mnemonics.") +
  theme(panel.grid.major = element_blank(), axis.text.x = element_text(angle = 90, vjust = .5),
        legend.key.width = unit(1.4, "cm")), 9, 6.5)

# 3 ALE of the four most often selected series
A <- copy(ale)[, label := factor(label, levels = col_label[ale_feats])]
rug <- rbindlist(lapply(ale_feats, function(f) data.table(label = factor(col_label[[f]], levels(A$label)), x = df[[f]])))
save("ale_top_predictors.png", ggplot(A, aes(x, ale, colour = model)) +
  geom_hline(yintercept = 0, colour = axis_col, linewidth = .4) +
  geom_rug(data = rug, aes(x = x), inherit.aes = FALSE, colour = ink2, alpha = .4, length = unit(.02, "npc")) +
  geom_line(linewidth = .9) + geom_point(size = 1.4) +
  facet_wrap(~label, scales = "free_x") +
  scale_colour_manual(values = col_model, name = NULL) +
  labs(x = "Predictor value (transformed: growth rate / change, as used by the models)",
       y = "Change in nowcast vs. average (pp)",
       title = "How the nowcast responds to the most-used predictors",
       subtitle = "Accumulated local effects, models fit on 1982-2019; ticks at the bottom: observed values",
       caption = "ALE is centred: 0 = average nowcast. Read within the range of the ticks; effects are local, not causal."), 8, 5.6)

# 4 Group Shapley values over time, one figure per model
for (m in models) {
  S4 <- shap[model == m][, date := as.integer(substr(quarter, 1, 4)) + (as.integer(substr(quarter, 7, 7)) - 1) / 4][
    , group := factor(group, levels = group_order)]
  save(paste0("shap_over_time_", gsub(" ", "_", tolower(m)), ".png"),
    ggplot(S4, aes(date, phi, fill = phi > 0)) +
      annotate("rect", xmin = 2008, xmax = 2009.75, ymin = -Inf, ymax = Inf, fill = col_mid) +
      geom_hline(yintercept = 0, colour = axis_col, linewidth = .3) +
      geom_col(width = .25) +
      facet_wrap(~group, ncol = 3) +
      scale_fill_manual(values = c(`TRUE` = col_pos, `FALSE` = col_neg), labels = c(`TRUE` = "raises the nowcast", `FALSE` = "lowers it"),
                        name = NULL, breaks = c("TRUE", "FALSE")) +
      scale_x_continuous(breaks = seq(2000, 2020, 5)) +
      labs(x = NULL, y = "Contribution to the nowcast (pp)",
           title = paste0(m, ": what drove each nowcast"),
           subtitle = "Shapley value of each predictor group, 80 out-of-sample quarters; shaded: 2008-09",
           caption = "Contributions are relative to the model's average nowcast over its training window; in each quarter they sum to nowcast - average."),
    8.5, 6.5)
}

# 5 The 2008 recession: 2008 Q1 (largest AutoML miss) and 2008 Q4 (deepest quarter)
S5 <- shap[quarter %in% c("2008 Q1", "2008 Q4")]
S5[, panel := sprintf("%s, %s\nnowcast %.1f = average %.1f %+.1f;  actual %.1f", model, quarter, nowcast, base, nowcast - base, actual)]
S5[, group := factor(group, levels = rev(group_order))]
save("shap_2008.png", ggplot(S5, aes(phi, group, fill = phi > 0)) +
  geom_vline(xintercept = 0, colour = axis_col, linewidth = .4) +
  geom_col(width = .7) +
  geom_text(data = S5[abs(phi) >= .05], aes(label = sprintf("%+.1f", phi), hjust = ifelse(phi > 0, -.15, 1.15)),
            size = 3, colour = ink2) +
  facet_wrap(~panel, ncol = 2) +
  scale_fill_manual(values = c(`TRUE` = col_pos, `FALSE` = col_neg), guide = "none") +
  scale_x_continuous(expand = expansion(mult = .25)) +
  labs(x = "Contribution to the nowcast (pp)", y = NULL,
       title = "Why the 2008 nowcasts missed",
       subtitle = "Shapley value of each predictor group (models trained on 1982-2007); average = mean nowcast over the training window",
       caption = "2008 Q1 was AutoML's largest miss; 2008 Q4 the deepest quarter of the recession. Values below 0.05 in absolute size are not labelled.") +
  theme(strip.text = element_text(size = 9)), 10, 6.5)

step("done.")
