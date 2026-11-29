# GDP nowcasting with H2O AutoML and nested, time-ordered resampling

Can H2O AutoML nowcast US real GDP growth better than simple baselines once it
is evaluated honestly? The question and data match our earlier Python pilot (not
included here): FRED-QD, 1982Q1–2019Q4, 152 quarters x 234 predictors, target
`400 * dlog(GDPC1)`.

## Design (nested resampling, Pargent et al. 2023 / lecture 6)

| Loop | What | Detail |
|---|---|---|
| Outer | Honest performance | Expanding window, refit once a year: train on all quarters before year Y, nowcast the 4 quarters of Y, for Y = 2000…2019 (20 folds, 80 nowcasts). |
| Inner | Tuning + model selection | AutoML's own CV on the training window only, 5 **contiguous** blocks via `fold_column` (no shuffling). AutoML ranks ~15 models + 2 stacked ensembles by inner-CV RMSE; the leader nowcasts the outer test year. |
| Baselines | Same outer folds | Mean, AR(1), ridge and LASSO (`cv.glmnet`, lambda tuned on the same blocked inner folds), random forest (500 trees, mtry = p/3, min node 5). |

No leakage: FRED-QD transformations are backward-looking with no fitted
parameters; standardisation happens inside each learner on the training window;
quarterly-only series enter lagged one quarter; outer test quarters are never
used for training, tuning or model selection. Deep learning is excluded
(slow, non-reproducible, and weak on ~100 rows). XGBoost is included; H2O has no
XGBoost backend on native Windows, so the H2O scripts need Linux, macOS or WSL.
`max_models` (not a time budget), a fixed seed and a fixed H2O thread count keep
runs reproducible (verified by `tests/check_reproducibility.R`). These settings
are in `00_config.R`; the H2O thread count is set in `h2o_start()` in `00_helpers.R`.

## Results (outer loop, 2000Q1–2019Q4)

All results below are from the run of 2026-11-29 with the official 2020-02 vintages in
`data/raw/`: Ubuntu 26.04, R 4.5.2, h2o 3.46.0.12, AutoML **with XGBoost** (see
`output/session_info.txt`). Results before 2026-11-29 came from Windows without XGBoost
(in the original project repository). Every baseline is identical in both runs; only AutoML changed.

| Model | RMSE | vs AR(1) | RMSE 2008–09 | RMSE other | DM t vs AR(1) | DM t vs LASSO |
|---|---|---|---|---|---|---|
| **LASSO** | **1.53** | −34% | 2.10 | 1.46 | 2.53 | |
| Ridge | 1.64 | −29% | 2.56 | 1.50 | 2.72 | −1.15 |
| AutoML leader | 1.68 | −27% | 2.79 | 1.51 | 2.35 | −1.59 |
| Random forest | 1.70 | −27% | 2.98 | 1.49 | 2.84 | −1.24 |
| AR(1) | 2.31 | | 4.37 | 1.96 | | −2.53 |
| Mean | 2.51 | +8% | 5.86 | 1.78 | −0.93 | −2.15 |

- AutoML picked a GLM as leader in 19 of 20 folds (a GBM in 2018), although 6 of its 17
  models are XGBoost. Without XGBoost (Windows run) its RMSE was 1.70.
- AutoML beats AR(1) but not LASSO; the gap to LASSO is not significant.
- Picking the best row is itself a selection, so 1.53 is slightly optimistic. Data are revised.

## Monthly data, aligned with Arro-Cannarsa & Scheufele (2024)

`02_features_monthly.R` + `04_automl_monthly.R` redo the experiment with
**monthly** predictors, using the data setup of Arro-Cannarsa & Scheufele (2024,
SNB Working Paper 6/2024):

- **Data:** FRED-MD, 126 monthly US series (vintage 2020-02, so pre-COVID like
  the FRED-QD file), transformed with FRED-MD's codes. Target unchanged
  (`400 * dlog(GDPC1)` from FRED-QD).
- **Ragged edge, vertical realignment:** information set fixed at the start of
  the 3rd month of the quarter (as in the paper). Each series uses its latest
  value published by then: month 2 for financial data, sentiment and claims;
  month 1 for jobs, IP, prices, housing, retail, income/PCE; the previous
  quarter's month 3 for manufacturing & trade sales/inventories and consumer
  credit.
- **Mixed frequency, blocking:** each series becomes 3 quarterly columns, its 3
  latest available months (`_r0`, `_r1`, `_r2`). 378 predictors + lagged GDP
  growth, T = 72–148 per training window (p >> T, like the paper).
- **Added the paper's benchmarks:** PCA factor regression (factors from the
  training window, number chosen by BIC, plus lagged GDP) and elastic net
  (alpha tuned over {0.1, 0.25, 0.5, 0.75, 0.9} on the blocked inner folds).
- Pseudo real time: publication lags respected, revisions ignored (as in the
  paper).

| Model | RMSE | vs AR(1) | RMSE 2008–09 | RMSE other | DM t vs AR(1) | DM t vs PCA |
|---|---|---|---|---|---|---|
| **Elastic net** | **1.83** | −21% | 3.39 | 1.57 | 2.80 | 0.31 |
| PCA factors | 1.88 | −19% | 3.79 | 1.53 | 1.81 | |
| LASSO | 1.94 | −16% | 3.83 | 1.60 | 2.63 | −0.34 |
| Random forest | 1.97 | −15% | 3.99 | 1.59 | 2.32 | −0.49 |
| Ridge | 2.00 | −13% | 4.36 | 1.53 | 1.58 | −0.72 |
| AR(1) | 2.31 | | 4.37 | 1.96 | | −1.81 |
| AutoML leader | 2.45 | +6% | 6.12 | 1.59 | −0.37 | −1.49 |
| Mean | 2.51 | +8% | 5.86 | 1.78 | −0.93 | −1.74 |

- The elastic net ranks first but is not significantly better than the PCA benchmark,
  LASSO, ridge or the random forest.
- AutoML does slightly worse than AR(1) (not significantly). Outside 2008–09 it is close to
  the best models; its 2008 leader (a GLM) nowcast +9.4 for 2008Q1 against an actual −2.3.
- With XGBoost added, AutoML got worse here (2.33 without it). The cause is mechanical:
  `max_models = 15` is a fixed budget, so XGBoost models displace some GBMs and the leader
  changed in 4 folds. One of them, 2009 (GBM → another GBM), nearly doubled that year's
  squared error. AutoML picked a GLM in 16 of 20 folds.
- Quarterly FRED-QD predictors give lower errors, but they average over the whole quarter
  and so use information not available at the monthly nowcast date.

Figures: `output/figures/automl_monthly/`; tables:
`output/automl_monthly/`.

**Data source.** Official St. Louis Fed vintages, committed in `data/raw/` (see `data/README.md`).

## Robustness check: extended to 2024Q4 (`07_robustness_2024.R`)

The monthly experiment again, with the October 2026 vintages (revised data) and test years
2000–2024 (25 folds, 100 nowcasts). RMSE by period:

| Model | 2000–2019 | 2020–21 (COVID) | 2022–2024 | All except 2020–21 | DM t vs AR(1), except 2020–21 |
|---|---|---|---|---|---|
| **Elastic net** | **1.85** | 7.94 | 2.14 | **1.89** | 2.13 |
| Random forest | 2.02 | 14.80 | 1.65 | 1.98 | 1.79 |
| LASSO | 1.95 | 11.84 | 2.29 | 2.00 | 1.63 |
| Ridge | 2.04 | 5.67 | 1.85 | 2.01 | 1.11 |
| PCA factors | 2.00 | **4.03** | 2.22 | 2.03 | 0.84 |
| AR(1) | 2.32 | 19.87 | **1.44** | 2.23 | |
| Mean | 2.51 | 16.26 | 1.46 | 2.40 | −0.92 |
| AutoML leader | 2.56 | 4.41 | 1.87 | 2.48 | −0.68 |

- On revised data the 2000–2019 ranking is the same: the elastic net is best, AutoML behind AR(1).
- COVID dominates any full-sample average (errors of 4–20 pp), so it is reported separately.
  Models that spread their weight over many predictors (PCA factors, AutoML, ridge) suffer
  least; AR(1) suffers most: GDP growth swung from −33 (2020 Q2) to +30 (Q3), and AR(1),
  which extrapolates last quarter, nowcast −13.8 for Q3 and +15.4 for Q4.
- In 2022–24 the simple benchmarks (AR(1), mean) are best: the quarters are calm, and the
  rich models were trained through the COVID swings.

## Interpretation (`11_interpretation.R`)

Following Molnar, *Interpretable Machine Learning* ([book](https://christophm.github.io/interpretable-ml-book/)).
It explains the **elastic net** (the best model, and the same penalised-linear family as
AutoML's GLM leaders) and the **random forest** (the tree family of AutoML's GBM/XGBoost
picks), on the monthly predictors. The refits reproduce the nowcasts of `04` exactly, and
the Shapley values add up exactly (checks in `output/interpretation/validation.csv`).
Predictors are grouped into the 8 FRED-MD groups of McCracken & Ng (2016)
(`data/fred_md_groups.csv`) plus lagged GDP growth, because the 378 columns are strongly
correlated and per-column importance would be misleading. All of this explains the
*models*, not the economy.

| Figure (`output/figures/interpretation/`) | Method (book chapter) | What it shows |
|---|---|---|
| `pfi_grouped.png` | Permutation feature importance [23], out of sample, groups permuted together | **Output & income** (industrial production) and the **labour market** carry the nowcasts: scrambling them raises the elastic net's error by 22% and 12%. Stock market, housing, rates add a little; prices and money & credit nothing. |
| `enet_coefficients.png` | Sparse linear model coefficients, per fold | The elastic net is ridge-like (α = 0.1 in 15 of 20 folds) and keeps ~88 of 379 predictors, but the top ones are stable from 2000 to 2019: industrial production of materials and equipment, construction jobs, payrolls (+), short-term unemployment and the S&P dividend yield (−). |
| `ale_top_predictors.png` | Accumulated local effects [20] | The elastic net reacts linearly; the random forest is nearly flat for 3 of the 4 predictors and only follows industrial production of materials, most strongly for large falls. |
| `shap_over_time_*.png` | Shapley values with groups as players [17] | What moved each of the 80 nowcasts. In 2008–09 output and labour pull both nowcasts down; the random forest leans on **housing** — but mainly in 2009 (−2.4 pp on average), after the housing collapse had already happened. |
| `shap_2008.png` | Shapley values, two single quarters | **Why 2008 was missed.** In 2008 Q1 (actual −2.3) all signals were mildly negative and the nowcasts stayed positive. In 2008 Q4 (actual −8.8) output and labour pulled the elastic net down by 4.3 pp, but **money & credit pushed it up by 1.4 pp**, almost all from the monetary base (`BOGMBASE`, +1.2), which exploded after the Fed's post-Lehman interventions: a link learned in 1982–2007 that broke in the crisis. |

## AutoML specifications re-assessed in mlr3

`05_automl_specs.R` extracts the hyperparameters H2O AutoML chooses (best model
of each family: GLM, GBM, XGBoost, DRF) on the monthly features, once on
1982–1999 only (honest: never saw the test years) and once on the full sample
(optimistic). `06_mlr3_reassess.R` re-implements them as mlr3 learners with the
hyperparameters frozen (GLM -> glmnet via a small custom learner; its fitted values match H2O's to
0.02 pp, see `output/mlr3/glm_translation_check.csv`; GBM/XGBoost -> `regr.xgboost`; DRF -> `regr.ranger`) and re-assesses
them with an mlr3 `benchmark()` on the same expanding-window folds
(`rsmp("custom")`), pooled RMSE over the 80 test quarters.

| mlr3 learner (AutoML spec) | RMSE, spec 1982–99 | RMSE, spec 1982–2019 | DM t vs AR(1), 1982–99 spec |
|---|---|---|---|
| GLM spec (ridge) | **1.97** | 1.99 | 1.82 |
| GBM spec | 2.08 | 2.12 | 1.55 |
| Random forest (DRF spec) | 2.10 | 2.09 | 1.42 |
| XGBoost spec | 2.15 | 2.05 | 1.09 |
| AR(1) | 2.31 | | |

All frozen specs have a lower RMSE than AR(1), none significantly. The XGBoost specs use
the `gbtree` booster and are translated parameter by parameter (H2O's `col_sample_rate` is
xgboost's `colsample_bylevel`); a non-`gbtree` spec would be skipped with a message. An earlier version of
`05_automl_specs.R` stored the first lambda on the GLM's search path instead of the selected
one, which made the GLM look weakest. Output: `output/mlr3/`, figure
`output/figures/mlr3/rmse_mlr3.png`. Needs `mlr3`, `mlr3learners`,
`paradox`, `xgboost`, `ranger`, `glmnet` (data.table >= 1.15).

## Scripts, in run order

Every output folder is named after the script that writes it, and figures go to
`output/figures/<same name>/`. Times are from the last `--parallel` run (4 H2O threads per script).

| Script | Needs | Writes | Time |
|---|---|---|---|
| `00_config.R` | | (settings: seed, AutoML budget, benchmark settings; sourced by every script from 03 on) | |
| `00_helpers.R` | 00_config | (shared functions: H2O start/stop, resume, folds, elastic net, random forest, PCA factors, RMSE, DM test) | |
| `01_features_quarterly.R` | `data/raw/FRED-QD-2020-02.csv` | (functions: target + quarterly predictors; R port of our Python pilot) | |
| `02_features_monthly.R` | `data/raw/FRED-MD-2020-02.csv` | (functions: realigned, blocked monthly predictors) | |
| `03_automl_quarterly.R` | 01 | `output/automl_quarterly/`: `predictions.csv`, `folds.csv`, `summary.csv`, `leaderboard_full.csv`, `varimp_full.csv` | ~10 min |
| `04_automl_monthly.R` | 01, 02 | `output/automl_monthly/` (same files) | ~15 min |
| `05_automl_specs.R` | 01, 02 | `output/mlr3/automl_specs.json`, `glm_h2o_fit_*.csv` | ~2 min |
| `06_mlr3_reassess.R` | 05 | `output/mlr3/`, `output/figures/mlr3/` | ~1 min |
| `07_robustness_2024.R` | 01, 02, 2026-10 vintages | `output/automl_2024/` | ~16 min |
| `08_run_figures.R [run]` | 03 or 04 | `output/figures/<run>/` (run = `automl_quarterly` or `automl_monthly`) | seconds |
| `09_extra_stats.R` | 03, 04, 06 | `output/extra_stats/` (numbers quoted in the proposal) | seconds |
| `10_proposal_figures.R` | 04, 06, 09 | `output/figures/proposal/` | seconds |
| `11_interpretation.R` | 04 | `output/interpretation/`, `output/figures/interpretation/` (no H2O) | ~3 min |

## Reproduce

From the repository root (see the top-level README for installing R, Java and the
pinned packages with `renv::restore()`):

```sh
Rscript run_all.R            # every script above, in order; resumes finished folds
Rscript run_all.R --fresh    # from scratch
```

Or run the scripts one by one in numeric order (`08_run_figures.R` once per run:
`Rscript R/08_run_figures.R automl_quarterly`, then `... automl_monthly`).
03, 04 and 07 are resumable: they skip outer folds already in their `folds.csv`.
Delete their output folder (or use `--fresh`) after changing a setting.
