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

All results below are from the run of 2026-11-29 (models), with the statistics recomputed
on 2026-12-08 (Newey–West DM test, see below), using the official 2020-02 vintages in
`data/raw/`: Ubuntu 26.04, R 4.5.2, h2o 3.46.0.12, AutoML **with XGBoost** (see
`output/session_info.txt`). Results before 2026-11-29 came from Windows without XGBoost
(in the original project repository). Every baseline is identical in both runs; only AutoML changed.

**DM t** is the Diebold–Mariano statistic for squared-error loss with a **Newey–West**
standard error (Bartlett kernel, 3 lags for 80 quarters; `dm_t()` in `00_helpers.R`). The
loss differences are autocorrelated, so the plain version used until 2026-12 was too
confident (peer review, see below); |t| > 1.96 is significant at 5%. MAE is reported next
to RMSE because single large errors count less in it.

| Model | RMSE | MAE | vs AR(1) | RMSE 2008–09 | RMSE other | DM t vs AR(1) | DM t vs LASSO |
|---|---|---|---|---|---|---|---|
| **LASSO** | **1.53** | **1.19** | −34% | 2.10 | 1.46 | 2.29 | |
| Ridge | 1.64 | 1.23 | −29% | 2.56 | 1.50 | 2.38 | −1.38 |
| AutoML leader | 1.68 | 1.28 | −27% | 2.79 | 1.51 | 2.25 | −1.39 |
| Random forest | 1.70 | 1.26 | −27% | 2.98 | 1.49 | 2.48 | −1.30 |
| AR(1) | 2.31 | 1.63 | | 4.37 | 1.96 | | −2.29 |
| Mean | 2.51 | 1.70 | +8% | 5.86 | 1.78 | −0.66 | −1.61 |

- AutoML picked a GLM as leader in 19 of 20 folds (a GBM in 2018), although 6 of its 17
  models are XGBoost. Without XGBoost (Windows run) its RMSE was 1.70.
- AutoML beats AR(1) but not LASSO; there is no evidence of a difference between LASSO,
  ridge, AutoML and the random forest (all |t| < 1.4).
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
- **Added the paper's benchmarks:** OLS on PCA factors (OLS regression of GDP growth on
  principal-component factors of the predictors, estimated on the training window, number
  of factors chosen by BIC, plus lagged GDP) and elastic net
  (alpha tuned over {0.1, 0.25, 0.5, 0.75, 0.9} on the blocked inner folds).
- Pseudo real time: publication lags respected, revisions ignored (as in the
  paper).

| Model | RMSE | MAE | vs AR(1) | RMSE 2008–09 | RMSE other | DM t vs AR(1) | DM t vs OLS on PCA |
|---|---|---|---|---|---|---|---|
| **Elastic net** | **1.83** | **1.39** | −21% | 3.39 | 1.57 | 2.26 | 0.44 |
| OLS on PCA factors | 1.88 | 1.48 | −19% | 3.79 | 1.53 | 2.01 | |
| LASSO | 1.94 | 1.47 | −16% | 3.83 | 1.60 | 2.05 | −0.58 |
| Random forest | 1.97 | 1.46 | −15% | 3.99 | 1.59 | 1.83 | −0.80 |
| Ridge | 2.00 | 1.46 | −13% | 4.36 | 1.53 | 1.51 | −0.92 |
| AR(1) | 2.31 | 1.63 | | 4.37 | 1.96 | | −2.01 |
| AutoML leader | 2.45 | 1.69 | +6% | 6.12 | 1.59 | −0.37 | −1.55 |
| Mean | 2.51 | 1.70 | +8% | 5.86 | 1.78 | −0.66 | −1.47 |

- The elastic net ranks first, but there is **no evidence of a difference** between it and
  OLS on PCA factors, LASSO, ridge or the random forest (DM t 0.44 to 1.70; vs the random
  forest 1.47). With the Newey–West test the random forest is no longer significantly
  better than AR(1) (1.83; plain version 2.32), while OLS on PCA factors now is (2.01).
- Outside 2008–09 all six indicator models lie between 1.53 and 1.60; the ranking comes
  from the 8 crisis quarters (`output/figures/automl_monthly/rmse_by_year.png` shows the
  spread over the 20 test years).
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
| **Elastic net** | **1.85** | 7.94 | 2.14 | **1.89** | 1.66 |
| Random forest | 2.02 | 14.80 | 1.65 | 1.98 | 1.42 |
| LASSO | 1.95 | 11.84 | 2.29 | 2.00 | 1.22 |
| Ridge | 2.04 | 5.67 | 1.85 | 2.01 | 1.04 |
| OLS on PCA factors | 2.00 | **4.03** | 2.22 | 2.03 | 0.88 |
| AR(1) | 2.32 | 19.87 | **1.44** | 2.23 | |
| Mean | 2.51 | 16.26 | 1.46 | 2.40 | −0.65 |
| AutoML leader | 2.56 | 4.41 | 1.87 | 2.48 | −0.68 |

- On revised data the 2000–2019 ranking is the same: the elastic net is best, AutoML behind AR(1).
- COVID dominates any full-sample average (errors of 4–20 pp), so it is reported separately.
  Models that spread their weight over many predictors (OLS on PCA factors, AutoML, ridge) suffer
  least; AR(1) suffers most: GDP growth swung from −33 (2020 Q2) to +30 (Q3), and AR(1),
  which extrapolates last quarter, nowcast −13.8 for Q3 and +15.4 for Q4.
- In 2022–24 the simple benchmarks (AR(1), mean) are best: the quarters are calm, and the
  rich models were trained through the COVID swings. Leaving the COVID years out of
  training removes most of that gap (see the peer-review checks below).
- Over all 100 quarters except COVID no model is significantly better than AR(1) any more
  with the Newey–West test (largest: elastic net, 1.66).

## Peer review (Group 3): robustness checks (`12_review_checks.R`, `13_automl_2008q1.R`)

Group 3 reviewed this repository (commit 9812fe8) and found no
error that changes the main result. Their correctness points are now part of the main
pipeline: the Newey–West DM test, MAE and the per-year spread (above). Their other
suggestions change how the models are fit. **They were chosen after the 2000–2019 results
were known, so they are reported as checks next to the main results, not as a new main
specification.** All eight models are kept throughout. Everything is on the same 20 outer
folds; tables in `output/review_checks/`, figures in `output/figures/review_checks/`.

**AutoML's +9.4% for 2008 Q1 comes from one series.** Non-borrowed reserves (`NONBORRES`)
fell below zero in January 2008, so its FRED-MD transformation (change of the % change)
is 21.3 in the 2008 Q1 row, against −0.15…0.10 in the training window (523 standard
deviations from the training mean). `13_automl_2008q1.R` reruns the 2008 fold in H2O (it
reproduces 04's nowcasts exactly):

| 2008 fold, AutoML | Leader | Nowcast 2008 Q1 (actual −2.3) |
|---|---|---|
| As in the main run | GLM | **+9.4** |
| Without the `NONBORRES` columns | GLM | +1.3 |
| Indicators clipped to the training range | GLM | +1.3 |

The leader is linear, so its group contributions are exact: money & credit +7.9 pp, of
which `NONBORRES_r0` alone +8.2; every other group is slightly negative
(`automl_glm_2008q1.png`).

**The checks (RMSE, 80 nowcasts 2000–2019; DM t vs AR(1), Newey–West):**

| Model | Main run | Clipped to training range | Wider α grid | Tuned forest | Forward-in-time validation |
|---|---|---|---|---|---|
| Elastic net | 1.83 | 1.76 | **1.78** | | 2.22 |
| OLS on PCA factors | 1.88 | **1.74** (t 2.27) | | | |
| LASSO | 1.94 | 1.91 | | | 2.22 |
| Random forest | 1.97 | 1.97 | | **1.94** | |
| Ridge | 2.00 | 1.79 | | | 2.09 |
| AR(1) | 2.31 | 2.31 | | | |
| AutoML leader | 2.45 | **2.02** (t 1.03) | | | |
| Mean | 2.51 | 2.51 | | | |

- **Clipping** (`clip_to_train()`; `04_automl_monthly.R clip` reruns all 8 models): every
  indicator of a test quarter is capped at its range in the training window (limits from
  the training rows only). It touches 1,065 values over the 20 folds, not only NONBORRES.
  AutoML improves most (2.45 → 2.02) and now beats AR(1), though not significantly; OLS
  on PCA factors becomes best. There is still no evidence of a difference between the good
  models (OLS on PCA factors vs elastic net: t 0.31).
- **Wider α grid** (down to 0.01): α < 0.1 wins in 16 of 20 folds; elastic net 1.78.
- **Tuned random forest** (mtry share × min node size, on the blocked inner folds): 1.94; it
  mostly picks a small minimum node size (3) and a larger mtry. A forest still cannot
  nowcast below the lowest growth it has seen (−6.3% before 2008, against −8.8% in 2008 Q4).
- **Forward-in-time validation** (tune on all but the newest 5 years, validate on those):
  worse, almost only because of 2008–09; 20 quarters are a small validation set. A check
  next to the blocked folds, not a replacement.

**Financial crisis.** RMSE in three periods (`by_period.csv`):

| Model | 2000–2007 | 2008–09 | 2010–2019 | 2008–09, clipped |
|---|---|---|---|---|
| Elastic net | 1.84 | **3.39** | **1.31** | 3.17 |
| OLS on PCA factors | **1.75** | 3.79 | 1.33 | **3.03** |
| LASSO | 1.85 | 3.83 | 1.37 | 3.71 |
| Random forest | 1.81 | 3.99 | 1.40 | 3.99 |
| Ridge | 1.76 | 4.36 | 1.32 | 3.33 |
| AR(1) | 2.23 | 4.37 | 1.71 | 4.37 |
| AutoML leader | 1.77 | 6.12 | 1.43 | 4.33 |
| Mean | 2.07 | 5.86 | 1.51 | 5.86 |

Before and after the crisis the indicator models are close together and all beat AR(1);
2008–09 decides the ranking.

**COVID** (extension to 2024, `07_robustness_2024.R` and its modes `clip` and `nocovid`;
`covid.csv`, `covid.png`):

| Model | 2020–21: main | 2020–21: clipped | 2022–24: main | 2022–24: clipped | 2022–24: COVID years left out of training |
|---|---|---|---|---|---|
| Elastic net | 7.94 | 12.24 | 2.14 | 2.04 | 1.70 |
| Random forest | 14.80 | 14.80 | 1.65 | 1.65 | 1.70 |
| LASSO | 11.84 | 11.98 | 2.29 | 2.13 | 1.75 |
| Ridge | 5.67 | 13.46 | 1.85 | 1.86 | 1.83 |
| OLS on PCA factors | **4.03** | **11.65** | 2.22 | 2.19 | 2.08 |
| AR(1) | 19.87 | 19.87 | **1.44** | **1.44** | 1.87 |
| Mean | 16.26 | 16.26 | 1.46 | 1.46 | **1.47** |
| AutoML leader | 4.41 | 12.97 | 1.87 | 1.88 | 1.78 |

- **Clipping is not a free fix.** It removes a spurious extreme value in 2008, but in 2020
  the extreme values *are* the signal: clipped to their pre-COVID range, the indicators can
  no longer show the collapse, and the COVID errors of the good models double or triple.
- **Leaving the COVID years out of training** helps the penalised models after COVID
  (elastic net 2.14 → 1.70, LASSO 2.29 → 1.75), so 2020–21 distorted their coefficients. The
  AR(1) gets worse (1.44 → 1.87), and none of the differences to it are significant.
- **Our choice:** keep 2020–21 in the data and in training, report it separately, and compare
  the models on all quarters except COVID (the main run above). Leaving the COVID years out of
  training is only a check: we saw that it helps before choosing it, which is the same
  post-hoc problem as clipping. Down-weighting the COVID quarters was not tried.

**First-release target** (`realtime_scores.csv`, Philadelphia Fed Real-Time Data Set, no
refit): scored against the first published GDP growth instead of the revised 2020-02
vintage, every model's RMSE falls a lot (elastic net 1.83 → 1.35, OLS on PCA factors
1.88 → 1.53, AR(1) 2.31 → 1.63, AutoML 2.45 → 2.03). The elastic net stays best and AR(1),
AutoML and the mean stay last; in the middle LASSO moves ahead of OLS on PCA factors and
ridge ahead of the random forest. The
revisions alone have an RMSE of 1.47 over the 80 quarters; 2008 Q1 was first published at
+0.6 and is −2.3 in our data.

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
| `shap_2008.png` | Shapley values, two single quarters | **Why 2008 was missed.** In 2008 Q1 (actual −2.3) all signals were mildly negative and the nowcasts stayed positive. In 2008 Q4 (actual −8.8) output and labour pulled the elastic net down by 4.2 pp, but **money & credit pushed it up by 1.4 pp**, almost all from the monetary base (`BOGMBASE`, +1.2), which exploded after the Fed's post-Lehman interventions: a link learned in 1982–2007 that broke in the crisis. |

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
| GLM spec (ridge) | **1.97** | 1.99 | 1.72 |
| GBM spec | 2.08 | 2.12 | 1.29 |
| Random forest (DRF spec) | 2.10 | 2.09 | 1.16 |
| XGBoost spec | 2.15 | 2.05 | 0.93 |
| AR(1) | 2.31 | | |

All frozen specs have a lower RMSE than AR(1), none significantly. The XGBoost specs use
the `gbtree` booster and are translated parameter by parameter (H2O's `col_sample_rate` is
xgboost's `colsample_bylevel`); a non-`gbtree` spec would be skipped with a message. An earlier version of
`05_automl_specs.R` stored the first lambda on the GLM's search path instead of the selected
one, which made the GLM look weakest. Output: `output/mlr3/`, figure
`output/figures/mlr3/rmse_mlr3.png`. Needs `mlr3`, `mlr3learners`,
`paradox`, `mlr3tuning`, `xgboost`, `ranger`, `glmnet` (data.table >= 1.15).

**Learners tuned in mlr3** (since 2026-12). Next to the frozen specs, the same three
families are tuned by grid search (`mlr3tuning::auto_tuner()`, grids in `00_config.R`).
In every outer fold each grid point is scored on blocked inner folds of the training
window only (a small `ResamplingBlockedCV` class: contiguous blocks in time order, as in
the rest of the project; mlr3's own `cv` shuffles rows), and the best one is refit on the
whole window. This is nested resampling, so the outer RMSE is honest
(`mlr3_tuning_choices.csv` lists the chosen settings per fold).

| Tuned learner | Grid | RMSE | DM t vs AR(1) | Most often chosen |
|---|---|---|---|---|
| Random forest (ranger) | mtry share {0.1, 1/3, 0.5} × min node {3, 5, 10} | **1.97** | 1.83 | min node 3 (17 of 20 folds) |
| GLM (glmnet) | α {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1} × λ (10 values, 0.01–10) | 2.04 | 1.33 | α = 0.1 (12 of 20 folds) |
| XGBoost | rounds {100, 300} × depth {2, 4} × learning rate {0.05, 0.1} | 2.06 | 1.10 | depth 2 (all 20 folds) |

Tuning does not change the picture: the tuned learners land between 1.97 and 2.06, close
to the frozen AutoML specs and the benchmarks of `04`, and none is significantly better
than AR(1). The tuned GLM is worse than `04`'s elastic net (1.83), which tunes λ on
glmnet's full path of 100 values instead of a 10-point grid.

## Scripts, in run order

Every output folder is named after the script that writes it, and figures go to
`output/figures/<same name>/`. Times are from the last `--parallel` run (4 H2O threads per script).

| Script | Needs | Writes | Time |
|---|---|---|---|
| `00_config.R` | | (settings: seed, AutoML budget, benchmark settings; sourced by every script from 03 on) | |
| `00_helpers.R` | 00_config | (shared functions: H2O start/stop, resume, folds, elastic net, random forest, OLS on PCA factors, RMSE, Newey–West DM test, clipping, tuned forest, forward validation, FRED-MD groups) | |
| `01_features_quarterly.R` | `data/raw/FRED-QD-2020-02.csv` | (functions: target + quarterly predictors; R port of our Python pilot) | |
| `02_features_monthly.R` | `data/raw/FRED-MD-2020-02.csv` | (functions: realigned, blocked monthly predictors) | |
| `03_automl_quarterly.R` | 01 | `output/automl_quarterly/`: `predictions.csv`, `folds.csv`, `summary.csv`, `leaderboard_full.csv`, `varimp_full.csv` | ~10 min |
| `04_automl_monthly.R [clip]` | 01, 02 | `output/automl_monthly/` (same files); with `clip`: `output/automl_monthly_clipped/` | ~15 min |
| `05_automl_specs.R` | 01, 02 | `output/mlr3/automl_specs.json`, `glm_h2o_fit_*.csv` | ~2 min |
| `06_mlr3_reassess.R` | 05 | `output/mlr3/`, `output/figures/mlr3/` (frozen specs and tuned learners) | ~3 min on 32 cores |
| `07_robustness_2024.R [clip\|nocovid]` | 01, 02, 2026-10 vintages | `output/automl_2024/`; with `clip` / `nocovid`: `output/automl_2024_clipped/`, `output/automl_2024_nocovid/` | ~16 min |
| `08_run_figures.R [run]` | 03 or 04 | `output/figures/<run>/` (run = `automl_quarterly` or `automl_monthly`) | seconds |
| `09_extra_stats.R` | 03, 04, 06 | `output/extra_stats/` (numbers quoted in the proposal) | seconds |
| `10_proposal_figures.R` | 04, 06, 09 | `output/figures/proposal/` | seconds |
| `11_interpretation.R` | 04 | `output/interpretation/`, `output/figures/interpretation/` (no H2O) | ~2 min |
| `12_review_checks.R` | 04, 04 clip, 07 and its modes | `output/review_checks/`, `output/figures/review_checks/` (no H2O) | ~1 min |
| `13_automl_2008q1.R` | 01, 02, 04 | `output/review_checks/automl_2008q1*.csv`, `output/figures/review_checks/automl_glm_2008q1.png` | ~2 min |

## Reproduce

From the repository root (see the top-level README for installing R, Java and the
pinned packages with `renv::restore()`):

```sh
Rscript run_all.R            # every script above, in order; resumes finished folds
Rscript run_all.R --fresh    # from scratch
```

Or run the scripts one by one in numeric order (`08_run_figures.R` once per run:
`Rscript R/08_run_figures.R automl_quarterly`, then `... automl_monthly`).
03, 04 and 07 (also in their `clip` and `nocovid` modes) are resumable: they skip outer folds already in their `folds.csv`.
Delete their output folder (or use `--fresh`) after changing a setting.
