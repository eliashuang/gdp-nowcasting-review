# Nowcasting US GDP growth with H2O AutoML

Group project for *Introduction to Machine Learning in R* (University of St.Gallen, Prof. Clemens Stachl).

This repository is the **code-and-results copy for review**: everything needed to rerun the
analysis (scripts, data, pinned packages, committed outputs). The proposal document is not
included. See [How to review](#how-to-review) below.

**Question.** Can H2O AutoML nowcast US real GDP growth better than simple benchmarks
(AR(1), LASSO, ridge, elastic net, random forest, OLS on PCA factors) once it is evaluated
honestly, i.e. with nested, time-ordered resampling?

**Short answer.** No evidence of a difference: AutoML beats AR(1) with quarterly
predictors, but simple penalised regressions do as well or better everywhere, and none of
the differences between the good models are statistically significant (Diebold–Mariano
test with Newey–West standard errors). The ranking is decided by the 8 quarters of
2008–09. Industrial production and the labour market carry the nowcasts; in 2008 they
pointed down too slowly. AutoML's worst nowcast (+9.4 for 2008 Q1, actual −2.3) comes from
one extreme value of non-borrowed reserves; with indicators clipped to their training
range AutoML improves to 2.02, though still not significantly better than AR(1). Full
tables, the peer-review robustness checks (crisis, COVID, first-release GDP, tuning) and
the interpretation: [`R/README.md`](R/README.md).

| Outer-loop RMSE, 2000Q1–2019Q4 (80 nowcasts) | Best model | AutoML leader | AR(1) |
|---|---|---|---|
| Quarterly predictors (FRED-QD, 234 series) | LASSO 1.53 | 1.68 | 2.31 |
| Monthly predictors, ragged edge (FRED-MD, 378 columns) | Elastic net 1.83 | 2.45 | 2.31 |
| AutoML's specs re-assessed in mlr3 (monthly) | GLM (ridge) 1.97 | – | 2.31 |
| Learners tuned in mlr3 by grid search (monthly) | Random forest 1.97 | – | 2.31 |

## Quick start

**1. Install R (≥ 4.5) and Java (11 or newer; H2O runs on Java).**

| OS | Command |
|---|---|
| Ubuntu / Debian | `sudo apt install r-base r-base-dev default-jdk libcurl4-openssl-dev libssl-dev libxml2-dev` |
| macOS | `brew install r openjdk` (or the installer from [cran.r-project.org](https://cran.r-project.org)) |
| Windows | Use [WSL](https://learn.microsoft.com/windows/wsl/install) (Ubuntu) and follow the Ubuntu line: H2O has no XGBoost backend on native Windows, and the scripts stop rather than run without it |

RStudio is optional but convenient: [posit.co/download/rstudio-desktop](https://posit.co/download/rstudio-desktop/).

**2. Get the code and the exact package versions.**

```sh
git clone https://github.com/eliashuang/gdp-nowcasting-review.git
cd gdp-nowcasting-review
Rscript -e 'renv::restore()'      # or open the .Rproj in RStudio and run renv::restore()
```

The project uses [renv](https://rstudio.github.io/renv/): `renv.lock` pins every package,
including **h2o 3.46.0.12**, which comes from H2O's own repository (CRAN has an older
version, and AutoML results depend on the h2o version). The first restore compiles packages
from source on Linux and takes 10–20 minutes. The data are already in `data/raw/`.

**3. Run the pipeline.**

```sh
Rscript run_all.R            # resumes: skips results that already exist
Rscript run_all.R --fresh    # reruns everything from scratch
Rscript run_all.R --fresh --parallel   # same, 8 H2O jobs at once (~32 cores, 16 GB RAM)
```

Or run single scripts from `R/` in RStudio, in numeric order. Settings (seed, number of
AutoML models, benchmark settings) are in [`R/00_config.R`](R/00_config.R); the functions
the scripts share are in [`R/00_helpers.R`](R/00_helpers.R). H2O uses 4 threads and 6 GB
by default; if your machine has less than 8 GB of RAM, lower that first:
`options(nowcast.mem = "3g")`.

## Reproducibility

- **Same models everywhere.** AutoML searches GLM, GBM, XGBoost, random forest (DRF/XRT)
  and stacked ensembles; only DeepLearning is excluded (`exclude_algos` in `R/00_config.R`).
  H2O has no XGBoost backend on native Windows, so the H2O scripts stop with an error there
  instead of silently training fewer models. Use Linux, macOS or WSL.
- **Checked determinism.** `Rscript tests/check_reproducibility.R` runs one AutoML fold twice
  in parallel and checks the two runs agree exactly (~1 min). Run it once on a new machine.
- **Fixed randomness.** One seed for everything; AutoML is limited by a model count, not a
  time budget; H2O uses a fixed number of threads (4), because its results can depend on
  how many threads split the data.
- **Pinned software.** `renv.lock` for R packages. Each full run writes
  `output/session_info.txt`.
- **Fixed data.** Official St. Louis Fed vintages (2020-02 for the main analysis), committed
  in `data/raw/` (see [`data/README.md`](data/README.md)).

## Repository layout

```
.
├── run_all.R                    runs the whole pipeline in order
├── R/                           analysis scripts, numbered in run order (see R/README.md)
│   ├── 00_config.R              settings (seed, AutoML budget, benchmark settings)
│   ├── 00_helpers.R             shared functions used by the scripts
│   ├── 01_features_quarterly.R  FRED-QD -> target + quarterly predictors
│   ├── 02_features_monthly.R    FRED-MD -> ragged-edge monthly predictors
│   ├── 03_automl_quarterly.R    nested AutoML experiment, quarterly predictors
│   ├── 04_automl_monthly.R      nested AutoML experiment, monthly predictors
│   ├── 05_automl_specs.R        extract AutoML's chosen hyperparameters
│   ├── 06_mlr3_reassess.R       re-assess those specs in mlr3
│   ├── 07_robustness_2024.R     robustness check to 2024Q4 (2026-10 vintages)
│   ├── 08_run_figures.R         figures for one AutoML run
│   ├── 09_extra_stats.R         extra statistics (crisis split, DM tests, data facts)
│   ├── 10_proposal_figures.R    summary figures (sized for the proposal document)
│   ├── 11_interpretation.R      feature importance, ALE, Shapley values (Molnar's book)
│   ├── 12_review_checks.R       peer-review robustness checks (crisis, COVID, first release)
│   └── 13_automl_2008q1.R       why AutoML nowcast +9.4% for 2008 Q1 (H2O)
├── data/
│   ├── raw/                     FRED-MD / FRED-QD vintages, named by vintage (committed)
│   └── fred_md_groups.csv       FRED-MD series -> 8 groups (McCracken & Ng 2016)
├── output/                      everything R/ produces; one folder per script
│   ├── automl_quarterly/        from 03
│   ├── automl_monthly/          from 04
│   ├── mlr3/                    from 05 and 06
│   ├── automl_2024/             from 07
│   ├── extra_stats/             from 09
│   ├── automl_monthly_clipped/, automl_2024_clipped/, automl_2024_nocovid/
│   │                            from 04 / 07 with "clip" or "nocovid" (peer-review checks)
│   ├── interpretation/          from 11
│   ├── review_checks/           from 12 and 13
│   ├── figures/                 PNGs, in folders with the same names (+ proposal/ from 10)
│   └── session_info.txt         R and package versions of the last full run
├── tests/                       check_reproducibility.R: is AutoML deterministic here?
├── renv.lock, renv/             pinned R package versions
└── _dependencies.R              packages renv can't detect on its own (never sourced)
```

## How to review

1. **Read** `R/README.md` (design, results, script table), then the scripts in numeric
   order. Every script starts with what it reads, what it writes and how to run it.
2. **Check your setup** (~2 min): `Rscript tests/check_reproducibility.R`. It runs one
   AutoML fold twice and checks that the two runs agree and match the committed results.
3. **Rerun everything** (optional, ~20 min to 2 h): `Rscript run_all.R --fresh` (add
   `--parallel` on a machine with many cores). Then `git status` shows which committed outputs
   changed. Expected: only the H2O model IDs (they contain a timestamp), the `minutes`
   column in `folds.csv` and `output/session_info.txt`; everything else should come out byte-identical.
4. **Comment** in a GitHub issue, or open a pull request with suggested changes.
