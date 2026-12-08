# Data

Raw data lives in `data/raw/` and is committed, so the scripts run from a fresh clone.

| Field | Value |
|---|---|
| Source / URL | FRED-MD and FRED-QD, Federal Reserve Bank of St. Louis: https://www.stlouisfed.org/research/economists/mccracken/fred-databases |
| License / terms of use | Free to download for research. Cite McCracken & Ng (2016) for FRED-MD and McCracken & Ng (2020) for FRED-QD. |
| File name(s) | `data/raw/FRED-MD-2020-02.csv` (monthly, vintage 2020-02), `data/raw/FRED-QD-2020-02.csv` (quarterly, vintage 2020-02) |
| Rows (observations) | 152 quarters, 1982Q1 to 2019Q4 (raw FRED-MD file: 733 months x 127 series) |
| Target variable | `y` = annualised quarter-on-quarter growth of US real GDP, 400 * dlog(GDPC1), in % |
| Task type | regression |

## Predictors

- **Main set (FRED-MD):** 127 monthly series. ACOGNO is dropped because 27% of its months are missing
  in the sample. The other 126 series are made stationary with the FRED-MD transformation codes,
  realigned to what was published at the start of the third month of the quarter, and each one is
  split into its three latest available months. This gives 378 predictors, plus last quarter's GDP growth.
- **Comparison set (FRED-QD):** quarterly series, with quarterly-only series lagged by one quarter
  (see `R/01_features_quarterly.R`).

## How to get it

1. Open the St. Louis Fed page above.
2. FRED-MD: download the historical vintages zip (2015-01 to 2025-12) and save `2020-02.csv` as
   `data/raw/FRED-MD-2020-02.csv`. The scripts also read the copy saved with `;` separators and
   `,` decimals (see `R/README.md`).
3. FRED-QD: download "Historical Vintages of FRED-QD 2018-05 to 2025-12" (.zip) in the browser (the site blocks downloads from R), take `FRED-QD_2020m02.csv` and save it as `data/raw/FRED-QD-2020-02.csv`.

## Files in `data/raw/`

The four FRED files come from the St. Louis Fed page above (downloaded 2026-11-24).

| File | Vintage | Used by |
|---|---|---|
| `FRED-MD-2020-02.csv` | 2020-02 (historical vintages zip) | main analysis |
| `FRED-QD-2020-02.csv` | 2020-02 (`FRED-QD_2020m02.csv`) | main analysis |
| `FRED-MD-2026-10.csv` | 2026-10 | robustness check, `07_robustness_2024.R` |
| `FRED-QD-2026-10.csv` | 2026-10 | robustness check, `07_robustness_2024.R` |
| `routput_first_second_third.xlsx` | first, second, third and most recent estimate of every quarter (file updated 2026-11-25) | first-release target, `12_review_checks.R` |

`routput_first_second_third.xlsx` is real GNP/GDP growth (variable ROUTPUT) from the
[Real-Time Data Set for Macroeconomists](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/routput)
of the Federal Reserve Bank of Philadelphia, downloaded 2026-12-08 (free to use with
citation). Growth there is the compounded annual rate 100 · ((X_t / X_t-1)^4 − 1);
`12_review_checks.R` converts it to our target's scale with 100 · log(1 + g / 100). Its
"most recent" column matches the 2026-10 FRED-QD target to within 0.005 points over
1982–2024, the sample we use (the file is a month newer, so later quarters can differ).

The GDP target from this FRED-QD file differs by up to 1.46 percentage points from the one
behind results committed before 2026-11-24, so those results are not reproduced by it.

## `data/fred_md_groups.csv`

Maps each FRED-MD series to one of the 8 groups of McCracken & Ng (2016, Table/Appendix of
the FRED-MD paper): output & income, labour market, housing, consumption/orders/inventories,
money & credit, interest & exchange rates, prices, stock market. Entered by hand from that
table (the St. Louis Fed appendix file can't be downloaded by script); it also covers the
successor series in the 2026-10 vintage (TWEXAFEGSMTHx, VIXCLSx). Used by
`R/11_interpretation.R`, which stops if a predictor has no group.
