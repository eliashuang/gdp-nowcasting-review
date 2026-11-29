# GDP nowcasting from MONTHLY data (FRED-MD) -----------------------------------
# Data setup follows Arro-Cannarsa & Scheufele (2024, SNB WP 6/2024):
#   1. Monthly indicators, transformed to stationarity with FRED-MD's own codes.
#   2. Ragged edge handled by VERTICAL REALIGNMENT: the information set is fixed
#      at the start of the third month of the quarter being nowcast; each series
#      is shifted so that its latest value published by that date sits in the
#      last slot (Altissimo et al. 2010).
#   3. Mixed frequency handled by BLOCKING: each monthly series becomes three
#      quarterly columns, the three most recent available months
#      (<name>_r0 = latest available, _r1 = one month earlier, _r2 = two).
#   4. Lagged GDP growth (the advance estimate of t-1 is out by then) is added.
# Like the paper (and Kant et al. 2025) this is pseudo real time: publication
# lags are respected, data revisions are not (one FRED-MD vintage, 2020-02).
#
# Publication lag k = months between a series' latest available observation
# and the information date (start of month 3 of the quarter):
#   k = 1  latest value is month 2: financial markets, rates, spreads, FX, oil,
#          stock prices, VXO, consumer sentiment, jobless claims, H.8 bank
#          credit, H.3 reserves / monetary base.
#   k = 2  latest value is month 1 (default): employment report, industrial
#          production, CPI/PPI, housing, retail sales, personal income/PCE,
#          orders, money stock (H.6), help wanted.
#   k = 3  latest value is month 3 of the previous quarter: manufacturing &
#          trade sales/inventories, consumer credit (G.19).
#
# Defines only functions and the two lag lists; sourced by 04-07, 09 and 11. Needs
# 01_features_quarterly.R (quarterly target, fred_transform) to be sourced first.

lag_k1 <- c("S&P 500", "S&P: indust", "S&P div yield", "S&P PE ratio", "FEDFUNDS",
            "CP3Mx", "TB3MS", "TB6MS", "GS1", "GS5", "GS10", "AAA", "BAA",
            "COMPAPFFx", "TB3SMFFM", "TB6SMFFM", "T1YFFM", "T5YFFM", "T10YFFM",
            "AAAFFM", "BAAFFM", "TWEXMMTH", "EXSZUSx", "EXJPUSx", "EXUSUKx",
            "EXCAUSx", "OILPRICEx", "VXOCLSx", "UMCSENTx", "CLAIMSx", "BUSLOANS",
            "REALLN", "INVEST", "TOTRESNS", "NONBORRES", "BOGMBASE")
lag_k3 <- c("CMRMTSPLx", "BUSINVx", "ISRATIOx", "NONREVSL", "CONSPI",
            "DTCOLNVHFNM", "DTCTHFNM")

# read_fred_md(): read a FRED-MD csv. Returns list(date, x = data frame of raw
# series, tcode = named transformation codes). Accepts the official file (',' and
# '.') as well as a copy re-saved by Excel with ';' separators and ',' decimals.
read_fred_md <- function(file) {
  raw <- read.csv(file, sep = ";", dec = ",", check.names = FALSE, stringsAsFactors = FALSE)
  if (ncol(raw) < 10) raw <- read.csv(file, check.names = FALSE, stringsAsFactors = FALSE)
  tcode <- as.numeric(raw[1, -1]); names(tcode) <- names(raw)[-1]
  d <- raw[-1, ]
  date <- as.Date(d$sasdate, "%m.%d.%Y")
  if (anyNA(date)) date <- as.Date(d$sasdate, "%m/%d/%Y")
  list(date = date, x = as.data.frame(lapply(d[-1], as.numeric), check.names = FALSE),
       tcode = tcode)
}

# nowcast_features_monthly(): one row per quarter with quarter, y, GDP_growth_L1
# and, for every FRED-MD series, the columns <series>_r0/_r1/_r2 (the latest three
# months available at the start of month 3 of the quarter). Column names are passed
# through make.names(). The publication lag used for each series is attached as
# attr(df, "pub_lag").
nowcast_features_monthly <- function(
    md_file = here::here("data", "raw", "FRED-MD-2020-02.csv"),
    qd_file = here::here("data", "raw", "FRED-QD-2020-02.csv"),
    start = "1982 Q1", end = "2019 Q4") {
  md <- read_fred_md(md_file)
  X <- as.data.frame(Map(fred_transform, md$x, md$tcode[names(md$x)]), check.names = FALSE)
  ym <- as.integer(format(md$date, "%Y")) * 12 + as.integer(format(md$date, "%m")) - 1

  # quarterly target from FRED-QD (same as the quarterly analysis)
  q  <- nowcast_features(qd_file, start = start, end = end)[, c("quarter", "y", "GDP_growth_L1")]
  qy <- as.integer(substr(q$quarter, 1, 4)); qn <- as.integer(substr(q$quarter, 7, 7))
  m3 <- qy * 12 + qn * 3 - 1                        # month index of 3rd month of quarter

  k <- setNames(rep(2L, ncol(X)), names(X))
  k[intersect(names(k), lag_k1)] <- 1L
  k[intersect(names(k), lag_k3)] <- 3L

  # For series s with lag k: _r0 = month (m3 - k), _r1 = one month before, _r2 = two
  feats <- lapply(names(X), function(s) {
    v <- X[[s]]
    out <- sapply(0:2, function(r) v[match(m3 - k[[s]] - r, ym)])
    out <- matrix(out, ncol = 3, dimnames = list(NULL, paste0(s, "_r", 0:2)))
    out
  })
  F <- as.data.frame(do.call(cbind, feats), check.names = FALSE)
  df <- data.frame(q, F, check.names = FALSE)
  keep <- vapply(df, function(v) !anyNA(v), logical(1))   # drop series with gaps (ACOGNO)
  df <- df[, keep]
  names(df) <- make.names(names(df), unique = TRUE)       # 'S&P 500' -> 'S.P.500' (H2O/formula safe)
  attr(df, "pub_lag") <- k
  df
}
