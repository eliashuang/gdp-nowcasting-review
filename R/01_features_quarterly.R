# GDP nowcasting: build target and predictors from FRED-QD ----------------------
# Port of our earlier Python pilot (same transformations, same lag rules; not part
# of this repository), so the R results are directly comparable with it.
#
# Leakage notes
# - The FRED-QD transformation codes (differences, log-differences) only use
#   the current and past values of each series and have no fitted parameters,
#   so they can be applied once to the whole sample without leaking.
# - Scaling / any fitted preprocessing happens inside each learner, on the
#   training window only (glmnet and H2O standardise internally).
# - Quarterly-only series (national accounts, productivity, flow of funds) are
#   not published when quarter t is nowcast, so they enter lagged one quarter.
#
# Defines only functions (no side effects); sourced by every script from 03 on.

# lag1(): previous value (NA first). fred_transform(): apply a FRED transformation
# code to one series: 1 level, 2 first difference, 3 second difference, 4 log,
# 5 log difference, 6 second log difference, 7 difference of % change.
# Used by both feature builders (FRED-QD here, FRED-MD in 02).
lag1 <- function(x) c(NA, head(x, -1))
fred_transform <- function(x, code) {
  dif <- function(x) x - lag1(x)
  switch(as.character(code),
    "1" = x, "2" = dif(x), "3" = dif(dif(x)), "4" = log(x),
    "5" = dif(log(x)), "6" = dif(dif(log(x))), "7" = dif(x / lag1(x) - 1))
}

# nowcast_features(): read a FRED-QD csv and return one row per quarter with
#   quarter        "1982 Q1", ...
#   y              target: annualised q/q growth of real GDP, 400 * dlog(GDPC1), in %
#   <series>       monthly-based series, transformed, same quarter
#   <series>_L1    quarterly-only series, transformed, lagged one quarter
#   GDP_growth_L1  last quarter's GDP growth
# Only series without missing values over start..end are kept.

nowcast_features <- function(file = here::here("data", "raw", "FRED-QD-2020-02.csv"),
                             start = "1982 Q1", end = "2019 Q4") {
  raw   <- read.csv(file, check.names = FALSE, stringsAsFactors = FALSE)
  tcode <- suppressWarnings(as.numeric(raw[2, -1]))       # row 2 = transformation codes
  names(tcode) <- names(raw)[-1]
  d     <- raw[-(1:2), ]
  d     <- d[d$sasdate != "" & !is.na(d$sasdate), ]
  dates <- as.Date(d$sasdate, format = "%m/%d/%Y")
  qtr   <- paste0(format(dates, "%Y"), " Q", (as.integer(format(dates, "%m")) - 1) %/% 3 + 1)
  d     <- as.data.frame(lapply(d[-1], as.numeric), check.names = FALSE)

  X <- as.data.frame(Map(fred_transform, d, tcode[names(d)]), check.names = FALSE)
  y <- 400 * fred_transform(d$GDPC1, 5)                   # 5 = log difference: annualised q/q growth, %

  # Which series are quarterly-only (published after the quarter ends)? Same rules
  # as the Python pilot: all national-accounts columns (the file lists them first,
  # up to OUTMS); productivity, unit labour cost and flow-of-funds series, found by
  # name prefix + suffix (minus four monthly series those patterns also catch);
  # and a hand-checked list of remaining quarterly series.
  cols <- names(d)
  nipa <- cols[seq_len(match("OUTMS", cols))]
  pref <- grepl("^(D|OPH|ULC|COMPR|TLBS|TABS|TNW|TTAABS)", cols)
  suff <- grepl("(SBEA|BS|NFB|MFG|x|S)$", cols)
  extra_q <- c("PCECTPI", "PCEPILFE", "GDPCTPI", "GPDICTPI", "IPDBS", "RCPHBS", "UNLPNBS",
               "LIABPIx", "NWPIx", "TARESAx", "HNOREMQ027Sx", "TFAABSHNOx", "CNCFx",
               "B020RE1Q156NBEA", "B021RE1Q156NBEA", "GFDEGDQ188S", "GFDEBTNx",
               "A014RE1Q156NBEA", "A823RL1Q225SBEA", "Y033RC1Q027SBEAx", "TABSHNOx",
               "TLBSHNOx", "TNWBSHNOx")
  quarterly <- union(union(nipa, setdiff(cols[pref & suff],
                     c("DMANEMP", "DRIWCIL", "DTCOLNVHFNM", "DTCTHFNM"))), extra_q)
  quarterly <- sort(intersect(quarterly, cols))

  Fq <- as.data.frame(lapply(X[quarterly], lag1), check.names = FALSE)
  names(Fq) <- paste0(quarterly, "_L1")
  F <- cbind(X[setdiff(cols, quarterly)], Fq)
  F$GDP_growth_L1 <- lag1(y)
  F$GDPC1_L1 <- NULL

  df <- data.frame(quarter = qtr, y = y, F, check.names = FALSE)
  df <- df[match(start, qtr):match(end, qtr), ]
  keep <- vapply(df, function(v) !anyNA(v), logical(1))    # series complete over the sample
  df <- df[, keep]
  rownames(df) <- NULL
  df
}
