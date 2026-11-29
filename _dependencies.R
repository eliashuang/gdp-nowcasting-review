# Packages used only indirectly (so renv's code scan can't see them).
# Never sourced; it only tells renv::snapshot() to record them in renv.lock.
library(xgboost)    # mlr3learners' "regr.xgboost" in R/06_mlr3_reassess.R
