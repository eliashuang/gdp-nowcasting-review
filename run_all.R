# Run the whole pipeline, in order -----------------------------------------------
#
#   Rscript run_all.R              resume: the AutoML scripts skip outer folds that
#                                  are already in output/ (fast if nothing changed)
#   Rscript run_all.R --fresh      delete the resumable results first and rerun
#                                  everything from scratch (~1-1.5 h)
#   Rscript run_all.R --parallel   run the four independent H2O experiments
#                                  (03, 04, 05, 07) at the same time, each with its
#                                  own H2O cluster (needs ~16 cores and ~16 GB RAM;
#                                  results are identical, it is only faster)
#
# Each step runs in its own R process, so an H2O cluster or variables left over
# from one script cannot affect the next. Settings live in R/00_config.R.

args     <- commandArgs(trailingOnly = TRUE)
fresh    <- "--fresh" %in% args
parallel <- "--parallel" %in% args

# Stage 1: independent experiments (may run in parallel).
# Stage 2: figures and analyses that read stage-1 output, in this order.
stage1 <- list(
  c("R/03_automl_quarterly.R"),                # quarterly FRED-QD experiment
  c("R/04_automl_monthly.R"),                  # monthly FRED-MD experiment
  c("R/05_automl_specs.R"),                    # AutoML's chosen specs
  c("R/07_robustness_2024.R")                  # robustness check to 2024Q4
)
stage2 <- list(
  c("R/06_mlr3_reassess.R"),                   # 05's specs re-assessed in mlr3
  c("R/08_run_figures.R", "automl_quarterly"),
  c("R/08_run_figures.R", "automl_monthly"),
  c("R/09_extra_stats.R"),
  c("R/10_proposal_figures.R"),
  c("R/11_interpretation.R")                  # feature importance, ALE, Shapley (~3 min)
)

if (fresh) {
  resumable <- file.path("output", c("automl_quarterly", "automl_monthly", "automl_2024"))
  message("--fresh: deleting ", paste(resumable, collapse = ", "))
  unlink(resumable, recursive = TRUE)
}

rscript <- file.path(R.home("bin"), "Rscript")
mins    <- function(t0) as.numeric(difftime(Sys.time(), t0, units = "mins"))
fail    <- function(s, status) stop(s[1], " failed (exit status ", status, "); fix it and rerun ",
                                    "run_all.R without --fresh to resume.", call. = FALSE)
run_one <- function(s, env = character()) {
  message("\n=== ", paste(s, collapse = " "), " ===")
  t0 <- Sys.time()
  status <- system2(rscript, s, env = env)
  if (status != 0) fail(s, status)
  message(sprintf("--- %s done in %.1f min", s[1], mins(t0)))
}

t_all <- Sys.time()
if (parallel && .Platform$OS.type == "windows") {
  message("--parallel needs Linux or macOS (forking); running sequentially instead.")
  parallel <- FALSE
}
if (parallel) {
  dir.create("output/logs", recursive = TRUE, showWarnings = FALSE)
  message("--parallel: running ", length(stage1), " H2O experiments at once; logs in output/logs/")
  logs <- file.path("output/logs", sub("\\.R$", ".log", sapply(stage1, function(s) basename(s[1]))))
  status <- parallel::mclapply(seq_along(stage1), function(i) {
    t0 <- Sys.time()
    st <- system2(rscript, stage1[[i]], stdout = logs[i], stderr = logs[i],
                  env = c(paste0("NOWCAST_PORT=", 54321 + 10 * i), "NOWCAST_MEM=4g"))
    c(status = st, minutes = mins(t0))
  }, mc.cores = length(stage1), mc.preschedule = FALSE)
  for (i in seq_along(stage1)) {
    if (status[[i]]["status"] != 0) fail(stage1[[i]], paste0(status[[i]]["status"], ", see ", logs[i]))
    message(sprintf("--- %s done in %.1f min", stage1[[i]][1], status[[i]]["minutes"]))
  }
} else {
  for (s in stage1) run_one(s)
}
for (s in stage2) run_one(s)

source("R/00_config.R"); source("R/00_helpers.R")
write_session_info()
message(sprintf("\nAll steps finished in %.1f min. Software versions: output/session_info.txt", mins(t_all)))
