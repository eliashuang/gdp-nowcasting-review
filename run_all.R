# Run the whole pipeline, in order -----------------------------------------------
#
#   Rscript run_all.R              resume: the AutoML scripts skip outer folds that
#                                  are already in output/ (fast if nothing changed)
#   Rscript run_all.R --fresh      delete the resumable results first and rerun
#                                  everything from scratch (~1-1.5 h)
#   Rscript run_all.R --parallel   run the eight independent H2O jobs (03, 04, 04 clip,
#                                  05, 07, 07 nocovid, 07 clip, 13) at the same time, each
#                                  with its own H2O cluster, then the analyses that don't
#                                  depend on each other (needs ~32 cores and ~16 GB RAM;
#                                  results are identical, it is only faster)
#
# Each step runs in its own R process, so an H2O cluster or variables left over
# from one script cannot affect the next. Settings live in R/00_config.R.

args     <- commandArgs(trailingOnly = TRUE)
fresh    <- "--fresh" %in% args
parallel <- "--parallel" %in% args

# Stage 1: independent H2O experiments, longest first (run at the same time with
#          --parallel: one H2O cluster each, 4 threads each).
# Stage 2: analyses that read stage-1 output. With --parallel, 2a runs at the same
#          time; 2b needs 06's output, so it runs after 2a.
stage1 <- list(
  c("R/07_robustness_2024.R"),                 # robustness check to 2024Q4
  c("R/07_robustness_2024.R", "clip"),         # COVID check: indicators clipped to training range
  c("R/04_automl_monthly.R"),                  # monthly FRED-MD experiment
  c("R/04_automl_monthly.R", "clip"),          # peer-review check: indicators clipped to training range
  c("R/03_automl_quarterly.R"),                # quarterly FRED-QD experiment
  c("R/07_robustness_2024.R", "nocovid"),      # COVID check: COVID years left out of training
  c("R/13_automl_2008q1.R"),                   # peer-review check: AutoML's 2008 Q1 nowcast
  c("R/05_automl_specs.R")                     # AutoML's chosen specs
)
stage2a <- list(
  c("R/06_mlr3_reassess.R"),                   # 05's specs re-assessed in mlr3, and tuned learners
  c("R/08_run_figures.R", "automl_quarterly"),
  c("R/08_run_figures.R", "automl_monthly"),
  c("R/11_interpretation.R"),                  # feature importance, ALE, Shapley (~2 min)
  c("R/12_review_checks.R")                    # peer-review robustness checks (~1 min)
)
stage2b <- list(
  c("R/09_extra_stats.R"),                     # needs 06
  c("R/10_proposal_figures.R")                 # needs 06 and 09
)

if (fresh) {
  resumable <- file.path("output", c("automl_quarterly", "automl_monthly", "automl_2024",
                                     "automl_monthly_clipped", "automl_2024_nocovid",
                                     "automl_2024_clipped"))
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

# Run several steps at once, each in its own R process with its own log file and,
# for H2O, its own port. Stops with the first failed step's log.
run_parallel <- function(steps, max_jobs) {
  dir.create("output/logs", recursive = TRUE, showWarnings = FALSE)
  logs <- file.path("output/logs", paste0(sapply(steps, function(s)   # e.g. 04_automl_monthly_clip.log
    paste(c(sub("\\.R$", "", basename(s[1])), s[-1]), collapse = "_")), ".log"))
  message("\n=== running ", length(steps), " steps, up to ", max_jobs, " at once; logs in output/logs/ ===")
  status <- parallel::mclapply(seq_along(steps), function(i) {
    t0 <- Sys.time()
    st <- system2(rscript, steps[[i]], stdout = logs[i], stderr = logs[i],
                  env = c(paste0("NOWCAST_PORT=", 54321 + 10 * i), "NOWCAST_MEM=2g"))
    c(status = st, minutes = mins(t0))
  }, mc.cores = max_jobs, mc.preschedule = FALSE)
  for (i in seq_along(steps)) {
    if (status[[i]]["status"] != 0) fail(steps[[i]], paste0(status[[i]]["status"], ", see ", logs[i]))
    message(sprintf("--- %s done in %.1f min", paste(steps[[i]], collapse = " "), status[[i]]["minutes"]))
  }
}

t_all <- Sys.time()
if (parallel && .Platform$OS.type == "windows") {
  message("--parallel needs Linux or macOS (forking); running sequentially instead.")
  parallel <- FALSE
}
if (parallel) {
  # H2O: 4 threads per cluster, so as many clusters as the cores allow (8 on 32 cores)
  run_parallel(stage1, max_jobs = max(1L, parallel::detectCores() %/% 4L))
  run_parallel(stage2a, max_jobs = length(stage2a))
  for (s in stage2b) run_one(s)
} else {
  for (s in c(stage1, stage2a, stage2b)) run_one(s)
}

source("R/00_config.R"); source("R/00_helpers.R")
write_session_info()
message(sprintf("\nAll steps finished in %.1f min. Software versions: output/session_info.txt", mins(t_all)))
