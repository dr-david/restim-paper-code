# Fit the EpiSewer wastewater comparator for S1.

build_episewer_job <- function(measurements, generation, model_folder, sampler) {
  job <- EpiSewer::EpiSewer(
    measurements = model_measurements(
      concentrations = concentrations_observe(measurements = measurements),
      noise = noise_estimate(distribution = "gamma"), LOD = LOD_none()),
    sampling = model_sampling(outliers = outliers_none(), sample_effects = sample_effects_none()),
    sewage = model_sewage(flows = flows_assume(flow_constant = 1),
      residence_dist = residence_dist_assume(residence_dist = c(1))),
    shedding = model_shedding(
      shedding_dist = shedding_dist_assume(shedding_dist = c(1, 0), shedding_reference = "infection"),
      load_per_case = load_per_case_assume(load_per_case = 1), load_variation = load_variation_none()),
    infections = model_infections(
      generation_dist = generation_dist_assume(generation_dist = generation),
      R = R_estimate_gp(), seeding = seeding_estimate_rw(), infection_noise = infection_noise_none()),
    forecast = model_forecast(horizon = horizon_none()),
    fit_opts = set_fit_opts(sampler = do.call(sampler_stan_mcmc, sampler),
      model = model_stan_opts(model_folder = model_folder, package = NULL)),
    results_opts = set_results_opts(fitted = TRUE, summary_intervals = c(0.5, 0.9, 0.95)),
    run_fit = FALSE)
  stopifnot(identical(as.numeric(job$job$data$shedding_dist), c(1, 0)), !job$job$data$R_use_scp)
  # The patched model has zero dimensions for this inactive parameter.
  job$job$init$scp_break_delays_raw <- NULL
  job
}

compile_episewer <- function(folder, cmdstan) {
  executable <- file.path(folder, "EpiSewer_main")
  if (!file.exists(executable) ||
      file.info(executable)$mtime < file.info(file.path(folder, "EpiSewer_main.stan"))$mtime) {
    configure_toolchain()
    arch <- if (Sys.info()[["sysname"]] == "Darwin") paste0("arch=", Sys.info()[["machine"]])
    status <- system2("make", c("-C", shQuote(cmdstan), shQuote(executable),
      paste0("STANCFLAGS=", shQuote(paste0("--include-paths=", folder))), arch))
    if (status != 0L) stop("Could not compile the patched EpiSewer model.", call. = FALSE)
  }
}

fit_episewer <- function(args) {
  if (length(args) > 2L) {
    stop("Usage: Rscript analysis/zurich/s1/fit_episewer.R [measurements.csv] [output-dir]", call. = FALSE)
  }
  input <- if (length(args) >= 1L) args[[1]] else file.path("output", "zurich-episewer", "measurements.csv")
  output <- if (length(args) == 2L) args[[2]] else file.path("output", "zurich-episewer")
  generation <- generation_kernel()
  library(EpiSewer)
  measurements <- read.csv(input)
  measurements$date <- as.Date(measurements$date)
  stopifnot(nrow(measurements) > 0L, !anyNA(measurements$date),
    !is.unsorted(measurements$date, strictly = TRUE),
    all(is.finite(measurements$concentration)), all(measurements$concentration > 0))

  if (nzchar(Sys.getenv("CMDSTAN"))) cmdstanr::set_cmdstan_path(Sys.getenv("CMDSTAN"))
  cmdstan <- cmdstanr::cmdstan_path()
  cmdstan_version <- as.character(cmdstanr::cmdstan_version())
  if (!identical(cmdstan_version, "2.40.0")) {
    stop("Set CMDSTAN to the CmdStan 2.40.0 installation documented in the README.", call. = FALSE)
  }
  dir.create(output, recursive = TRUE, showWarnings = FALSE)
  output <- normalizePath(output)
  stan_model <- prepare_stan_model(file.path(output, "model"))
  compile_episewer(stan_model$folder, cmdstan)

  sampler <- list(chains = 4L, parallel_chains = 4L, iter_warmup = 1000L, iter_sampling = 1000L,
    adapt_delta = .99, max_treedepth = 15L, init_pathfinder = FALSE, seed = 20261111L, refresh = 100L)
  dir.create(file.path(output, "stan"), showWarnings = FALSE)
  sampler$output_dir <- file.path(output, "stan")
  job <- build_episewer_job(measurements, generation, stan_model$folder, sampler)
  result <- run_cli(job, output)
  if (is.null(result$fitted) || inherits(result$summary, "try-error") ||
      !is.data.frame(result$summary$R)) {
    stop("EpiSewer fitting or posterior summarization failed. Inspect the CmdStan chain logs.", call. = FALSE)
  }
  write.csv(result$summary$R, file.path(output, "R.csv"), row.names = FALSE)
  write.csv(result$fitted$diagnostic_summary(), file.path(output, "sampler_diagnostics.csv"), row.names = FALSE)
  write_json(list(config = list(generation_mean_days = generation_mean_days,
      generation_sd_days = generation_sd_days, shedding_dist = c(1, 0)),
    generation_dist = generation, sampler = sampler[names(sampler) != "output_dir"],
    measurements_sha256 = digest::digest(input, algo = "sha256", file = TRUE),
    n_measurements = nrow(measurements), EpiSewer_sha = episewer_revision, CmdStan_version = cmdstan_version,
    stan_model_sha256 = stan_model$model_sha256, backend = "CmdStan CLI"),
    file.path(output, "manifest.json"))
  message("Wrote the EpiSewer comparison to ", output)
}

if (sys.nframe() == 0L) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1]])
  workflow <- dirname(normalizePath(script))
  source(file.path(workflow, "common.R"))
  source(file.path(workflow, "episewer_stan.R"))
  fit_episewer(commandArgs(TRUE))
}
