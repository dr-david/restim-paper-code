configure_toolchain <- function() {
  if (Sys.info()[["sysname"]] != "Darwin") return(invisible(NULL))
  # Probe real linking: an installed SDK can be newer than Apple's linker.
  # These environment changes apply only to this R process and its children.
  Sys.setenv(PATH = paste("/usr/bin", "/bin", Sys.getenv("PATH"), sep = .Platform$path.sep))
  if (!nzchar(Sys.getenv("MACOSX_DEPLOYMENT_TARGET"))) {
    Sys.setenv(MACOSX_DEPLOYMENT_TARGET = if (Sys.info()[["machine"]] == "arm64") "11.0" else "10.15")
  }
  probe <- tempfile("toolchain-")
  dir.create(probe)
  on.exit(unlink(probe, recursive = TRUE), add = TRUE)
  source <- file.path(probe, "check.cpp")
  exe <- file.path(probe, "check")
  writeLines("int main() { return 0; }", source)
  candidates <- unique(c(Sys.getenv("SDKROOT"), "",
    "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
    Sys.glob("/Library/Developer/CommandLineTools/SDKs/MacOSX*.sdk")))
  for (sdk in candidates) {
    if (nzchar(sdk) && !dir.exists(sdk)) next
    if (nzchar(sdk)) Sys.setenv(SDKROOT = sdk) else Sys.unsetenv("SDKROOT")
    output <- suppressWarnings(system2("/usr/bin/clang++",
      c(shQuote(source), "-o", shQuote(exe)), stdout = TRUE, stderr = TRUE))
    if (is.null(attr(output, "status")) && file.exists(exe)) {
      sdk_path <- if (nzchar(sdk)) normalizePath(sdk) else
        system2("/usr/bin/xcrun", "--show-sdk-path", stdout = TRUE)
      Sys.setenv(SDKROOT = sdk_path)
      message("Using macOS SDK: ", sdk_path)
      return(invisible(sdk_path))
    }
  }
  stop("No installed macOS SDK passed a C++ link check. Update Apple's Command Line Tools.")
}

# EpiSewer main e542b98 declares a free 1x1 changepoint parameter even when
# changepoints are disabled. Its prior is inside `if (R_use_scp)`, leaving
# an improper, unused nuisance direction for GP models. Remove that direction.
prepare_stan_model <- function(cache) {
  original <- system.file("stan", package = "EpiSewer")
  files <- sort(list.files(original, recursive = TRUE, full.names = TRUE))
  files <- files[grepl("\\.(stan|txt)$", files)]
  source_hash <- digest::digest(vapply(files, digest::digest, character(1),
    algo = "sha256", file = TRUE), algo = "sha256")
  old <- "array[R_use_scp ? scp_n_knots[1] : 1] vector[R_use_scp ? (scp_break_dist[1]-1) : 1] scp_break_delays_raw;"
  new <- "array[R_use_scp ? scp_n_knots[1] : 0] vector[R_use_scp ? (scp_break_dist[1]-1) : 0] scp_break_delays_raw;"
  source <- readLines(file.path(original, "EpiSewer_main.stan"))
  stopifnot(sum(grepl(old, source, fixed = TRUE)) == 1)
  patch <- list(reason = "Remove unregularized unused changepoint parameter when R_use_scp is false",
    original_source_sha256 = source_hash, old = old, replacement = new)
  key <- substr(digest::digest(patch, algo = "sha256"), 1, 16)
  folder <- file.path(cache, paste0("stan_", key))
  if (!file.exists(file.path(folder, "patch.json"))) {
    dir.create(folder, recursive = TRUE, showWarnings = FALSE)
    inputs <- list.files(original, full.names = TRUE)
    inputs <- inputs[dir.exists(inputs) | grepl("\\.(stan|txt)$", inputs)]
    stopifnot(all(file.copy(inputs, folder,
      recursive = TRUE, overwrite = TRUE)))
    source <- gsub(old, new, source, fixed = TRUE)
    writeLines(source, file.path(folder, "EpiSewer_main.stan"))
    write_json(patch, file.path(folder, "patch.json"))
  }
  list(folder = folder, patch = patch,
    model_sha256 = digest::digest(file.path(folder, "EpiSewer_main.stan"), algo = "sha256", file = TRUE))
}

# Run the pinned Stan model with the same CLI options as the original fit.
run_cli <- function(job_result, output) {
  job <- job_result$job
  stan_dir <- job$fit_opts$model$model_folder
  executable <- file.path(stan_dir, "EpiSewer_main")
  if (!file.exists(executable)) stop("Compile the patched EpiSewer model first.")
  if (file.info(executable)$mtime < file.info(file.path(stan_dir, "EpiSewer_main.stan"))$mtime) {
    stop("The compiled EpiSewer model is older than its source.")
  }
  # Match EpiSewer::fit_model's scalar/one-element-array conversion exactly.
  scalar_data <- readLines(file.path(stan_dir, "scalar_data_vars.txt"))
  scalar_params <- readLines(file.path(stan_dir, "scalar_param_vars.txt"))
  shape_arrays <- function(values, scalars) {
    for (name in names(values)) {
      value <- values[[name]]
      if (length(value) == 1 && is.null(dim(value)) && !name %in% scalars) {
        values[[name]] <- as.array(value)
      }
    }
    values
  }
  data_path <- file.path(output, "stan/data.json")
  init_path <- file.path(output, "stan/init.json")
  cmdstanr::write_stan_json(shape_arrays(job$data, scalar_data), data_path)
  cmdstanr::write_stan_json(shape_arrays(job$init, scalar_params), init_path)
  sampler <- job$fit_opts$sampler
  stopifnot(!isTRUE(sampler$init_pathfinder))
  files <- file.path(output, "stan", paste0("chain-", seq_len(sampler$chains), ".csv"))
  status <- parallel::mclapply(seq_len(sampler$chains), function(chain) {
    log <- file.path(output, "stan", paste0("chain-", chain, ".log"))
    args <- c("sample", paste0("num_warmup=", sampler$iter_warmup),
      paste0("num_samples=", sampler$iter_sampling), "adapt", paste0("delta=", sampler$adapt_delta),
      "algorithm=hmc", "engine=nuts", paste0("max_depth=", sampler$max_treedepth),
      paste0("stepsize=", sampler$step_size), "data", paste0("file=", shQuote(data_path)),
      paste0("init=", shQuote(init_path)), "random", paste0("seed=", sampler$seed),
      paste0("id=", chain), "output", paste0("file=", shQuote(files[[chain]])),
      paste0("profile_file=", shQuote(file.path(output, "stan", paste0("profile-", chain, ".csv")))),
      "sig_figs=18", paste0("refresh=", sampler$refresh))
    writeLines(paste(shQuote(executable), paste(args, collapse = " ")), paste0(log, ".command"))
    system2(executable, args, stdout = log, stderr = log)
  }, mc.cores = if (.Platform$OS.type == "windows") 1L else sampler$parallel_chains,
    mc.preschedule = FALSE)
  if (any(vapply(status, function(code) !identical(code, 0L), logical(1)))) {
    stop("A CmdStan chain failed; inspect the chain logs in ", file.path(output, "stan"))
  }
  imported <- cmdstanr::as_cmdstan_fit(files, check_diagnostics = FALSE)
  result <- EpiSewer::EpiSewerJobResult(fit_res = imported, job = job,
    stan_model = list(model_filename = "EpiSewer_main.stan", model_folder = stan_dir,
      backend = "CmdStan CLI", executable_sha256 = digest::digest(executable, algo = "sha256", file = TRUE)),
    checksums = list(data = digest::digest(job$data, algo = "sha256"),
      init = digest::digest(job$init, algo = "sha256")))
  result
}
