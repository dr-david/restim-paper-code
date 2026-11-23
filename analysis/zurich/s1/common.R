episewer_revision <- "e542b98f01281f7ce1046c4d69453e56e57f7100"
generation_mean_days <- 5
generation_sd_days <- 2

generation_kernel <- function() {
  if (!requireNamespace("EpiSewer", quietly = TRUE)) {
    stop("Load the R environment documented in the README.", call. = FALSE)
  }
  revision <- utils::packageDescription("EpiSewer")$RemoteSha
  if (!identical(revision, episewer_revision)) {
    stop("Restore the EpiSewer revision recorded in renv.lock.", call. = FALSE)
  }
  EpiSewer::get_discrete_gamma(gamma_mean = generation_mean_days,
    gamma_sd = generation_sd_days, include_zero = FALSE)
}

write_json <- function(value, path) {
  jsonlite::write_json(value, path, auto_unbox = TRUE, pretty = TRUE, digits = NA)
}
