# Exact per-window EpiEstim posteriors for the clinical comparisons in S1.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1]])
source(file.path(dirname(normalizePath(script)), "common.R"))

args <- commandArgs(TRUE)
if (length(args) > 2L) {
  stop("Usage: Rscript analysis/zurich/s1/fit_epiestim.R [input-dir] [output-dir]", call. = FALSE)
}
input_dir <- if (length(args) >= 1L) args[[1]] else file.path("data", "raw")
output_dir <- if (length(args) == 2L) args[[2]] else file.path("output", "zurich-epiestim")
start <- as.Date("2021-03-01")
end <- as.Date("2021-10-31")
history_days <- 56L
date_grid <- seq(start - history_days, end, by = "day")
window_days <- 28L
prior_mean <- prior_sd <- 5
si <- c(0, generation_kernel())
stopifnot(all(si >= 0), abs(sum(si) - 1) < 1e-12,
  history_days >= length(si) - 1 + window_days)

fit_series <- function(filename, column, series) {
  data <- read.csv(file.path(input_dir, filename))
  dates <- as.Date(data$Date)
  keep <- !is.na(dates) & dates %in% date_grid
  incidence <- data[[column]][keep]
  order <- order(dates[keep])
  stopifnot(isTRUE(all.equal(dates[keep][order], date_grid, tolerance = 0)),
    length(incidence) == length(date_grid),
    all(is.finite(incidence)), all(incidence >= 0), all(incidence %% 1 == 0))
  incidence <- as.integer(incidence[order])
  infectivity <- vapply(seq_along(incidence), function(day) {
    lags <- seq_len(min(day - 1L, length(si) - 1L))
    sum(incidence[day - lags] * si[lags + 1L])
  }, numeric(1))

  ends <- which(date_grid >= start & date_grid <= end)
  starts <- ends - window_days + 1L
  counts <- vapply(seq_along(ends), function(i) sum(incidence[starts[[i]]:ends[[i]]]), numeric(1))
  exposure <- vapply(seq_along(ends), function(i) sum(infectivity[starts[[i]]:ends[[i]]]), numeric(1))
  shape <- (prior_mean / prior_sd)^2 + counts
  rate <- prior_mean / prior_sd^2 + exposure
  data.frame(date = date_grid[ends], window_start = date_grid[starts], window_end = date_grid[ends],
    series = series, window_days = window_days,
    exploratory_proxy = series == "hospital_occupancy_proxy",
    gamma_shape = shape, gamma_rate = rate,
    R_lower90 = qgamma(.05, shape, rate = rate),
    R_median = qgamma(.5, shape, rate = rate),
    R_upper90 = qgamma(.95, shape, rate = rate))
}

posterior <- rbind(
  fit_series("covid19_cases_switzerland_openzh-phase2.csv", "ZH_diff", "cases"),
  fit_series("covid19_hospitalized_switzerland_openzh-phase2.csv", "ZH", "hospital_occupancy_proxy")
)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(posterior, file.path(output_dir, "posterior_summary.csv"), row.names = FALSE)
write_json(list(config = list(date_start = as.character(start), date_end = as.character(end),
    history_days = history_days, primary_window_days = window_days,
    generation_mean_days = generation_mean_days, generation_sd_days = generation_sd_days,
    prior_mean = prior_mean, prior_sd = prior_sd),
  generation_pmf = si, n_windows_per_series = length(date_grid) - history_days,
  hospital_interpretation = "Exploratory occupancy proxy"), file.path(output_dir, "manifest.json"))
message("Wrote EpiEstim window summaries to ", normalizePath(output_dir))
