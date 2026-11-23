# Zurich growth-rate sampling efficiency (Supplementary Figure S2).
# The bootstrap outputs also supply the efficiency panel in Figure 1.

options(stringsAsFactors = FALSE)
library(ggplot2)
library(dplyr)
library(tidyr)
library(readr)
library(patchwork)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 2L) {
  stop("Usage: Rscript analysis/zurich/efficiency.R [input-dir] [output-dir]", call. = FALSE)
}
input_dir <- if (length(args) >= 1L) args[[1L]] else file.path("data", "raw")
output_dir <- if (length(args) == 2L) args[[2L]] else file.path("output", "zurich-efficiency")
analysis_start <- as.Date("2021-03-01")
analysis_end <- as.Date("2021-04-01")
simulation_replicates <- 200L
master_seed <- 20261011L
count_sample_sizes_requested <- c(50L, 100L, 200L, 500L, 1000L, 2000L, 5000L, 10000L)
row_sample_sizes <- c(10L, 20L, 30L, 40L, 60L, 80L, 120L, 160L)
target_probabilities <- seq(0.1, 0.9, by = 0.1)
display_probabilities <- c(0.1, 0.3, 0.5, 0.7, 0.9)
input_paths <- c(
  wise = file.path(input_dir, "2025-10-13-WISE-dPCR.csv"),
  cases = file.path(input_dir, "covid19_cases_switzerland_openzh-phase2.csv"),
  hospital = file.path(input_dir, "covid19_hospitalized_switzerland_openzh-phase2.csv")
)
missing_inputs <- input_paths[!file.exists(input_paths)]
if (length(missing_inputs)) {
  stop("Missing inputs: ", paste(missing_inputs, collapse = ", "), call. = FALSE)
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
if (!dir.exists(output_dir)) stop("Cannot create output directory: ", output_dir, call. = FALSE)

# ## Read surveillance snapshots

wise <- read_csv(input_paths[["wise"]], show_col_types = FALSE)
cases <- read_csv(input_paths[["cases"]], show_col_types = FALSE)
hospital <- read_csv(input_paths[["hospital"]], show_col_types = FALSE)
load_column <- "Normalised Viral Load (gc/person/day)"
stopifnot(
  all(c("Date", "Treatment Plant", "Virus", load_column) %in% names(wise)),
  all(c("Date", "ZH_diff") %in% names(cases)),
  all(c("Date", "ZH") %in% names(hospital))
)
wise$Date <- as.Date(wise$Date)
cases$Date <- as.Date(cases$Date)
hospital$Date <- as.Date(hospital$Date)

# ## Estimate the hospital lag from cases
#
# We explicitly calculate Pearson Corr(cases(t), hospital(t + L)) for integer
# lags -30 to +30 days. Positive L means hospital values occur later. The same
# fixed clinical dates (1 March to 1 April inclusive) are used at every lag;
# hospital observations outside that window are allowed, avoiding variable overlap.
# The primary lag is the maximum correlation of the **raw daily series** in this
# requested window. Seven-day trailing means, applied equally to both series,
# are a sensitivity check for reporting cycles and are not used for the growth fits.
# We also show February-May context and the March-October main-analysis period.
#
# A short, trending window can produce a broad correlation peak. These diagnostics
# estimate an alignment offset, not a causal admission delay or a confidence interval.
# The efficiency calculation conditions on this estimated lag; lag uncertainty is
# not included in its sampling variance.

calendar <- data.frame(date = seq(min(c(cases$Date, hospital$Date)),
                                max(c(cases$Date, hospital$Date)), by = "day")) %>%
  left_join(cases %>% transmute(date = Date, cases = ZH_diff), by = "date") %>%
  left_join(hospital %>% transmute(date = Date, hospitalisations = ZH), by = "date")
stopifnot(!anyDuplicated(calendar$date))
trailing_mean <- function(x, width = 7L) {
  vapply(seq_along(x), function(i) {
    if (i < width) return(NA_real_)
    values <- x[seq.int(i - width + 1L, i)]
    if (any(!is.finite(values))) NA_real_ else mean(values)
  }, numeric(1))
}
calendar$cases_7day <- trailing_mean(calendar$cases)
calendar$hospital_7day <- trailing_mean(calendar$hospitalisations)
lag_scopes <- data.frame(scope = c("Target window", "February-May context", "March-October main period"),
  start = as.Date(c(as.character(analysis_start), "2021-02-01", "2021-03-01")),
  end = as.Date(c(as.character(analysis_end), "2021-05-01", "2021-10-31")))
lag_profiles <- bind_rows(lapply(seq_len(nrow(lag_scopes)), function(i) {
  target <- calendar %>% filter(date >= lag_scopes$start[i], date <= lag_scopes$end[i])
  bind_rows(lapply(c("Daily raw levels", "7-day mean levels", "7-day mean differences"), function(method) {
    case_values <- if (method == "Daily raw levels") calendar$cases else calendar$cases_7day
    hospital_values <- if (method == "Daily raw levels") calendar$hospitalisations else calendar$hospital_7day
    if (method == "7-day mean differences") {
      case_values <- c(NA_real_, diff(case_values))
      hospital_values <- c(NA_real_, diff(hospital_values))
    }
    bind_rows(lapply(-30L:30L, function(lag) {
      a <- case_values[match(target$date, calendar$date)]
      b <- hospital_values[match(target$date + lag, calendar$date)]
      valid <- is.finite(a) & is.finite(b)
      data.frame(scope = lag_scopes$scope[i], method = method, lag_days = lag,
        pairs = sum(valid), correlation = cor(a[valid], b[valid]),
        cases_start = as.character(min(target$date[valid])),
        cases_end = as.character(max(target$date[valid])))
    }))
  }))
}))
lag_peaks <- lag_profiles %>% group_by(scope, method) %>%
  arrange(desc(correlation), abs(lag_days), lag_days) %>% slice_head(n = 1L) %>% ungroup()
selected_lag <- lag_peaks %>% filter(scope == "Target window", method == "Daily raw levels")
hospital_lag_days <- selected_lag$lag_days[[1L]]
stopifnot(hospital_lag_days > 0L, abs(hospital_lag_days) < 30L,
          selected_lag$pairs == length(seq(analysis_start, analysis_end, by = "day")))
hospital_start <- analysis_start + hospital_lag_days
hospital_end <- analysis_end + hospital_lag_days
write_csv(lag_profiles, file.path(output_dir, "cross_correlation.csv"))
write_csv(lag_peaks, file.path(output_dir, "cross_correlation_peaks.csv"))
print(lag_peaks)
print(data.frame(lag_days = hospital_lag_days, correlation = selected_lag$correlation,
  clinical_start = analysis_start, clinical_end = analysis_end,
  hospital_start = hospital_start, hospital_end = hospital_end))

# ## Align the hospital observations and verify raw provenance
#
# Each retained row contains cases and loads at its `date`, hospital data at
# `hospital_date = date + L`, and elapsed `day` on the clinical time axis.
# Regressing hospital values on this aligned day is equivalent to using their
# actual dates with a shifted intercept. The selected observations change;
# relabelling dates alone would leave the slope unchanged.

loads <- wise %>%
  filter(`Treatment Plant` == "ARA Werdhoelzli", Virus %in% c("SARS-N1", "SARS-N2"),
         Date >= analysis_start, Date <= analysis_end) %>%
  group_by(Date) %>%
  summarise(loads = if (all(is.na(.data[[load_column]]))) NA_real_ else
              median(.data[[load_column]], na.rm = TRUE), .groups = "drop") %>%
  rename(date = Date)
case_records <- cases %>% filter(Date >= analysis_start, Date <= analysis_end) %>%
  transmute(date = Date, cases = ZH_diff)
hospital_records <- hospital %>% filter(Date >= hospital_start, Date <= hospital_end) %>%
  transmute(date = Date - hospital_lag_days, hospital_date = Date, hospitalisations = ZH)
stopifnot(!anyDuplicated(loads$date), !anyDuplicated(case_records$date),
          !anyDuplicated(hospital_records$date))
availability <- data.frame(date = seq(analysis_start, analysis_end, by = "day")) %>%
  left_join(loads, by = "date") %>% left_join(case_records, by = "date") %>%
  left_join(hospital_records, by = "date") %>%
  mutate(retained = complete.cases(loads, cases, hospitalisations))
analysis_data <- loads %>% inner_join(case_records, by = "date") %>%
  inner_join(hospital_records, by = "date") %>%
  drop_na(loads, cases, hospitalisations) %>% arrange(date) %>%
  mutate(day = as.numeric(date - analysis_start), counts = as.integer(round(cases)))
stopifnot(nrow(analysis_data) >= 10L,
          all(is.finite(as.matrix(analysis_data[c("loads", "cases", "hospitalisations")]))),
          all(analysis_data$loads > 0), all(analysis_data$hospitalisations > 0),
          all(analysis_data$cases >= 0), all(abs(analysis_data$cases - analysis_data$counts) < 1e-8))
raw_hospital <- hospital$ZH[match(analysis_data$hospital_date, hospital$Date)]
stopifnot(isTRUE(all.equal(raw_hospital, analysis_data$hospitalisations)))
total_cases <- sum(analysis_data$counts)
count_sample_sizes <- count_sample_sizes_requested[count_sample_sizes_requested <= total_cases]
median_load <- median(analysis_data$loads)
k_table <- data.frame(q = target_probabilities,
                      k = -log1p(-target_probabilities) / median_load)
write_csv(analysis_data, file.path(output_dir, "observations.csv"))
write_csv(availability, file.path(output_dir, "date_availability.csv"))
print(data.frame(requested_start = analysis_start, requested_end = analysis_end,
  first_complete_date = min(analysis_data$date), last_complete_date = max(analysis_data$date),
  complete_dates = nrow(analysis_data), total_cases = total_cases,
  hospital_lag_days = hospital_lag_days, first_hospital_date = min(analysis_data$hospital_date),
  last_hospital_date = max(analysis_data$hospital_date),
  hospital_occupancy_min = min(analysis_data$hospitalisations),
  hospital_occupancy_max = max(analysis_data$hospitalisations)))
print(availability %>% filter(!retained))

# ## Full-data exponential fits and estimation targets
#
# Cases use a Poisson log-linear fit; loads and hospital occupancy use linear
# regression on their logarithms. These are the original efficiency experiment's
# constant-growth models, rather than the main analysis's time-varying GP models.
# Fit quality and series-specific growth rates are reported before comparison.
#
# Binary probabilities are `1 - exp(-k * load)`. For each sensitivity, the binary
# reference slope fits these known probabilities with a cloglog mean model.
# This is the expected-score target of the Bernoulli fit on the empirical date/load
# distribution. It separates estimator bias from differences between the load and
# binary mean models when the observed log loads are not perfectly exponential.

case_fit <- glm(counts ~ day, family = poisson(link = "log"), data = analysis_data)
load_fit <- lm(log(loads) ~ day, data = analysis_data)
hospital_fit <- lm(log(hospitalisations) ~ day, data = analysis_data)
reference_rates <- c(
  "Cases (count sampling)" = unname(coef(case_fit)[["day"]]),
  "Cases (date sampling)" = unname(coef(case_fit)[["day"]]),
  "Loads" = unname(coef(load_fit)[["day"]]),
  "Hospital occupancy" = unname(coef(hospital_fit)[["day"]])
)
detection_names <- sprintf("Detections q=%.1f", k_table$q)
for (i in seq_len(nrow(k_table))) {
  expected_data <- transform(analysis_data,
    probability = -expm1(-k_table$k[[i]] * loads))
  expected_fit <- glm(probability ~ day, family = quasibinomial(link = "cloglog"),
                      data = expected_data)
  stopifnot(isTRUE(expected_fit$converged))
  reference_rates[detection_names[[i]]] <- unname(coef(expected_fit)[["day"]])
}
baseline_summary <- data.frame(
  series = c("Cases", "Loads", "Hospital occupancy"),
  growth_rate_per_day = c(coef(case_fit)[["day"]], coef(load_fit)[["day"]],
                          coef(hospital_fit)[["day"]]),
  fit_measure = c("Poisson deviance explained", "R-squared on log loads",
                  "R-squared on log occupancy"),
  fit_value = c(1 - deviance(case_fit) / case_fit$null.deviance,
                 summary(load_fit)$r.squared, summary(hospital_fit)$r.squared),
  residual_dispersion = c(sum(residuals(case_fit, type = "pearson")^2) / df.residual(case_fit),
                          summary(load_fit)$sigma^2, summary(hospital_fit)$sigma^2)
)
write_csv(baseline_summary, file.path(output_dir, "baseline_fits.csv"))
print(baseline_summary)
print(data.frame(estimator = names(reference_rates), reference_r = unname(reference_rates)))

# ## Sampling design and fitting functions
#
# 1. **Original case-count experiment:** condition on the total case count and
#    redistribute N resampled cases across the observed dates, with and without
#    replacement. N is a number of cases.
# 2. **Paired date experiment:** sample N aligned rows with replacement. Fit the
#    same aligned rows for loads, delayed hospital values, and daily case counts; generate
#    fresh Bernoulli detections on those sampled loads at each sensitivity.
#    N is a number of date observations, not patients or admissions.
#
# Row sampling follows the original load experiment's empirical-distribution
# design. It treats sampled rows as independent and does not preserve serial
# dependence, particularly in hospital occupancy. Therefore these are conditional
# sampling-efficiency results, not patient-level or time-series uncertainty claims.
# Requested N can exceed the 31 available dates because sampling is with replacement;
# this explores the empirical population, not new prospective observations.
# Separated, boundary, failed and non-finite binary fits remain recorded as failures.
# For the binary fits, separation is checked directly on the one-dimensional date
# predictor. A stable Bernoulli likelihood is optimised with analytic gradients;
# the slope SE comes from its observed likelihood Hessian. This avoids false IRLS
# convergence when cloglog probabilities are numerically saturated at small N.

failed_estimate <- function(reason = "model failed or non-finite estimate") {
  value <- c(r_hat = NA_real_, model_se = NA_real_, converged = 0)
  attr(value, "failure_reason") <- reason
  value
}
extract_estimate <- function(fit) {
  if (is.null(fit) || (inherits(fit, "glm") &&
      (!isTRUE(fit$converged) || isTRUE(fit$boundary)))) return(failed_estimate())
  table <- tryCatch(coef(summary(fit)), error = function(e) NULL)
  if (is.null(table) || !("day" %in% rownames(table))) return(failed_estimate())
  value <- c(r_hat = table["day", "Estimate"], model_se = table["day", "Std. Error"], converged = 1)
  if (any(!is.finite(value[1:2]))) failed_estimate() else value
}
estimate_cases <- function(data) extract_estimate(tryCatch(
  suppressWarnings(glm(counts ~ day, family = poisson(link = "log"), data = data)),
  error = function(e) NULL))
estimate_log_series <- function(data, column) {
  data$value <- data[[column]]
  extract_estimate(tryCatch(lm(log(value) ~ day, data = data), error = function(e) NULL))
}
estimate_detection <- function(data, detected) {
  if (length(unique(detected)) < 2L) return(failed_estimate("one binary outcome only"))
  zero_days <- data$day[detected == 0L]
  one_days <- data$day[detected == 1L]
  if (max(zero_days) <= min(one_days) || max(one_days) <= min(zero_days)) {
    return(failed_estimate("complete or quasi separation by date"))
  }
  day_scale <- sd(data$day)
  if (!is.finite(day_scale) || day_scale <= 0) return(failed_estimate("no variation in sampled dates"))
  x <- (data$day - mean(data$day)) / day_scale
  positive <- detected == 1L
  objective <- function(theta) {
    eta <- theta[[1L]] + theta[[2L]] * x
    if (any(!is.finite(eta)) || any(eta > 300)) return(Inf)
    lambda <- exp(eta)
    log_p <- eta
    regular <- eta >= -30
    log_p[regular] <- log(-expm1(-lambda[regular]))
    sum(lambda[!positive]) - sum(log_p[positive])
  }
  gradient <- function(theta) {
    eta <- theta[[1L]] + theta[[2L]] * x
    lambda <- exp(eta)
    score <- lambda
    positive_lambda <- lambda[positive]
    ratio <- positive_lambda / expm1(positive_lambda)
    tiny <- positive_lambda < 1e-5
    ratio[tiny] <- 1 - positive_lambda[tiny] / 2 + positive_lambda[tiny]^2 / 12
    score[positive] <- -ratio
    c(sum(score), sum(score * x))
  }
  information <- function(theta) {
    lambda <- exp(theta[[1L]] + theta[[2L]] * x)
    curvature <- lambda
    positive_lambda <- lambda[positive]
    tail_probability <- exp(-positive_lambda)
    event_probability <- -expm1(-positive_lambda)
    event_curvature <- positive_lambda * tail_probability *
      (positive_lambda - 1 + tail_probability) / event_probability^2
    tiny <- positive_lambda < 1e-3
    event_curvature[tiny] <- positive_lambda[tiny] / 2 - positive_lambda[tiny]^2 / 6 +
      positive_lambda[tiny]^4 / 180
    curvature[positive] <- event_curvature
    matrix(c(sum(curvature), sum(curvature * x), sum(curvature * x),
             sum(curvature * x^2)), nrow = 2L)
  }
  fit <- tryCatch(optim(c(log(-log1p(-mean(detected))), 0), objective, gradient,
    method = "BFGS", control = list(maxit = 200L, reltol = 1e-10)),
    error = function(e) NULL)
  if (is.null(fit) || !is.finite(fit$value) || any(!is.finite(fit$par))) {
    return(failed_estimate("likelihood optimisation did not converge"))
  }
  # Refine the relative-objective stopping point to a small per-observation
  # score. BFGS's relative tolerance alone can stop before this criterion.
  theta <- fit$par
  for (iteration in seq_len(8L)) {
    curvature <- information(theta)
    if (any(!is.finite(curvature)) || min(eigen(curvature, symmetric = TRUE)$values) <= 0 ||
        rcond(curvature) < 1e-10) return(failed_estimate("singular likelihood curvature"))
    score <- gradient(theta)
    if (max(abs(score)) / nrow(data) <= 1e-8) break
    step <- solve(curvature, score)
    fraction <- 1
    current_value <- objective(theta)
    accepted <- FALSE
    for (trial in seq_len(20L)) {
      candidate <- theta - fraction * step
      candidate_value <- objective(candidate)
      if (is.finite(candidate_value) && candidate_value <= current_value + 1e-10) {
        accepted <- TRUE
        break
      }
      fraction <- fraction / 2
    }
    if (!accepted) return(failed_estimate("likelihood line search did not progress"))
    theta <- candidate
  }
  if (max(abs(gradient(theta))) / nrow(data) > 1e-7) {
    return(failed_estimate("likelihood score did not converge"))
  }
  covariance <- solve(information(theta))
  estimate <- c(r_hat = theta[[2L]] / day_scale,
    model_se = sqrt(covariance[2L, 2L]) / day_scale, converged = 1)
  if (any(!is.finite(estimate))) failed_estimate() else estimate
}
make_record <- function(estimator, N, replicate_id, estimate, method = "with replacement", q = NA_real_) {
  data.frame(estimator = estimator, method = method, sample_size = N,
    replicate = replicate_id, q = q, r_hat = unname(estimate[["r_hat"]]),
    model_se = unname(estimate[["model_se"]]), converged = unname(estimate[["converged"]]),
    failure_reason = if (estimate[["converged"]] == 1) NA_character_ else attr(estimate, "failure_reason"))
}
downsample_counts <- function(counts, N, replace) {
  if (replace) return(as.integer(rmultinom(1L, N, prob = counts / sum(counts))[, 1L]))
  items <- rep.int(seq_along(counts), counts)
  tabulate(sample(items, size = N, replace = FALSE), nbins = length(counts))
}

set.seed(master_seed + 10L)
case_records <- vector("list", 2L * length(count_sample_sizes) * simulation_replicates)
record_index <- 0L
case_timing <- system.time({
  for (replace in c(TRUE, FALSE)) for (N in count_sample_sizes) {
    for (replicate_id in seq_len(simulation_replicates)) {
      sampled <- analysis_data
      sampled$counts <- downsample_counts(analysis_data$counts, N, replace)
      record_index <- record_index + 1L
      case_records[[record_index]] <- make_record("Cases (count sampling)", N, replicate_id,
        estimate_cases(sampled), if (replace) "with replacement" else "without replacement")
    }
  }
})
case_results <- bind_rows(case_records)
set.seed(master_seed + 20L)
row_records <- vector("list", length(row_sample_sizes) * simulation_replicates * (3L + nrow(k_table)))
record_index <- 0L
row_timing <- system.time({
  for (N in row_sample_sizes) {
    message("Paired date bootstrap N = ", N)
    for (replicate_id in seq_len(simulation_replicates)) {
      sampled <- analysis_data[sample.int(nrow(analysis_data), N, replace = TRUE), ]
      estimates <- list(
        "Loads" = estimate_log_series(sampled, "loads"),
        "Hospital occupancy" = estimate_log_series(sampled, "hospitalisations"),
        "Cases (date sampling)" = estimate_cases(sampled)
      )
      for (name in names(estimates)) {
        record_index <- record_index + 1L
        row_records[[record_index]] <- make_record(name, N, replicate_id, estimates[[name]])
      }
      for (i in seq_len(nrow(k_table))) {
        detected <- rbinom(N, 1L, prob = -expm1(-k_table$k[[i]] * sampled$loads))
        record_index <- record_index + 1L
        row_records[[record_index]] <- make_record(detection_names[[i]], N, replicate_id,
          estimate_detection(sampled, detected), q = k_table$q[[i]])
      }
    }
  }
})
row_results <- bind_rows(row_records)
simulation_results <- bind_rows(case_results, row_results)
stopifnot(nrow(case_results) == 2L * length(count_sample_sizes) * simulation_replicates,
          nrow(row_results) == length(row_sample_sizes) * simulation_replicates * (3L + nrow(k_table)),
          all(simulation_results$sample_size > 0))
write_csv(simulation_results, file.path(output_dir, "bootstrap_estimates.csv"))
write_csv(simulation_results %>% filter(converged == 0) %>%
  count(estimator, sample_size, failure_reason, name = "failed_attempts"),
  file.path(output_dir, "fit_failures.csv"))
print(rbind(case_count_sampling = case_timing, paired_date_sampling = row_timing))

# ## Precision, bias, coverage and fit success
#
# Bias and interval coverage use each estimator's own full-data reference, since
# clinical cases, loads and hospital occupancy can have genuinely different
# growth rates over this interval. No pooled growth rate is imposed. Binary
# precision is conditional on successful fits, and its fit-success fraction is
# always reported alongside the variance and efficiency estimates.

precision_summary <- simulation_results %>%
  group_by(estimator, method, sample_size, q) %>%
  group_modify(~ {
    good <- .x$converged == 1 & is.finite(.x$r_hat) & is.finite(.x$model_se)
    rates <- .x$r_hat[good]
    se <- .x$model_se[good]
    reference <- reference_rates[[.y$estimator[[1L]]]]
    data.frame(attempts = nrow(.x), successful_fits = sum(good), success_rate = mean(good),
      reference_r = reference,
      mean_r_hat = if (length(rates)) mean(rates) else NA_real_,
      median_r_hat = if (length(rates)) median(rates) else NA_real_,
      bias = if (length(rates)) mean(rates) - reference else NA_real_,
      empirical_sd = if (length(rates) > 1L) sd(rates) else NA_real_,
      variance = if (length(rates) > 1L) var(rates) else NA_real_,
      mean_model_se = if (length(se)) mean(se) else NA_real_,
      rmse = if (length(rates)) sqrt(mean((rates - reference)^2)) else NA_real_,
      coverage_95 = if (length(rates)) mean(abs(rates - reference) <= 1.96 * se) else NA_real_)
  }) %>% ungroup() %>%
  mutate(relative_median_error = (median_r_hat - reference_r) / abs(reference_r),
         reliable_fit_fraction = success_rate >= 0.95 & successful_fits >= 30L)
primary_summary <- precision_summary %>% filter(method == "with replacement")
write_csv(precision_summary, file.path(output_dir, "precision_summary.csv"))
print(primary_summary %>% filter(estimator %in% c("Cases (count sampling)",
  "Cases (date sampling)", "Loads", "Hospital occupancy")))
print(primary_summary %>% filter(!is.na(q)) %>%
  select(estimator, sample_size, success_rate, empirical_sd, coverage_95))

# ## Does variance scale as C / N?
#
# We fit `log Var(r_hat) = alpha + beta log N` with a free slope, then also fit
# the constrained slope beta = -1, for which `C = exp(alpha)` and alpha is the
# mean of `log(Var) + log(N)`. Free slopes and their intervals assess whether the
# usual inverse-N approximation is supported. Regression intervals describe the
# trend across estimated variances, not bootstrap uncertainty in C itself.
# Binary variance fits are flagged when any included sample size has fit success
# below 95%; successful-fit conditioning can distort their scaling.

variance_data <- primary_summary %>% filter(is.finite(variance), variance > 0)
scaling_summary <- variance_data %>% group_by(estimator) %>% group_modify(~ {
  free_fit <- lm(log(variance) ~ log(sample_size), data = .x)
  interval <- confint(free_fit)["log(sample_size)", ]
  constrained_alpha <- mean(log(.x$variance) + log(.x$sample_size))
  data.frame(sample_sizes = nrow(.x), min_N = min(.x$sample_size), max_N = max(.x$sample_size),
    free_intercept = unname(coef(free_fit)[[1L]]),
    free_slope = unname(coef(free_fit)[[2L]]), slope_lower = interval[[1L]], slope_upper = interval[[2L]],
    fixed_slope_intercept = constrained_alpha, C = exp(constrained_alpha),
    minimum_success_rate = min(.x$success_rate), all_fits_reliable = all(.x$reliable_fit_fraction))
}) %>% ungroup()
write_csv(scaling_summary, file.path(output_dir, "variance_scaling.csv"))
print(scaling_summary)

# ## Relative information and effective sample size
#
# At matched nominal N, information of a target relative to a reference is
# `Var(r_reference) / Var(r_target)`. Relative precision is its square root.
# Clinical count-sampling references are interpolated linearly on the log-variance
# versus log-N scale **only within their observed N range**. The daily-observation
# comparisons use the same row grid for every channel. Count-based case equivalents
# and daily-observation equivalents are separate columns/groups, not interchangeable.
#
# Under Var approximately C/N, the reference-equivalent ESS is N times this ratio.
# We also invert a monotonically decreasing fit to the empirical reference variance
# curve to find an ESS with matching precision. This direct ESS is left missing
# outside the supported reference variance range rather than extrapolated.
# All ESS results concern precision, not bias, unique patients, or surveillance cost.

reference_names <- c("Cases (count sampling)", "Cases (date sampling)", "Loads", "Hospital occupancy")
information_tables <- lapply(reference_names, function(reference_name) {
  reference <- variance_data %>% filter(estimator == reference_name) %>% arrange(sample_size)
  variance_at_N <- approxfun(log(reference$sample_size), log(reference$variance), rule = 1L)
  success_at_N <- approxfun(log(reference$sample_size), reference$success_rate, rule = 1L)
  monotone <- isoreg(log(reference$sample_size), -log(reference$variance))
  direct_ess <- function(target_variance) exp(approx(
    x = rev(-monotone$yf), y = rev(log(reference$sample_size)),
    xout = log(target_variance), rule = 1L, ties = mean)$y)
  variance_data %>% filter(estimator != reference_name) %>%
    mutate(reference = reference_name,
      reference_unit = if (reference_name == "Cases (count sampling)") "resampled cases" else "daily observations",
      reference_variance_at_N = exp(variance_at_N(log(sample_size))),
      reference_success_rate_at_N = success_at_N(log(sample_size)),
      relative_information = reference_variance_at_N / variance,
      relative_precision = sqrt(relative_information),
      approximate_ESS = sample_size * relative_information,
      matched_precision_ESS = direct_ess(variance),
      comparison_reliable = reliable_fit_fraction & reference_success_rate_at_N >= 0.95)
})
information_summary <- bind_rows(information_tables)
finite_information <- information_summary %>% filter(is.finite(relative_information))
stopifnot(isTRUE(all.equal(finite_information$relative_precision^2,
                           finite_information$relative_information, tolerance = 1e-12)))
write_csv(information_summary, file.path(output_dir, "information_ess.csv"))
# ## Figures: observed series, precision and efficiency
#
# The supplementary composite shows cases, loads and detections only, without
# descriptive plot titles. Orange identifies cases and blue identifies loads;
# detection curves use sensitivity-specific colours. The dashed
# precision lines mark the magnitude of the full-data clinical growth estimate and
# one tenth of it. Median relative errors use series-specific references; triangles
# mark values beyond the displayed error range. The success panel makes binary-fit
# conditioning visible.

series_colours <- c("Cases (count sampling)" = "#EF6500", "Cases (date sampling)" = "#EF6500",
  "Loads" = "#0072B2", "Hospital occupancy" = "#7A0177",
  setNames(scales::viridis_pal(begin = 0.05, end = 0.9)(length(detection_names)), detection_names))
selected_detection_names <- sprintf("Detections q=%.1f", display_probabilities)
theme_efficiency <- theme_minimal(base_size = 10) + theme(
  panel.grid.minor = element_blank(), plot.title = element_text(face = "bold", size = 11),
  plot.tag = element_text(face = "bold", size = 13), legend.position = "bottom",
  legend.text = element_text(size = 7), axis.text.x = element_text(size = 8))
prediction_days <- seq(min(analysis_data$day), max(analysis_data$day), length.out = 300L)
prediction_grid <- data.frame(day = prediction_days, date = analysis_start + prediction_days)
set.seed(master_seed + 30L)
display_k <- k_table$k[which.min(abs(k_table$q - 0.5))]
display_data <- analysis_data %>% mutate(probability = -expm1(-display_k * loads),
  detected = rbinom(n(), 1L, probability))
display_detection_fit <- glm(detected ~ day, family = binomial(link = "cloglog"), data = display_data)
stopifnot(isTRUE(display_detection_fit$converged), !isTRUE(display_detection_fit$boundary))
write_csv(display_data, file.path(output_dir, "display_detections.csv"))
make_observed_plot <- function(column, fit, colour, title, ylab, logged = FALSE, step = FALSE) {
  data <- if (column == "detected") display_data else analysis_data
  predicted <- prediction_grid
  predicted$value <- if (inherits(fit, "glm")) predict(fit, predicted, type = "response") else
    predict(fit, predicted)
  if (logged) predicted$value <- exp(predicted$value)
  plot <- ggplot(data, aes(date, .data[[column]]))
  if (step) plot <- plot + geom_step(colour = colour, linewidth = 0.55, direction = "mid") else {
    if (column != "detected") plot <- plot + geom_line(colour = colour, alpha = 0.55, linewidth = 0.45)
    plot <- plot + geom_point(colour = colour, size = 1.3)
  }
  plot + geom_line(data = predicted, aes(date, value), colour = colour, linewidth = 0.9) +
    scale_x_date(date_breaks = "1 week", date_labels = "%d %b") +
    labs(title = title, x = NULL, y = ylab) + theme_efficiency + theme(legend.position = "none")
}
observed_plots <- list(
  make_observed_plot("counts", case_fit, "#EF6500", "Clinical cases", "Daily new cases", step = TRUE),
  make_observed_plot("loads", load_fit, "#0072B2", "Wastewater loads", "Load (gc/person/day)", logged = TRUE),
  make_observed_plot("detected", display_detection_fit, "#009E73", "Simulated detections, q = 0.5",
                     "Detection / fitted probability")
)
primary_plot_data <- primary_summary %>% filter(estimator %in% c(
  "Cases (count sampling)", "Loads", "Hospital occupancy", selected_detection_names)) %>%
  mutate(estimator = factor(estimator, levels = c("Cases (count sampling)", "Loads",
    "Hospital occupancy", selected_detection_names)))
make_bias_plot <- function(data, x_max, ylim = c(-1, 2)) {
  data <- data %>% filter(is.finite(relative_median_error)) %>%
    mutate(display_error = pmax(ylim[[1]], pmin(ylim[[2]], relative_median_error)),
           capped = display_error != relative_median_error)
  ggplot(data, aes(sample_size, display_error, colour = estimator, group = estimator)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "#64748B") +
    geom_line(linewidth = 0.65) + geom_point(size = 1.4) +
    geom_point(data = data %>% filter(capped), shape = 24, fill = "white", size = 2, show.legend = FALSE) +
    scale_x_log10() + scale_y_continuous(trans = scales::pseudo_log_trans(sigma = 0.05), limits = ylim) +
    scale_colour_manual(values = series_colours) + coord_cartesian(xlim = c(NA, x_max)) +
    labs(tag = "B", title = "Median error against each full-data fit", x = "Resampled sample size N",
      y = expression((median(hat(r)) - r[full]) / abs(r[full])), colour = NULL,
      caption = "Triangles indicate capped errors; N counts cases or daily observations as labelled.") +
    theme_efficiency + guides(colour = guide_legend(nrow = 2, byrow = TRUE)) +
    theme(plot.caption = element_text(size = 7, hjust = 0))
}
precision_references <- data.frame(value = abs(reference_rates[["Cases (count sampling)"]]) * c(1, 0.1),
                                   label = c("hat(r)", "0.1*hat(r)"))
make_precision_plot <- function(data, x_max, reference_label_size = 2.5) {
  data <- data %>% filter(is.finite(empirical_sd), empirical_sd > 0)
  y_limits <- range(c(data$empirical_sd[data$sample_size <= x_max], precision_references$value)) * c(0.8, 1.4)
  ggplot(data, aes(sample_size, empirical_sd, colour = estimator, group = estimator)) +
    geom_hline(data = precision_references, aes(yintercept = value), inherit.aes = FALSE,
               linetype = "dashed", colour = "#334155") +
    geom_line(linewidth = 0.65) + geom_point(size = 1.4) +
    geom_label(data = precision_references, aes(x = 0.82 * x_max, y = value, label = label),
      inherit.aes = FALSE, parse = TRUE, hjust = 1, vjust = -0.1, size = reference_label_size,
      linewidth = 0, fill = "white", label.padding = grid::unit(0.1, "lines")) +
    scale_x_log10() + scale_y_log10() + scale_colour_manual(values = series_colours) +
    coord_cartesian(xlim = c(NA, x_max), ylim = y_limits) +
    labs(tag = "C", title = "Growth-rate precision", x = "Resampled sample size N",
         y = expression("Empirical SD of " * hat(r) * " (per day)"), colour = NULL) +
    theme_efficiency + theme(legend.position = "none")
}
detection_efficiency <- information_summary %>% filter(reference == "Loads", !is.na(q)) %>%
  select(sample_size, q, relative_precision, relative_information, success_rate) %>%
  pivot_longer(c(relative_precision, relative_information, success_rate), names_to = "metric", values_to = "value") %>%
  mutate(metric = factor(metric, levels = c("relative_precision", "relative_information", "success_rate"),
    labels = c("Relative precision vs loads", "Information / ESS ratio vs loads", "Successful cloglog fit fraction")))
# Larger type at a publication-sized export keeps the supplementary labels readable.
composite_theme <- theme(axis.title = element_text(size = 12),
                         axis.text = element_text(size = 10),
                         legend.text = element_text(size = 9.5),
                         legend.title = element_text(size = 10),
                         plot.tag = element_text(size = 14))
# Axis labels identify the D metrics without facet subtitles.
detection_metric_labels <- c("Precision ratio", "Efficiency ratio", "Fit success")
detection_efficiency_panels <- lapply(seq_along(levels(detection_efficiency$metric)), function(i) {
  subset <- detection_efficiency %>% filter(metric == levels(detection_efficiency$metric)[i])
  ggplot(subset, aes(q, value, colour = factor(sample_size), group = sample_size)) +
    geom_line(linewidth = 0.6) + geom_point(size = 1.1) +
    scale_colour_viridis_d(name = "Daily observations N") +
    scale_x_continuous(breaks = seq(0.1, 0.9, by = 0.2)) +
    labs(tag = if (i == 1L) "D" else NULL,
         x = if (i == 3L) "Detection probability at median load" else NULL,
         y = detection_metric_labels[i]) +
    theme_efficiency + composite_theme +
    guides(colour = guide_legend(nrow = 2, title.position = "top")) +
    theme(axis.title.y = element_text(size = 10),
          axis.text.x = if (i == 3L) element_text(size = 10) else element_blank(),
          axis.ticks.x = if (i == 3L) element_line() else element_blank())
})
detection_efficiency_plot <- wrap_plots(detection_efficiency_panels, ncol = 1,
                                      guides = "collect") & theme(legend.position = "bottom")
composite_observed_plots <- lapply(observed_plots, function(plot) {
  plot + labs(title = NULL, subtitle = NULL) + composite_theme
})
composite_observed_plots[[1L]] <- composite_observed_plots[[1L]] + labs(tag = "A")
observed_grid <- wrap_plots(composite_observed_plots, nrow = 1)
composite_plot_data <- primary_plot_data %>% filter(estimator != "Hospital occupancy") %>% droplevels()
metric_grid <- (make_bias_plot(composite_plot_data, 6000) + labs(title = NULL, subtitle = NULL, caption = NULL) +
  composite_theme + guides(colour = guide_legend(ncol = 2, byrow = TRUE))) |
  (make_precision_plot(composite_plot_data, 6000, reference_label_size = 3.5) + labs(title = NULL, subtitle = NULL) + composite_theme) |
  detection_efficiency_plot
composite_plot <- wrap_elements(full = observed_grid) / metric_grid +
  plot_layout(heights = c(0.75, 1.25))

ggsave(file.path(output_dir, "efficiency_composite.pdf"), composite_plot,
       width = 10, height = 8.2, device = "pdf", useDingbats = FALSE)
ggsave(file.path(output_dir, "efficiency_composite.png"), composite_plot,
       width = 10, height = 8.2, dpi = 160, bg = "white")

metadata <- list(
  requested_start = as.character(analysis_start), requested_end = as.character(analysis_end),
  complete_start = as.character(min(analysis_data$date)), complete_end = as.character(max(analysis_data$date)),
  complete_dates = nrow(analysis_data), replicates = simulation_replicates, seed = master_seed,
  count_sample_sizes = count_sample_sizes, row_sample_sizes = row_sample_sizes,
  target_probabilities = target_probabilities,
  inputs = lapply(names(input_paths), function(name) list(name = name,
    file = basename(input_paths[[name]]), md5 = unname(tools::md5sum(input_paths[[name]])))),
  hospital_lag_days = hospital_lag_days,
  hospital_requested_start = as.character(hospital_start), hospital_requested_end = as.character(hospital_end),
  hospital_complete_start = as.character(min(analysis_data$hospital_date)),
  hospital_complete_end = as.character(max(analysis_data$hospital_date)),
  lag_selection = "Maximum Pearson Corr(cases(t), hospital(t+L)), raw daily levels; fixed case dates; integer lags -30..30",
  lag_selection_correlation = selected_lag$correlation, lag_selection_pairs = selected_lag$pairs,
  lag_sensitivity_peaks = lag_peaks,
  lag_uncertainty = "Sampling-efficiency results condition on the selected lag; uncertainty in the lag is not propagated",
  hospital_definition = "ZH treated as occupancy following the main notebook; upstream current_hosp mapping unverified",
  load_definition = "Within-date median SARS-N1/SARS-N2 normalised load, ARA Werdhoelzli, gc/person/day",
  sampling_units = list(case_count_experiment = "resampled cases",
    paired_date_experiment = "resampled daily observations for all four channels"),
  detections = "Bernoulli(1-exp(-k*load)), q calibrated at the median load of this window",
  binary_fitting = "Stable cloglog Bernoulli likelihood; BFGS with Newton score refinement and analytic observed Hessian; separation screened by date",
  precision_conditioning = "Binary precision conditional on successful converged non-boundary fits",
  information_definition = "Reference sampling variance / target sampling variance at matched nominal N",
  ESS_definition = "N * information ratio under local 1/N scaling; direct curve inversion without extrapolation also saved",
  R_version = R.version.string
)
jsonlite::write_json(metadata, file.path(output_dir, "metadata.json"), pretty = TRUE,
                      auto_unbox = TRUE, na = "null")
writeLines(capture.output(sessionInfo()), file.path(output_dir, "session_info.txt"))
message("Wrote Figure S2 and the analysis tables to ", normalizePath(output_dir))
