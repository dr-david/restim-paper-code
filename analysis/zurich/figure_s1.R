# Figure S1 compares the quantitative GP fits shared with Figure 1.
library(ggplot2)
args <- commandArgs(TRUE)
if (length(args) > 4L) {
  stop("Usage: Rscript analysis/zurich/figure_s1.R [fig1-dir] [epiestim-dir] [episewer-dir] [output-dir]",
    call. = FALSE)
}
gp_dir <- if (length(args) >= 1L) args[[1]] else file.path("output", "zurich-fixed28")
epiestim_dir <- if (length(args) >= 2L) args[[2]] else file.path("output", "zurich-epiestim")
episewer_dir <- if (length(args) >= 3L) args[[3]] else file.path("output", "zurich-episewer")
figures <- if (length(args) == 4L) args[[4]] else file.path("output", "figure-s1")
output_suffix <- "_centred"
inputs <- c(gp = file.path(gp_dir, "rt_posterior_summary.csv"),
  gp_config = file.path(gp_dir, "metadata.json"),
  epiestim = file.path(epiestim_dir, "posterior_summary.csv"),
  epiestim_manifest = file.path(epiestim_dir, "manifest.json"),
  episewer = file.path(episewer_dir, "R.csv"),
  episewer_manifest = file.path(episewer_dir, "manifest.json"))
missing_inputs <- inputs[!file.exists(inputs)]
if (length(missing_inputs)) {
  stop("Run the Fig. 1, EpiEstim and EpiSewer fits first. Missing inputs: ",
    paste(missing_inputs, collapse = ", "), call. = FALSE)
}
epiestim_meta <- jsonlite::fromJSON(inputs[["epiestim_manifest"]])
episewer_meta <- jsonlite::fromJSON(inputs[["episewer_manifest"]])
stopifnot(isTRUE(all.equal(epiestim_meta$generation_pmf[-1], episewer_meta$generation_dist, tolerance = 1e-13)))
start <- as.Date(epiestim_meta$config$date_start)
end <- as.Date(epiestim_meta$config$date_end)
plot_start <- as.POSIXct(start, tz = "UTC")
plot_end <- as.POSIXct(end, tz = "UTC")
gp_settings <- jsonlite::fromJSON(inputs[["gp_config"]])
stopifnot(identical(as.numeric(gp_settings$fixed_length_scale_days), 28),
  gp_settings$generation_interval$generation_interval_mean == epiestim_meta$config$generation_mean_days,
  gp_settings$generation_interval$generation_interval_sd == epiestim_meta$config$generation_sd_days)

gp_names <- c("Wastewater load" = "loads", "New cases" = "cases",
  "Hospitalizations" = "hospital_occupancy")
gp <- read.csv(inputs[["gp"]])
gp <- subset(gp, model %in% names(gp_names) & scenario == "observed")
gp$date <- as.Date(gp$date)
gp_main <- data.frame(date = gp$date, series = unname(gp_names[gp$model]), method = "GP",
  R_median = gp$R_median, R_lower90 = gp$R_lower, R_upper90 = gp$R_upper,
  kernel = "gaussian", length_scale_days = 28,
  plot_date = as.POSIXct(gp$date, tz = "UTC"),
  window_start = as.Date(NA_character_), window_end = as.Date(NA_character_))
stopifnot(length(unique(gp_main$series)) == 3L, all(table(gp_main$series) == 244L))

epiestim_window_days <- epiestim_meta$config$primary_window_days
epiestim_method <- "EpiEstim"
epiestim <- read.csv(inputs[["epiestim"]])
stopifnot(epiestim_window_days == 28L, all(epiestim$window_days == epiestim_window_days),
  setequal(epiestim$series, c("cases", "hospital_occupancy_proxy")),
  all(table(epiestim$series) == 245L),
  all(epiestim$exploratory_proxy[epiestim$series == "hospital_occupancy_proxy"]))
epiestim$series[epiestim$series == "hospital_occupancy_proxy"] <- "hospital_occupancy"
clinical <- data.frame(date = as.Date(epiestim$date), series = epiestim$series,
  method = epiestim_method, R_median = epiestim$R_median,
  R_lower90 = epiestim$R_lower90, R_upper90 = epiestim$R_upper90,
  kernel = NA_character_, length_scale_days = NA_real_,
  plot_date = as.POSIXct(as.Date(epiestim$date), tz = "UTC"),
  window_start = as.Date(epiestim$window_start), window_end = as.Date(epiestim$window_end))
stopifnot(all(clinical$window_end == clinical$date),
  all(as.numeric(clinical$window_end - clinical$window_start) == epiestim_window_days - 1))
clinical$plot_date <- as.POSIXct(clinical$window_start, tz = "UTC") +
  as.numeric(clinical$window_end - clinical$window_start) * 86400 / 2
shift_days <- as.numeric(difftime(as.POSIXct(clinical$date, tz = "UTC"),
  clinical$plot_date, units = "days"))
stopifnot(all(shift_days == (epiestim_window_days - 1) / 2))
episewer <- read.csv(inputs[["episewer"]])
episewer <- subset(episewer, type == "estimate" & !seeding)
loads <- data.frame(date = as.Date(episewer$date), series = "loads", method = "EpiSewer",
  R_median = episewer$median, R_lower90 = episewer$lower_0.9, R_upper90 = episewer$upper_0.9,
  kernel = NA_character_, length_scale_days = NA_real_,
  plot_date = as.POSIXct(as.Date(episewer$date), tz = "UTC"),
  window_start = as.Date(NA_character_), window_end = as.Date(NA_character_))
reference <- rbind(loads, clinical)
main <- rbind(gp_main, reference)
stopifnot(!anyDuplicated(main[, c("date", "series", "method")]),
  all(is.finite(as.matrix(main[, c("R_lower90", "R_median", "R_upper90")]))),
  all(main$R_lower90 <= main$R_median), all(main$R_median <= main$R_upper90),
  all(main$date >= start & main$date <= end))
series_levels <- c("loads", "cases", "hospital_occupancy")
series_labels <- c(loads = "quantitative wastewater loads", cases = "New cases",
  hospital_occupancy = "hospitalisations")
main$series <- factor(main$series, levels = series_levels)
main$method <- factor(main$method, levels = c("GP", "EpiSewer", epiestim_method))
dir.create(figures, recursive = TRUE, showWarnings = FALSE)
write_trajectories <- function(frame, name) {
  # Keep exact half-day midpoints in the CSV; Date formatting would lose them.
  frame$plot_date <- format(frame$plot_date, "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  write.csv(frame, file.path(figures, paste0(name, output_suffix, ".csv")), row.names = FALSE)
}
write_trajectories(main, "main_trajectories")
theme_set(theme_minimal(base_size = 11) + theme(panel.grid.minor = element_blank(),
  strip.text = element_text(face = "bold", size = 11),
  panel.spacing = grid::unit(.7, "lines"), legend.position = "bottom",
  legend.title = element_blank()))
date_scale <- function() scale_x_datetime(limits = c(plot_start, plot_end),
  breaks = as.POSIXct(seq(as.Date("2021-03-01"), as.Date("2021-10-01"), by = "month"), tz = "UTC"),
  date_labels = "%b", timezone = "UTC", expand = expansion(mult = c(.006, .01)))
visible_rows <- function(frame) subset(frame, plot_date >= plot_start & plot_date <= plot_end)
save_plot <- function(name, plot, width, height, destination_dir = figures) {
  for (extension in c("png", "pdf")) {
    temporary <- tempfile(paste0(name, "-"), fileext = paste0(".", extension))
    ggsave(temporary, plot, width = width, height = height, dpi = 220, bg = "white")
    destination <- file.path(destination_dir, paste0(name, output_suffix, ".", extension))
    if (!file.rename(temporary, destination)) {
      stopifnot(file.copy(temporary, destination, overwrite = TRUE)); unlink(temporary)
    }
  }
}
colors <- setNames(c("#0072B2", "#202020", "#D55E00"), levels(main$method))
linetypes <- setNames(c("22", "solid", "solid"), levels(main$method))
p <- ggplot(visible_rows(main), aes(plot_date, R_median, color = method, fill = method, linetype = method)) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "grey55", linewidth = .4) +
  geom_ribbon(aes(ymin = R_lower90, ymax = R_upper90), alpha = .15, color = NA, linetype = 0) +
  geom_line(linewidth = .75) + facet_wrap(~series, ncol = 1, labeller = as_labeller(series_labels)) +
  scale_color_manual(values = colors) + scale_fill_manual(values = colors) +
  scale_linetype_manual(values = linetypes) + date_scale() +
  labs(x = "Observation date / window midpoint (2021)", y = expression(R[t])) +
  theme(axis.text = element_text(size = 15), axis.title = element_text(size = 16),
    legend.text = element_text(size = 16), strip.text = element_text(size = 16, face = "bold"))
stopifnot(is.null(p$labels$title), is.null(p$labels$subtitle), is.null(p$labels$caption))
save_plot("zurich_rt_method_comparison", p, width = 11.5, height = 8)
jsonlite::write_json(list(
  inputs = lapply(inputs, function(path) digest::digest(path, algo = "sha256", file = TRUE)),
  gp_source = "Figure 1 quantitative fixed 28-day fits", credible_interval = .9,
  epiestim_window_days = epiestim_window_days, epiestim_midpoint_shift_days = unique(shift_days),
  episewer_seeding_period_excluded = TRUE
), file.path(figures, "provenance.json"), auto_unbox = TRUE, pretty = TRUE)
message("Wrote Figure S1 and trajectory summaries to ", normalizePath(figures))
