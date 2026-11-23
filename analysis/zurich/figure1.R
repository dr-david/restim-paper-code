# Figure 1. Zurich surveillance, fixed 28-day Gaussian process fits.

library(dplyr)
library(ggplot2)
library(patchwork)
library(readr)
library(scales)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 3L) {
  stop("Usage: Rscript analysis/zurich/figure1.R [fit-dir] [efficiency-dir] [output-dir]", call. = FALSE)
}
fit_dir <- if (length(args) >= 1L) args[[1L]] else file.path("output", "zurich-fixed28")
efficiency_dir <- if (length(args) >= 2L) args[[2L]] else file.path("output", "zurich-efficiency")
figure_dir <- if (length(args) == 3L) args[[3L]] else file.path("output", "figure1")
inputs <- c(
  file.path(fit_dir, c("observations.csv", "detection_observations.csv",
                      "simulation_summary.csv", "rt_posterior_summary.csv")),
  file.path(efficiency_dir, c("observations.csv", "information_ess.csv", "bootstrap_estimates.csv"))
)
missing_inputs <- inputs[!file.exists(inputs)]
if (length(missing_inputs)) {
  stop("Run fit_fixed28.py and efficiency.R first. Missing inputs: ",
       paste(missing_inputs, collapse = ", "), call. = FALSE)
}
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
if (!dir.exists(figure_dir)) stop("Cannot create output directory: ", figure_dir, call. = FALSE)

observations <- read_csv(file.path(fit_dir, "observations.csv"), show_col_types=FALSE) %>%
  mutate(Date=as.Date(Date))
detections <- read_csv(file.path(fit_dir, "detection_observations.csv"), show_col_types=FALSE) %>%
  mutate(date=as.Date(date), target_label=sprintf("%.1f", target_probability))
simulation_summary <- read_csv(file.path(fit_dir, "simulation_summary.csv"), show_col_types=FALSE)
rt_summary <- read_csv(file.path(fit_dir, "rt_posterior_summary.csv"), show_col_types=FALSE) %>%
  mutate(date=as.Date(date))
targets <- seq(.1, .9, .1)
target_labels <- sprintf("%.1f", targets)
observed_targets <- sort(unique(detections$target_probability))
fitted_targets <- sort(unique(rt_summary$target_probability[rt_summary$model=="Detections"]))
if (!isTRUE(all.equal(observed_targets, targets, tolerance=1e-10)) ||
    !isTRUE(all.equal(fitted_targets, targets, tolerance=1e-10)))
  stop("Expected all nine observed and fitted detection targets.")
model_colours <- c("New cases"="#E66101", "Hospitalizations"="#7A0177", "Wastewater load"="#1F78B4")
if (!all(names(model_colours) %in% rt_summary$model)) stop("A quantitative fit is missing.")
target_colours <- setNames(viridis_pal(option="D", begin=.05, end=.95)(9), target_labels)
date_limits <- range(observations$Date) + c(-1, 1)
time_breaks <- seq(as.Date(format(min(observations$Date), "%Y-%m-01")),
                   max(observations$Date), by="2 months")
theme_set(theme_light(base_size=10) + theme(
  panel.grid.minor=element_blank(), axis.text=element_text(colour="black"),
  axis.title=element_text(colour="black"), legend.title=element_blank(),
  plot.tag=element_text(face="bold", size=12),
  plot.tag.position=c(0, 1)
))
inside_legend <- theme(
  legend.position="inside", legend.position.inside=c(.02, .98),
  legend.justification=c(0, 1), legend.direction="vertical",
  legend.background=element_rect(fill=alpha("white", .83), colour=NA),
  legend.key.height=grid::unit(.30, "cm"),
  legend.spacing.y=grid::unit(.02, "cm"),
  legend.text=element_text(size=8)
)
date_scale <- function() scale_x_date(
  limits=date_limits, breaks=time_breaks, date_labels="%b",
  expand=expansion(mult=0)
)

# ## A: median-aligned loads, count-based display range
#
# Both clinical series use their actual counts. One million load units are
# mapped to median(cases)/median(loads in millions) clinical-count units.
# coord_cartesian clips spikes without removing observations from the lines.

load_to_count <- median(observations$new_cases) / median(observations$wastewater_load / 1e6)
case_display_max <- 1.03 * max(observations$new_cases)
if (!is.finite(load_to_count) || load_to_count<=0) stop("Invalid median alignment.")
plot_a <- ggplot(observations, aes(Date)) +
  geom_step(aes(y=new_cases, colour="New cases"), linewidth=.60) +
  geom_step(aes(y=hospitalized, colour="Hospitalizations"), linewidth=.65) +
  geom_line(aes(y=wastewater_load / 1e6 * load_to_count, colour="Wastewater load"), linewidth=.65) +
  geom_point(aes(y=wastewater_load / 1e6 * load_to_count, colour="Wastewater load"), size=.45) +
  scale_colour_manual(values=model_colours) +
  scale_y_continuous(
    name="Daily cases / hospitalized people",
    sec.axis=sec_axis(~ . / load_to_count, name=expression("Load ("*10^6*" gc/person/day)")),
    expand=expansion(mult=0)
  ) +
  date_scale() +
  coord_cartesian(ylim=c(0, case_display_max), expand=FALSE) +
  labs(x=NULL) + inside_legend

# ## B: nine sensitivity rows
#
# Darker tiles are detections; pale tiles are non-detections. Blank gaps
# correspond to missing sample dates. Row colours are reused in D and E.

tile_data <- detections %>% mutate(target_label=factor(target_label, levels=rev(target_labels)))
plot_b <- ggplot(tile_data, aes(date, target_label, fill=as.character(target_label))) +
  geom_tile(aes(alpha=as.character(detected)), width=1, height=.90) +
  scale_fill_manual(values=target_colours, guide="none") +
  scale_alpha_manual(values=c("0"=.12, "1"=1), guide="none") +
  date_scale() +
  labs(x=NULL, y="Target probability at median load") +
  theme(panel.grid=element_blank(), legend.position="none", axis.ticks.y=element_blank())

# ## C and D: a common R(t) display range
#
# The limits use all nine detection medians and the q=0.5 credible band only.
# Longer tails of quantitative intervals are clipped at these shared limits,
# without altering the saved posterior summaries.

clinical_rt <- filter(rt_summary, model!="Detections")
binary_rt <- filter(rt_summary, model=="Detections") %>%
  mutate(target_label=sprintf("%.1f", target_probability))
middle_rt <- filter(binary_rt, abs(target_probability-.5)<1e-8)
shared_rt_limits <- range(c(1, binary_rt$R_median, middle_rt$R_lower, middle_rt$R_upper), finite=TRUE)
shared_rt_limits <- shared_rt_limits + c(-1, 1) * .03 * diff(shared_rt_limits)

plot_c <- ggplot(clinical_rt, aes(date, R_median, colour=model, fill=model)) +
  geom_hline(yintercept=1, linetype="dashed", colour="grey45") +
  geom_ribbon(aes(ymin=R_lower, ymax=R_upper), alpha=.12, colour=NA) +
  geom_line(linewidth=.70) +
  scale_colour_manual(values=model_colours) +
  scale_fill_manual(values=model_colours) +
  date_scale() +
  coord_cartesian(ylim=shared_rt_limits, expand=FALSE) +
  labs(x="2021", y=expression(R(t))) + inside_legend

plot_d <- ggplot(binary_rt, aes(date, R_median, colour=target_label, group=scenario)) +
  geom_hline(yintercept=1, linetype="dashed", colour="grey45") +
  geom_ribbon(data=middle_rt, aes(ymin=R_lower, ymax=R_upper, fill=target_label),
              alpha=.18, colour=NA) +
  geom_line(linewidth=.70) +
  scale_colour_manual(values=target_colours, guide="none") +
  scale_fill_manual(values=target_colours, guide="none") +
  date_scale() +
  coord_cartesian(ylim=shared_rt_limits, expand=FALSE) +
  labs(x="2021", y=expression(R(t))) +
  theme(legend.position="none")

# ## E: detection links and realized q=0.5 outcomes
#
# These curves use the saved simulation sensitivities. Jitter is applied only
# vertically to binary outcomes, with a fixed seed; the load coordinates stay
# unchanged. The main figure uses a log-load axis beginning exactly at the
# smallest observed positive load, with no extra horizontal padding.

LINK_LOAD_MAX <- 1e8
positive_load_min <- min(observations$wastewater_load[observations$wastewater_load>0])
load_grid <- sort(unique(c(0, seq(0, LINK_LOAD_MAX, length.out=600),
                           exp(seq(log(positive_load_min), log(LINK_LOAD_MAX), length.out=600)))))
detection_links <- bind_rows(lapply(seq_len(nrow(simulation_summary)), function(i) {
  data.frame(wastewater_load=load_grid,
             probability=-expm1(-simulation_summary$k[i] * load_grid),
             target_label=sprintf("%.1f", simulation_summary$target_probability[i]))
}))
middle_detections <- filter(detections, abs(target_probability-.5)<1e-8)
make_link_plot <- function(link_data) {
  ggplot(link_data,
                    aes(wastewater_load, probability, colour=target_label, group=target_label)) +
  geom_line(linewidth=.75) +
  geom_point(data=middle_detections,
             aes(x=wastewater_load, y=detected), inherit.aes=FALSE,
             colour=target_colours[["0.5"]], size=.65, alpha=.40,
             position=position_jitter(width=0, height=.018, seed=20261007)) +
  scale_colour_manual(values=target_colours, guide="none") +
  scale_y_continuous(breaks=c(0, .5, 1), expand=expansion(mult=0)) +
  labs(x=expression("Wastewater load ("*10^6*" gc/person/day)"),
       y="Detection probability") +
  theme(legend.position="none")
}
plot_e <- make_link_plot(filter(detection_links, wastewater_load>0)) +
  scale_x_log10(labels=label_number(scale=1e-6),
                 breaks=c(1, 2, 5, 10, 20, 50, 100)*1e6,
                 expand=expansion(mult=0)) +
  coord_cartesian(xlim=c(positive_load_min, LINK_LOAD_MAX),
                   ylim=c(-.035, 1.035), expand=FALSE) +
  labs(x=expression("Wastewater load ("*10^6*" gc/person/day; log scale)"))

# ## F: updated experiment with quadratic precision curves
#
# Use the lag-aligned March-April 2021 efficiency run, with 31 complete dates,
# 8,073 clinical cases, and 31 within-date median load measurements. N=120 is
# retained from the previous panel: cases use the case-count sampling reference,
# whereas loads and detections use resampled date observations. Sampling is with
# replacement. The case-count reference variance at N=120 is interpolated between
# N=100 and N=200 on the log-variance versus log-N scale by the efficiency notebook.
# This is not a comparison of 120 daily case counts against 120 loads.
#
# Each curve is an ordinary least-squares quadratic in q, fitted on the relative
# precision scale over q=0.1,...,0.9. Curves are descriptive and restricted to that
# range. Orange compares detections with cases; blue compares them with loads.
# Points reuse the exact sensitivity colours of B, D and E; shape identifies the
# comparator. q is calibrated to the median load in this shorter experiment.
# The right axis is -log2(relative precision). All detection fits at N=120 succeed.
# Pointranges show pointwise 95% Monte Carlo intervals from 5,000 outer bootstrap
# samples of the 200 estimator replicates. The same replicate indices are used for
# loads and all detection sensitivities, preserving their paired simulations.
# Clinical count replicates at N=100 and N=200 are resampled independently, and
# their variances are interpolated on the log-log scale in every outer bootstrap.
# These intervals quantify finite-replicate error in the efficiency estimates,
# conditional on the observed data and fitting design; they are not epidemic CIs.

EFFICIENCY_SAMPLE_SIZE <- 120L
efficiency_source <- file.path(efficiency_dir, "information_ess.csv")
efficiency_data <- read_csv(efficiency_source, show_col_types=FALSE) %>%
  filter(sample_size==EFFICIENCY_SAMPLE_SIZE, !is.na(q),
         reference %in% c("Cases (count sampling)", "Loads"),
         is.finite(relative_information), relative_information>0) %>%
  mutate(target_probability=q, relative_precision=sqrt(relative_information),
         comparator=if_else(reference=="Loads", "Wastewater load", "New cases"),
         target_label=sprintf("%.1f", q)) %>%
  arrange(comparator, target_probability)
stopifnot(nrow(efficiency_data)==18L, all(efficiency_data$success_rate>=.95),
          all(efficiency_data$reference_success_rate_at_N>=.95),
          all(efficiency_data$comparison_reliable))
for (comparator_name in c("New cases", "Wastewater load")) {
  stopifnot(isTRUE(all.equal(
    efficiency_data$target_probability[efficiency_data$comparator==comparator_name],
    targets, tolerance=1e-10)))
}
efficiency_observations <- read_csv(file.path(efficiency_dir, "observations.csv"),
                                   show_col_types=FALSE)
efficiency_sample_counts <- data.frame(
  first_date=min(efficiency_observations$date), last_date=max(efficiency_observations$date),
  clinical_daily_observations=nrow(efficiency_observations),
  clinical_cases=sum(efficiency_observations$counts),
  load_observations=sum(is.finite(efficiency_observations$loads)),
  bootstrap_sample_size=EFFICIENCY_SAMPLE_SIZE,
  clinical_sampling_unit="resampled clinical cases",
  wastewater_sampling_unit="resampled daily load/detection observations")

# Monte Carlo error in the empirical variance ratios, including reference error.
MC_BOOTSTRAP_REPLICATES <- 5000L
MC_SEED <- 20261012L
replicate_source <- file.path(efficiency_dir, "bootstrap_estimates.csv")
replicate_data <- read_csv(replicate_source, show_col_types=FALSE) %>%
  filter(method=="with replacement")
ordered_estimates <- function(estimator_name, N) {
  values <- replicate_data %>% filter(estimator==estimator_name, sample_size==N) %>%
    arrange(replicate)
  stopifnot(nrow(values)==200L, identical(values$replicate, as.numeric(1:200)),
            all(values$converged==1), all(is.finite(values$r_hat)))
  values$r_hat
}
load_replicates <- ordered_estimates("Loads", EFFICIENCY_SAMPLE_SIZE)
case_100_replicates <- ordered_estimates("Cases (count sampling)", 100L)
case_200_replicates <- ordered_estimates("Cases (count sampling)", 200L)
detection_replicates <- lapply(targets, function(q) {
  ordered_estimates(sprintf("Detections q=%.1f", q), EFFICIENCY_SAMPLE_SIZE)
})
set.seed(MC_SEED)
mc_index <- function() matrix(sample.int(200L, MC_BOOTSTRAP_REPLICATES*200L,
                                       replace=TRUE), nrow=MC_BOOTSTRAP_REPLICATES)
paired_indices <- mc_index()
case_100_indices <- mc_index()
case_200_indices <- mc_index()
mc_variance <- function(values, indices) {
  centred <- values - mean(values)
  draws <- matrix(centred[indices], nrow=nrow(indices))
  (rowMeans(draws^2) - rowMeans(draws)^2) * ncol(draws)/(ncol(draws)-1)
}
load_mc_variance <- mc_variance(load_replicates, paired_indices)
case_weight <- (log(EFFICIENCY_SAMPLE_SIZE)-log(100))/(log(200)-log(100))
case_mc_variance <- exp((1-case_weight)*log(mc_variance(case_100_replicates, case_100_indices)) +
                       case_weight*log(mc_variance(case_200_replicates, case_200_indices)))
mc_intervals <- bind_rows(lapply(seq_along(targets), function(i) {
  binary_mc_variance <- mc_variance(detection_replicates[[i]], paired_indices)
  bind_rows(lapply(c("New cases", "Wastewater load"), function(comparator_name) {
    reference_variance <- if (comparator_name=="New cases") case_mc_variance else load_mc_variance
    ratios <- reference_variance / binary_mc_variance
    precision <- sqrt(ratios)
    ratio_interval <- quantile(ratios, c(.025, .975), names=FALSE)
    precision_interval <- quantile(precision, c(.025, .975), names=FALSE)
    data.frame(target_probability=targets[i], comparator=comparator_name,
      information_lower=ratio_interval[1], information_upper=ratio_interval[2],
      precision_lower=precision_interval[1], precision_upper=precision_interval[2],
      information_MCSE=sd(ratios), precision_MCSE=sd(precision),
      outer_bootstrap_replicates=MC_BOOTSTRAP_REPLICATES, original_replicates=200L)
  }))
}))
efficiency_data <- left_join(efficiency_data, mc_intervals,
                             by=c("target_probability", "comparator"))
stopifnot(nrow(efficiency_data)==18L,
          all(efficiency_data$precision_lower>0),
          all(efficiency_data$precision_lower<efficiency_data$relative_precision),
          all(efficiency_data$precision_upper>efficiency_data$relative_precision))
write_csv(mc_intervals, file.path(figure_dir, "panel_f_mc_intervals.csv"))
quadratic_models <- setNames(lapply(c("New cases", "Wastewater load"), function(name) {
  lm(relative_precision ~ target_probability + I(target_probability^2),
     data=filter(efficiency_data, comparator==name))
}), c("New cases", "Wastewater load"))
quadratic_predictions <- bind_rows(lapply(names(quadratic_models), function(name) {
  grid <- data.frame(target_probability=seq(.1, .9, length.out=301))
  grid$relative_precision <- predict(quadratic_models[[name]], newdata=grid)
  grid$comparator <- name
  grid
}))
stopifnot(all(is.finite(quadratic_predictions$relative_precision)),
          all(quadratic_predictions$relative_precision>0))
quadratic_coefficients <- bind_rows(lapply(names(quadratic_models), function(name) {
  fit <- quadratic_models[[name]]
  data.frame(comparator=name, intercept=unname(coef(fit)[1]),
             q_coefficient=unname(coef(fit)[2]), q_squared_coefficient=unname(coef(fit)[3]),
             R_squared=summary(fit)$r.squared)
}))
write_csv(efficiency_data, file.path(figure_dir, "panel_f_updated_efficiency.csv"))
write_csv(quadratic_predictions, file.path(figure_dir, "panel_f_quadratic_predictions.csv"))
write_csv(quadratic_coefficients, file.path(figure_dir, "panel_f_quadratic_coefficients.csv"))
write_csv(efficiency_sample_counts, file.path(figure_dir, "panel_f_sample_counts.csv"))
plot_f <- ggplot() +
  geom_line(data=quadratic_predictions,
            aes(target_probability, relative_precision, colour=comparator), linewidth=.85) +
  geom_pointrange(data=efficiency_data,
             aes(target_probability, relative_precision, ymin=precision_lower, ymax=precision_upper,
                 colour=target_label, fill=target_label, shape=comparator),
             size=.65, linewidth=.50, stroke=.20) +
  scale_colour_manual(values=c(model_colours[c("New cases", "Wastewater load")], target_colours),
                      breaks=c("New cases", "Wastewater load"), name="Relative to:") +
  scale_shape_manual(values=c("New cases"=24, "Wastewater load"=21),
                     breaks=c("New cases", "Wastewater load"), name="Relative to:") +
  scale_fill_manual(values=target_colours, guide="none") +
  scale_x_continuous(breaks=seq(.1, .9, .2), limits=c(.1, .9)) +
  scale_y_continuous(sec.axis=sec_axis(~ -log2(.), name="Precision loss (bits)")) +
  labs(x="Target detection probability at median load",
       y=expression(sqrt("Relative information"))) +
  inside_legend +
  theme(legend.position.inside=c(.98, .50), legend.justification=c(1, .5),
        legend.title=element_text(size=8))
maximum_efficiency <- efficiency_data %>% group_by(comparator) %>%
  slice_max(relative_information, n=1, with_ties=FALSE) %>% ungroup() %>%
  select(comparator, target_probability, relative_information, information_lower, information_upper,
         relative_precision, precision_lower, precision_upper)
quadratic_peaks <- quadratic_coefficients %>%
  mutate(peak_q=-q_coefficient/(2*q_squared_coefficient),
         peak_precision=intercept+q_coefficient*peak_q+q_squared_coefficient*peak_q^2,
         peak_information=peak_precision^2)
write_csv(maximum_efficiency, file.path(figure_dir, "panel_f_observed_maxima.csv"))
write_csv(quadratic_peaks, file.path(figure_dir, "panel_f_quadratic_maxima.csv"))
jsonlite::write_json(list(
  efficiency_source=basename(efficiency_source),
  efficiency_source_md5=unname(tools::md5sum(efficiency_source)),
  replicate_source=basename(replicate_source), replicate_source_md5=unname(tools::md5sum(replicate_source)),
  N=EFFICIENCY_SAMPLE_SIZE, original_replicates=200L,
  MC_bootstrap_replicates=MC_BOOTSTRAP_REPLICATES, MC_seed=MC_SEED,
  MC_interval="Pointwise 95% percentile intervals from outer bootstrap of estimator replicates; loads and detections paired; independent clinical-count replicates at N=100 and 200; log-log reference interpolation repeated",
  case_reference="Cases (count sampling)", load_reference="Loads",
  case_reference_interpolation="log variance vs log N between 100 and 200",
  quadratic_model="Unweighted OLS relative_precision ~ q + q^2, displayed over q=0.1..0.9",
  points=list(clinical_reference="triangle", load_reference="circle"),
  point_colour_palette=as.list(target_colours),
  experiment_observations=efficiency_sample_counts
), file.path(figure_dir, "panel_f_metadata.json"), pretty=TRUE, auto_unbox=TRUE)

# ## Manuscript composite: fixed 28 days only
#
# A single six-panel layout aligns the panel interiors across all rows,
# including the margins required for the secondary axes in A and F.
# A-D also use identical date limits with no additional horizontal expansion.

manuscript_figure <- wrap_plots(
  plot_a, plot_b, plot_c, plot_d, plot_e, plot_f,
  ncol=2, nrow=3, byrow=TRUE, heights=c(1, 1, 1),
  widths=c(1, 1), guides="keep"
) +
  plot_annotation(tag_levels="A")

stem <- file.path(figure_dir, "zurich_comparison_fixed28_manuscript")
ggsave(paste0(stem, ".pdf"), manuscript_figure,
       width = 250, height = 220, units = "mm", device = grDevices::pdf)
ggsave(paste0(stem, ".png"), manuscript_figure,
       width = 250, height = 220, units = "mm", dpi = 300)
message("Wrote Figure 1 and panel F tables to ", normalizePath(figure_dir))
