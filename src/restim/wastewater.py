"""Observation preparation and spline likelihoods for the final WastewaterSCAN fits."""

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd

from .models import ZeroInflatedLogNormal, _constraint_basis, _validate_growth_observations, _zilognormal_probability
from .splines import NaturalSplineBasis


def joint_spline_eta_model(values, obs_index, location_index, contrast_basis,
                          eta_basis, derivative_basis, curvature_basis, centered_days,
                          response_scales, *, observation_model="zero_inflated_lognormal",
                          intercept_prior_sd=2., growth_prior_sd=.08, curvature_prior_scale=.5,
                          location_intercept_scale=.75, location_growth_scale=.02,
                          location_curvature_prior_scale=.25, observation_window_days=1,
                          location_dynamics_prior="halfnormal", location_scale_log_sd=1.):
    """Partially pooled eta splines with sum-to-zero location deviations.

    Overall and deviation splines share the natural boundary conditions. The
    hierarchy and eta priors are identical across all observation likelihoods.
    """
    n_locations, n_contrasts = contrast_basis.shape
    n_curvature = eta_basis.shape[1]
    intercept = numpyro.sample("eta_intercept", dist.Normal(0., intercept_prior_sd))
    slope = numpyro.sample("linear_growth", dist.Normal(0., growth_prior_sd))
    sigma = numpyro.sample("curvature_scale", dist.HalfNormal(curvature_prior_scale))
    standard = numpyro.sample("standard_spline", dist.Normal(0., 1.).expand([n_curvature]).to_event(1))
    coefficients = sigma * standard
    overall_eta = numpyro.deterministic("overall_eta", intercept + slope * centered_days + eta_basis @ coefficients)
    overall_growth = numpyro.deterministic("overall_growth_rate", slope + derivative_basis @ coefficients)
    overall_curvature = numpyro.deterministic("overall_eta_curvature", curvature_basis @ coefficients)
    numpyro.deterministic("overall_mean_curve", jnp.exp(overall_eta))

    intercept_sd = numpyro.sample("location_intercept_sd", dist.HalfNormal(location_intercept_scale))
    if location_dynamics_prior == "halfnormal":
        slope_prior = dist.HalfNormal(location_growth_scale)
        local_curvature_prior = dist.HalfNormal(location_curvature_prior_scale)
    elif location_dynamics_prior == "lognormal":
        slope_prior = dist.LogNormal(jnp.log(location_growth_scale), location_scale_log_sd)
        local_curvature_prior = dist.LogNormal(jnp.log(location_curvature_prior_scale), location_scale_log_sd)
    else:
        raise ValueError("Unknown location dynamics prior.")
    slope_sd = numpyro.sample("location_growth_sd", slope_prior)
    local_sigma = numpyro.sample("location_curvature_scale", local_curvature_prior)
    standard_intercepts = numpyro.sample("standard_location_intercept",
        dist.Normal(0., 1.).expand([n_contrasts]).to_event(1))
    standard_slopes = numpyro.sample("standard_location_growth",
        dist.Normal(0., 1.).expand([n_contrasts]).to_event(1))
    standard_local = numpyro.sample("standard_location_spline",
        dist.Normal(0., 1.).expand([n_contrasts, n_curvature]).to_event(2))
    offset = intercept_sd * (contrast_basis @ standard_intercepts)
    slope_offset = slope_sd * (contrast_basis @ standard_slopes)
    local_coefficients = local_sigma * (contrast_basis @ standard_local)
    eta = numpyro.deterministic("location_eta", overall_eta[None, :] + offset[:, None]
        + slope_offset[:, None] * centered_days[None, :] + local_coefficients @ eta_basis.T)
    numpyro.deterministic("location_growth_rate", overall_growth[None, :] + slope_offset[:, None]
        + local_coefficients @ derivative_basis.T)
    numpyro.deterministic("location_eta_curvature", overall_curvature[None, :]
        + local_coefficients @ curvature_basis.T)
    mean = numpyro.deterministic("location_mean_curve", jnp.exp(eta))
    if observation_model == "bernoulli_cloglog":
        probability = numpyro.deterministic("detection_probability", -jnp.expm1(-mean))
        likelihood = dist.Bernoulli(probs=jnp.clip(probability[location_index, obs_index], 1e-9, 1-1e-9))
    elif observation_model == "zero_inflated_lognormal":
        log_sigma = numpyro.sample("mean_log_lognormal_sigma", dist.Normal(0., .7))
        sigma_sd = numpyro.sample("location_log_lognormal_sigma_sd", dist.HalfNormal(.5))
        standard_sigma = numpyro.sample("standard_location_log_lognormal_sigma",
            dist.Normal(0., 1.).expand([n_contrasts]).to_event(1))
        lognormal_sigma = numpyro.deterministic("location_lognormal_sigma",
            jnp.exp(log_sigma + sigma_sd * (contrast_basis @ standard_sigma)))
        mean_gate = numpyro.sample("mean_zero_gate_parameter", dist.Normal(0., 1.))
        gate_sd = numpyro.sample("location_zero_gate_sd", dist.HalfNormal(.75))
        standard_gate = numpyro.sample("standard_location_zero_gate",
            dist.Normal(0., 1.).expand([n_contrasts]).to_event(1))
        gate = numpyro.deterministic("location_zero_gate_parameter", mean_gate + gate_sd * (contrast_basis @ standard_gate))
        probability = numpyro.deterministic("nonzero_probability",
            _zilognormal_probability(eta, gate[:, None], "cloglog"))
        numpyro.deterministic("location_marginal_mean_curve", probability * mean)
        p = probability[location_index, obs_index]
        s = lognormal_sigma[location_index]
        likelihood = ZeroInflatedLogNormal(jnp.log1p(-p)-jnp.log(p),
            eta[location_index, obs_index] - .5*s**2, s)
    elif observation_model == "negative_binomial":
        mean_alpha = numpyro.sample("mean_log_nb_concentration", dist.Normal(jnp.log(10.), 1.))
        alpha_sd = numpyro.sample("location_log_nb_concentration_sd", dist.HalfNormal(.5))
        standard_alpha = numpyro.sample("standard_location_log_nb_concentration",
            dist.Normal(0., 1.).expand([n_contrasts]).to_event(1))
        alpha = numpyro.deterministic("location_nb_concentration",
            jnp.exp(mean_alpha + alpha_sd * (contrast_basis @ standard_alpha)))
        days = obs_index[:, None] - jnp.arange(observation_window_days)[None, :]
        expected = numpyro.deterministic("expected_observations", response_scales[location_index]
            * jnp.mean(mean[location_index[:, None], days], axis=1))
        likelihood = dist.NegativeBinomial2(mean=expected, concentration=alpha[location_index])
    else:
        raise ValueError("Unknown spline observation model.")
    with numpyro.plate("observations", len(obs_index)):
        numpyro.sample("observed", likelihood, obs=values)


def prepare_joint_spline_data(dates, values, locations, *, analysis_start, analysis_end, location_order=None,
        location_weights=None, observation_model="zero_inflated_lognormal",
        knot_spacing_days=7., penalty_time_scale_days=14., curvature_prior_scale=.5,
        intercept_prior_sd=2., growth_prior_sd=.08, location_intercept_scale=.75,
        location_growth_scale=.02, location_curvature_prior_scale=.25,
        observation_window_days=1, extrapolation_days=14,
        location_dynamics_prior="halfnormal", location_scale_log_sd=1.):
    """Build the observation grid and contrasts used by the hierarchical spline."""
    if observation_model not in ("zero_inflated_lognormal", "bernoulli_cloglog", "negative_binomial"):
        raise ValueError("Unknown spline observation model.")
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    values = np.asarray(values, dtype=float)
    locations = np.asarray(locations, dtype=str)
    if values.ndim != 1 or len(dates) != len(values) or len(locations) != len(values):
        raise ValueError("Dates, observations, and locations must be aligned one-dimensional vectors.")
    if dates.isna().any() or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Dates and nonnegative observations must be finite.")
    _validate_growth_observations(values, observation_model)
    names = list(location_order) if location_order is not None else list(dict.fromkeys(locations))
    if len(names) < 2 or len(set(names)) != len(names) or set(names) != set(locations):
        raise ValueError("Provide two or more unique locations, with exactly the observed location labels.")
    if any(len(dates[locations == name].unique()) < 3 for name in names):
        raise ValueError("Every location needs at least three distinct observation dates.")
    scales = [curvature_prior_scale, intercept_prior_sd, growth_prior_sd,
              location_intercept_scale, location_growth_scale, location_curvature_prior_scale]
    if not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError("All spline prior scales must be finite and positive.")
    if location_dynamics_prior not in ("halfnormal", "lognormal"):
        raise ValueError("Unknown location dynamics prior.")
    if not np.isfinite(location_scale_log_sd) or location_scale_log_sd <= 0:
        raise ValueError("The local scale log standard deviation must be positive.")
    if (not isinstance(observation_window_days, (int, np.integer)) or observation_window_days < 1
            or (observation_window_days != 1 and observation_model != "negative_binomial")):
        raise ValueError("Positive integer observation windows are supported for NB counts only.")
    if not isinstance(extrapolation_days, (int, np.integer)) or extrapolation_days < 0:
        raise ValueError("extrapolation_days must be a nonnegative integer.")
    if isinstance(location_weights, dict):
        weights = np.array([location_weights[name] for name in names], dtype=float)
    else:
        weights = np.ones(len(names)) if location_weights is None else np.asarray(location_weights, dtype=float)
    if weights.shape != (len(names),) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Provide one positive finite location weight per location.")
    weights = weights / weights.sum()
    order = np.argsort(dates, kind="stable")
    dates, values, locations = dates[order], values[order], locations[order]
    lookup = {name: index for index, name in enumerate(names)}
    index = np.array([lookup[name] for name in locations], dtype=int)
    origin, end = pd.Timestamp(analysis_start), pd.Timestamp(analysis_end)
    if dates.min() - pd.Timedelta(days=observation_window_days - 1) < origin or dates.max() > end:
        raise ValueError("Observation windows must be inside the common spline calendar.")
    duration = (end - origin).days
    basis = NaturalSplineBasis.from_range(0, duration, knot_spacing_days, penalty_time_scale_days)
    days = np.arange(-extrapolation_days, duration+extrapolation_days+1, dtype=float)
    obs_index = (dates-origin).days.to_numpy() + extrapolation_days
    response_scales = np.ones(len(names))
    if observation_model != "bernoulli_cloglog":
        for i in range(len(names)):
            positive = values[(index == i) & (values > 0)]
            response_scales[i] = float(np.median(positive)) if len(positive) else 1.
    fitted = values / response_scales[index] if observation_model == "zero_inflated_lognormal" else values
    arguments = dict(values=jnp.asarray(fitted), obs_index=jnp.asarray(obs_index),
        location_index=jnp.asarray(index), contrast_basis=jnp.asarray(_constraint_basis(weights)),
        eta_basis=jnp.asarray(basis.design(days)), derivative_basis=jnp.asarray(basis.design(days, 1)),
        curvature_basis=jnp.asarray(basis.design(days, 2)), centered_days=jnp.asarray(days-basis.center),
        response_scales=jnp.asarray(response_scales), observation_model=observation_model,
        intercept_prior_sd=intercept_prior_sd, growth_prior_sd=growth_prior_sd,
        curvature_prior_scale=curvature_prior_scale, location_intercept_scale=location_intercept_scale,
        location_growth_scale=location_growth_scale, location_curvature_prior_scale=location_curvature_prior_scale,
        location_dynamics_prior=location_dynamics_prior, location_scale_log_sd=location_scale_log_sd,
        observation_window_days=int(observation_window_days))
    series = dict(grid_dates=(origin + pd.to_timedelta(days, unit="D")).to_numpy(),
        dates=dates.to_numpy(), obs_index=obs_index, observed_values=values,
        location_names=np.asarray(names), location_index=index, location_weights=weights,
        response_scales=response_scales, in_observed_range=(days >= 0) & (days <= duration))
    return basis, arguments, series


def beta_binomial_spline(values, totals, obs_index, eta_basis, derivative_basis, curvature_basis,
                         centered_days, *, curvature_prior_scale=.05, intercept_prior_sd=2.,
                         growth_prior_sd=.08, log_concentration_prior_mean=np.log(100.),
                         log_concentration_prior_sd=1.5):
    intercept = numpyro.sample("eta_intercept", dist.Normal(0., intercept_prior_sd))
    slope = numpyro.sample("linear_growth", dist.Normal(0., growth_prior_sd))
    sigma = numpyro.sample("curvature_scale", dist.HalfNormal(curvature_prior_scale))
    z = numpyro.sample("standard_spline", dist.Normal(0., 1.).expand([eta_basis.shape[1]]).to_event(1))
    coefficients = sigma*z
    eta = numpyro.deterministic("eta", intercept + slope*centered_days + eta_basis@coefficients)
    numpyro.deterministic("growth_rate", slope + derivative_basis@coefficients)
    numpyro.deterministic("eta_curvature", curvature_basis@coefficients)
    probability = numpyro.deterministic("positivity", jnp.clip(-jnp.expm1(-jnp.exp(eta)), 1e-9, 1-1e-9))
    log_phi = numpyro.sample("log_concentration", dist.Normal(log_concentration_prior_mean, log_concentration_prior_sd))
    phi = numpyro.deterministic("concentration", jnp.exp(log_phi))
    numpyro.deterministic("intraclass_correlation", 1/(1+phi))
    p = probability[obs_index]
    numpyro.deterministic("expected_approx_counts", totals*p)
    with numpyro.plate("weeks", len(totals)):
        numpyro.sample("observed", dist.BetaBinomial(p*phi, (1-p)*phi, total_count=totals), obs=values)
