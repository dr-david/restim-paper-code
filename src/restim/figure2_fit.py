"""Fit and export the spline posteriors used by the WastewaterSCAN comparison."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from arviz_stats.base import array_stats
import pandas as pd
from numpyro.handlers import block
from numpyro.infer import MCMC, NUTS, init_to_median

from .models import _constraint_basis
from .splines import NaturalSplineBasis
from .wastewater import (
    beta_binomial_spline,
    joint_spline_eta_model,
    prepare_joint_spline_data,
)

GRID_SETTINGS = ("knot_spacing_days", "penalty_time_scale_days", "extrapolation_days")
DAILY_SITES = (
    "overall_eta", "overall_growth_rate", "overall_eta_curvature", "overall_mean_curve",
    "location_eta", "location_growth_rate", "location_eta_curvature", "location_mean_curve",
    "detection_probability", "nonzero_probability", "location_marginal_mean_curve",
    "eta", "growth_rate", "eta_curvature", "positivity", "expected_approx_counts",
)


def prepare_fit(data, model, response, settings, window):
    """Restrict observations to the common calendar and build its shared spline basis."""
    origin, end = (pd.Timestamp(window[key]) for key in ("start", "end"))
    weekly = model in ("weekly_counts", "weekly_positivity")
    first_date = origin + pd.Timedelta(days=6) if weekly else origin
    data = data.loc[data.date.between(first_date, end)].copy()
    if data.empty:
        raise ValueError("No observations in the common analysis window.")
    if weekly and not data.date.dt.dayofweek.eq(5).all():
        raise ValueError("Expected Saturday-ending clinical weeks.")

    if model != "weekly_positivity":
        groups = data.location if weekly else data.site_state
        basis, arguments, series = prepare_joint_spline_data(
            data.date, data[response], groups,
            analysis_start=origin, analysis_end=end, location_order=sorted(groups.unique()), **settings)
        return joint_spline_eta_model, basis, arguments, series

    counts, totals = data[response], data.n_enrolled
    if (not data.date.is_unique or not np.isfinite(data[[response, "n_enrolled"]]).all().all()
            or (counts < 0).any() or (totals <= 0).any() or (counts > totals).any()
            or (counts % 1 != 0).any() or (totals % 1 != 0).any()):
        raise ValueError("Invalid weekly positivity counts or enrolment.")
    duration = (end - origin).days
    ext = settings["extrapolation_days"]
    basis = NaturalSplineBasis.from_range(0, duration, settings["knot_spacing_days"],
                                         settings["penalty_time_scale_days"])
    days = np.arange(-ext, duration + ext + 1, dtype=float)
    obs_index = (data.date - origin).dt.days.to_numpy() + ext
    arguments = dict(
        values=jnp.asarray(counts.to_numpy()), totals=jnp.asarray(totals.to_numpy()),
        obs_index=jnp.asarray(obs_index), eta_basis=jnp.asarray(basis.design(days)),
        derivative_basis=jnp.asarray(basis.design(days, 1)), curvature_basis=jnp.asarray(basis.design(days, 2)),
        centered_days=jnp.asarray(days - basis.center),
        **{key: settings[key] for key in settings if key not in GRID_SETTINGS},
    )
    series = dict(grid_dates=(origin + pd.to_timedelta(days, unit="D")).to_numpy(), dates=data.date.to_numpy(),
                  obs_index=obs_index, in_observed_range=(days >= 0) & (days <= duration))
    return beta_binomial_spline, basis, arguments, series


def sample_fit(model, arguments, sampler, seed):
    """Sample coefficients on CPU using the configured parallel NUTS chains."""
    dense_mass = sampler.get("dense_mass", False)
    if isinstance(dense_mass, list):
        dense_mass = [tuple(group) for group in dense_mass]
    hide = (*DAILY_SITES, "expected_observations")
    kernel = NUTS(block(model, hide=hide), target_accept_prob=sampler["target_accept_prob"],
                  max_tree_depth=sampler["max_tree_depth"], dense_mass=dense_mass,
                  init_strategy=init_to_median(num_samples=20))
    mcmc = MCMC(kernel, num_warmup=sampler["num_warmup"], num_samples=sampler["num_samples"],
                num_chains=sampler["num_chains"], chain_method="parallel", progress_bar=sys.stderr.isatty())
    mcmc.run(jax.random.PRNGKey(seed), **arguments,
             extra_fields=("diverging", "num_steps", "accept_prob", "energy"))
    posterior = {name: np.asarray(value) for name, value in mcmc.get_samples(group_by_chain=True).items()}
    fields = {name: np.asarray(value) for name, value in mcmc.get_extra_fields(group_by_chain=True).items()}
    if not all(np.isfinite(value).all() for value in posterior.values()):
        raise ValueError("Nonfinite posterior coefficients.")
    return posterior, fields


def trajectory_checkpoints(posterior, basis, series, ext):
    """Generate the weekly diagnostic evaluations without storing the daily curves."""
    grid = pd.DatetimeIndex(series["grid_dates"])
    days = (grid[series["in_observed_range"]][::7] - grid[ext]).days.to_numpy()
    derivative = basis.design(days, 1)
    design = basis.design(days)
    time = days - basis.center
    shared = posterior["curvature_scale"][..., None] * posterior["standard_spline"]
    linear = posterior["linear_growth"]
    growth = linear[..., None] + shared @ derivative.T
    yield "overall_growth_rate_checkpoints", growth
    eta = posterior["eta_intercept"][..., None] + linear[..., None] * time + shared @ design.T
    yield "overall_eta_checkpoints", eta
    if "location_names" not in series:
        return
    for index, contrast in enumerate(_constraint_basis(series["location_weights"])):
        slope = posterior["location_growth_sd"] * (posterior["standard_location_growth"] @ contrast)
        local = posterior["location_curvature_scale"][..., None] * np.einsum(
            "j,cdjk->cdk", contrast, posterior["standard_location_spline"], optimize=True)
        yield f"location_growth_rate_checkpoints_{index}", growth + slope[..., None] + local @ derivative.T
        intercept = (posterior["location_intercept_sd"] *
                     (posterior["standard_location_intercept"] @ contrast))
        yield f"location_eta_checkpoints_{index}", eta + intercept[..., None] + slope[..., None] * time + local @ design.T


def diagnose_fit(posterior, fields, basis, series, sampler, settings):
    """Apply the original acceptance criteria to coefficients and weekly curves."""
    rhats, ess_values = [], []
    for value in posterior.values():
        flat = value.reshape(*value.shape[:2], -1)
        for first in range(0, flat.shape[-1], 64):
            chunk = flat[..., first:first + 64]
            rhats.append(array_stats.rhat(chunk, chain_axis=0, draw_axis=1))
            ess_values.append(array_stats.ess(chunk, chain_axis=0, draw_axis=1))
    for _, values in trajectory_checkpoints(posterior, basis, series, settings["extrapolation_days"]):
        rhats.append(np.atleast_1d(array_stats.rhat(values, chain_axis=0, draw_axis=1)))
        ess_values.append(np.atleast_1d(array_stats.ess(values, chain_axis=0, draw_axis=1)))
    rhat, ess = np.concatenate(rhats), np.concatenate(ess_values)
    diverging = int(fields["diverging"].sum())
    depth = float((fields["num_steps"] >= 2 ** sampler["max_tree_depth"] - 1).mean())
    energy = fields["energy"]
    bfmi = float(np.min(np.mean(np.diff(energy, axis=1) ** 2, axis=1) / np.var(energy, axis=1)))
    return dict(
        max_rhat=float(rhat.max()), min_ess_bulk=float(ess.min()), divergences=diverging,
        tree_depth_fraction=depth, min_bfmi=bfmi,
        diagnostics_ok=bool(np.isfinite(rhat).all() and np.isfinite(ess).all() and
                            rhat.max() <= 1.01 and ess.min() >= 400 and diverging == 0 and
                            depth < .01 and bfmi >= .3),
    )


def posterior_arrays(posterior, series, basis, stride, include_locations):
    """Create the compact posterior inputs consumed by the Figure 2 summary."""
    linear = posterior["linear_growth"]
    shared = posterior["curvature_scale"][..., None] * posterior["standard_spline"]
    arrays = dict(shared_linear=linear, shared_coefficients=shared, grid_dates=series["grid_dates"],
                  in_observed_range=series["in_observed_range"], observation_dates=series["dates"],
                  knots=basis.knots, basis_transform=basis.transform)
    if include_locations:
        contrast = _constraint_basis(series["location_weights"])
        slopes = posterior["standard_location_growth"][:, ::stride] @ contrast.T
        curvature = np.einsum("lc,abck->ablk", contrast, posterior["standard_location_spline"][:, ::stride])
        arrays.update(
            location_names=series["location_names"], location_index=series["location_index"],
            location_linear=linear[:, ::stride, None] + posterior["location_growth_sd"][:, ::stride, None] * slopes,
            location_coefficients=(shared[:, ::stride, None, :] +
                                   posterior["location_curvature_scale"][:, ::stride, None, None] * curvature),
        )
    return arrays
