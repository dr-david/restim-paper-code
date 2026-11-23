"""Shared observation, Gaussian process, and reproduction-number helpers."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import numpyro.distributions as dist


def prepare_load_series(dates: object, loads: object) -> dict:
    """Validate positive quantitative loads and make a daily latent grid."""
    frame = pd.DataFrame(
        {"date": pd.to_datetime(dates), "load": np.asarray(loads, dtype=float)}
    ).dropna()
    frame = frame.loc[np.isfinite(frame["load"])].sort_values("date")
    if frame.empty:
        raise ValueError("No finite load observations were supplied.")
    if (frame["load"] < 0).any() or not (frame["load"] > 0).any():
        raise ValueError("Loads must be non-negative with at least one positive value.")
    scale = float(frame.loc[frame["load"] > 0, "load"].median())
    origin = frame["date"].iloc[0].normalize()
    grid = pd.date_range(origin, frame["date"].iloc[-1].normalize(), freq="D")
    index = (frame["date"].dt.normalize() - origin).dt.days.to_numpy(dtype=int)
    return {
        "dates": frame["date"].to_numpy(), "loads": frame["load"].to_numpy(),
        "grid_dates": grid.to_numpy(), "obs_index": index,
        "scaled_loads": frame["load"].to_numpy() / scale, "response_scale": scale,
    }


def prepare_detection_series(
    dates: object, detections: object, *, grid_frequency="weekly"
) -> dict:
    """Validate binary observations and map them to a daily or weekly grid."""
    frame = pd.DataFrame(
        {"date": pd.to_datetime(dates), "detected": np.asarray(detections)}
    ).dropna()
    frame = frame.sort_values("date")
    if frame.empty:
        raise ValueError("No dated detection observations were supplied.")
    if not frame["detected"].isin([0, 1]).all():
        raise ValueError("Detection observations must be zero or one.")
    if frame["detected"].nunique() < 2:
        raise ValueError("At least one detection and one non-detection are required.")
    if grid_frequency == "weekly":
        # W-SUN periods start on Monday. Individual observations are retained,
        # but samples in one epidemiological week share one latent probability.
        observation_grid_dates = frame["date"].dt.to_period("W-SUN").dt.start_time
        origin = observation_grid_dates.iloc[0]
        final_date = observation_grid_dates.iloc[-1]
        grid = pd.date_range(origin, final_date, freq="7D")
        index = ((observation_grid_dates - origin).dt.days // 7).to_numpy(dtype=int)
        step_days = 7.0
    elif grid_frequency == "daily":
        observation_grid_dates = frame["date"].dt.normalize()
        origin = observation_grid_dates.iloc[0]
        final_date = observation_grid_dates.iloc[-1]
        grid = pd.date_range(origin, final_date, freq="D")
        index = (observation_grid_dates - origin).dt.days.to_numpy(dtype=int)
        step_days = 1.0
    else:
        raise ValueError("grid_frequency must be 'daily' or 'weekly'.")
    return {
        "dates": frame["date"].to_numpy(),
        "detections": frame["detected"].to_numpy(dtype=int),
        "grid_dates": grid.to_numpy(), "obs_index": index,
        "grid_step_days": step_days,
        "grid_frequency": grid_frequency,
    }


def gaussian_kernel_process(noise, amplitude, length_scale, radius):
    """Approximate a squared-exponential GP by Gaussian convolution.

    Convolving white noise with a Gaussian kernel gives a process whose
    covariance is also Gaussian. The finite kernel is truncated at ``radius``;
    L2 normalization keeps the marginal scale close to ``amplitude``.
    """
    offsets = jnp.arange(-radius, radius + 1, dtype=amplitude.dtype)
    weights = jnp.exp(-jnp.square(offsets / length_scale))
    weights = weights / jnp.sqrt(jnp.sum(jnp.square(weights)))
    return amplitude * jnp.convolve(noise, weights, mode="valid")


def reproduction_number_samples(
    fit: dict,
    generation_interval_mean=5.0,
    generation_interval_sd=2.0,
):
    """Convert growth to R using the Wallinga--Lipsitch gamma relationship.

    For a gamma generation interval with mean ``mu`` and standard deviation
    ``sigma``, Euler--Lotka gives

        R = (1 + r * sigma**2 / mu) ** (mu**2 / sigma**2).

    Growth rates and generation-interval moments must use the same time unit.
    """
    mean = float(generation_interval_mean)
    sd = float(generation_interval_sd)
    if mean <= 0 or sd <= 0:
        raise ValueError("Generation-interval mean and SD must be positive.")
    growth = np.asarray(fit["posterior"]["growth_rate"])
    scale = sd**2 / mean
    base = 1.0 + scale * growth
    if np.any(base <= 0):
        minimum_growth = float(growth.min())
        raise ValueError(
            "Growth-rate draws fall outside the gamma generation-interval "
            f"domain r > {-1.0 / scale:.3g}; minimum draw was {minimum_growth:.3g}."
        )
    shape = (mean / sd) ** 2
    return base**shape


class ZeroInflatedLogNormal(dist.Distribution):
    """An atom at zero plus a lognormal density on positive values.

    gate_logits parameterizes P(Y=0). Safe positive placeholders ensure that
    observations at zero never evaluate log(0), including during autodiff.
    """

    arg_constraints = {"gate_logits": dist.constraints.real,
                       "loc": dist.constraints.real, "scale": dist.constraints.positive}
    support = dist.constraints.nonnegative
    pytree_data_fields = ("gate_logits", "loc", "scale")

    def __init__(self, gate_logits, loc, scale, *, validate_args=None):
        self.gate_logits, self.loc, self.scale = jnp.broadcast_arrays(
            jnp.asarray(gate_logits), jnp.asarray(loc), jnp.asarray(scale))
        super().__init__(batch_shape=self.loc.shape, event_shape=(), validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        gate_key, positive_key = jax.random.split(key)
        zero = dist.Bernoulli(logits=self.gate_logits).sample(gate_key, sample_shape)
        positive = dist.LogNormal(self.loc, self.scale).sample(positive_key, sample_shape)
        return jnp.where(zero.astype(bool), 0.0, positive)

    def log_prob(self, value):
        value = jnp.asarray(value)
        safe_value = jnp.where(value > 0, value, 1.0)
        positive = -jax.nn.softplus(self.gate_logits) + dist.LogNormal(
            self.loc, self.scale).log_prob(safe_value)
        result = jnp.where(value == 0, -jax.nn.softplus(-self.gate_logits), positive)
        return jnp.where(jnp.isfinite(value) & (value >= 0), result, -jnp.inf)

    @property
    def mean(self):
        return jax.nn.sigmoid(-self.gate_logits) * jnp.exp(self.loc + 0.5 * self.scale**2)

    @property
    def variance(self):
        weight = jax.nn.sigmoid(-self.gate_logits)
        return weight * jnp.exp(2*self.loc + self.scale**2) * (jnp.exp(self.scale**2)-weight)


def _zilognormal_probability(log_mean, gate_parameter, zero_probability_model):
    if zero_probability_model == "cloglog":
        probability = -jnp.expm1(-jnp.exp(jnp.clip(log_mean + gate_parameter, -700.0, 40.0)))
    elif zero_probability_model == "constant":
        probability = jnp.broadcast_to(jax.nn.sigmoid(-gate_parameter), log_mean.shape)
    else:
        raise ValueError("zero_probability_model must be 'cloglog' or 'constant'.")
    return jnp.clip(probability, 1e-9, 1-1e-9)


def _constraint_basis(weights):
    """Return an orthonormal basis for vectors weighted to sum to zero."""
    weights = np.asarray(weights, dtype=float)
    _, _, right_vectors = np.linalg.svd(weights[None, :], full_matrices=True)
    return right_vectors[1:].T


def _validate_growth_observations(values, observation_model):
    if observation_model not in {"student_t", "bernoulli_cloglog", "zero_inflated_lognormal", "negative_binomial"}:
        raise ValueError("Unknown observation_model.")
    if observation_model == "bernoulli_cloglog":
        array = np.asarray(values, dtype=float)
        if not np.isfinite(array).all() or not np.isin(array, [0, 1]).all():
            raise ValueError("Bernoulli observations must be finite zeros or ones.")
    elif observation_model == "zero_inflated_lognormal":
        array = np.asarray(values, dtype=float)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError("Zero-inflated lognormal observations must be finite and nonnegative.")
    elif observation_model == "negative_binomial":
        array = np.asarray(values, dtype=float)
        if not np.isfinite(array).all() or (array < 0).any() or (array != np.floor(array)).any():
            raise ValueError("Negative-binomial observations must be finite nonnegative integer counts.")
