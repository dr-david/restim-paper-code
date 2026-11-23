"""Prepare and fit the twelve fixed 28-day Gaussian-process models for Figure 1."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from arviz_stats.base import array_stats
from numpyro.infer import MCMC, NUTS, init_to_median

from restim.models import (
    gaussian_kernel_process,
    prepare_detection_series,
    prepare_load_series,
    reproduction_number_samples,
)
from restim.simulation import simulate_detections

START_DATE, END_DATE = pd.Timestamp("2021-03-01"), pd.Timestamp("2021-10-31")
LOAD_COLUMN = "Normalised Viral Load (gc/person/day)"
TARGET_PROBABILITIES = np.arange(1, 10) / 10
SIMULATION_SEED = 20261007
LENGTH_SCALE_DAYS = 28.0
CONVOLUTION_RADIUS_DAYS = 220
RELATIVE_NOISE_MEDIAN = 0.20
RELATIVE_NOISE_LOG_SD = 0.35
SAMPLER = dict(num_warmup=750, num_samples=750, num_chains=4, chain_method="parallel")
TARGET_ACCEPT_PROB = 0.99
GENERATION_INTERVAL = dict(generation_interval_mean=5.0, generation_interval_sd=2.0)


def prepare_observations(input_dir):
    wise = pd.read_csv(input_dir / "2025-10-13-WISE-dPCR.csv", parse_dates=["Date"])
    hospital = pd.read_csv(input_dir / "covid19_hospitalized_switzerland_openzh-phase2.csv", parse_dates=["Date"])
    cases = pd.read_csv(input_dir / "covid19_cases_switzerland_openzh-phase2.csv", parse_dates=["Date"])
    for name, frame, columns in (
        ("WISE", wise, {"Date", "Treatment Plant", "Virus", LOAD_COLUMN}),
        ("hospital", hospital, {"Date", "ZH"}),
        ("cases", cases, {"Date", "ZH_diff"}),
    ):
        if missing := columns.difference(frame.columns):
            raise ValueError(f"{name}: missing columns {sorted(missing)}")

    wastewater = (
        wise.loc[
            wise["Treatment Plant"].eq("ARA Werdhoelzli")
            & wise["Virus"].isin(["SARS-N1", "SARS-N2"])
            & wise.Date.between(START_DATE, END_DATE),
            ["Date", LOAD_COLUMN],
        ]
        .groupby("Date", as_index=False)
        .median(numeric_only=True)
        .rename(columns={LOAD_COLUMN: "wastewater_load"})
    )
    aligned = (
        wastewater.merge(
            hospital.loc[hospital.Date.between(START_DATE, END_DATE), ["Date", "ZH"]]
            .rename(columns={"ZH": "hospitalized"}),
            on="Date", validate="one_to_one",
        )
        .merge(
            cases.loc[cases.Date.between(START_DATE, END_DATE), ["Date", "ZH_diff"]]
            .rename(columns={"ZH_diff": "new_cases"}),
            on="Date", validate="one_to_one",
        )
        .dropna(subset=["wastewater_load", "hospitalized", "new_cases"])
        .sort_values("Date")
        .reset_index(drop=True)
    )
    values = aligned.iloc[:, 1:].to_numpy()
    if aligned.empty or not np.isfinite(values).all():
        raise ValueError("The aligned series must contain finite observations.")
    if (values < 0).any():
        raise ValueError("Observations must be non-negative.")
    return aligned


def simulate_scenarios(aligned):
    summaries, observations = [], []
    for index, target in enumerate(TARGET_PROBABILITIES):
        seed = SIMULATION_SEED + index
        simulated = simulate_detections(aligned.wastewater_load, target_probability=float(target), seed=seed)
        probability, detected = simulated["probability"], simulated["detections"]
        sensitivity = float(simulated["sensitivity"])
        scenario = f"p{int(round(100 * target)):02d}"
        if np.unique(detected).size != 2:
            raise ValueError(f"{scenario} lacks both binary outcomes.")
        summaries.append(dict(
            scenario=scenario, target_probability=target, k=sensitivity,
            n_detections=int(detected.sum()), n_non_detections=int(len(detected) - detected.sum()),
            probability_05=np.quantile(probability, 0.05), probability_95=np.quantile(probability, 0.95),
            seed=seed,
        ))
        observations.append(pd.DataFrame(dict(
            date=aligned.Date, scenario=scenario, target_probability=target, k=sensitivity,
            wastewater_load=aligned.wastewater_load, true_detection_probability=probability,
            detected=detected,
        )))
    return pd.concat(observations, ignore_index=True), pd.DataFrame(summaries)


def sample_growth(n_grid):
    mean = numpyro.sample("mean_growth", dist.Normal(0, 0.08))
    log_amp = numpyro.sample("log_gp_amplitude", dist.Normal(jnp.log(0.05), 0.6))
    amplitude = numpyro.deterministic("gp_amplitude", jnp.exp(log_amp))
    length = numpyro.deterministic("gp_length_scale", jnp.asarray(LENGTH_SCALE_DAYS))
    noise = numpyro.sample(
        "standard_gp", dist.Normal(0, 1).expand([n_grid + 2 * CONVOLUTION_RADIUS_DAYS]).to_event(1)
    )
    return numpyro.deterministic(
        "growth_rate", mean + gaussian_kernel_process(noise, amplitude, length, CONVOLUTION_RADIUS_DAYS)
    )


def continuous_model(values, obs_index, n_grid):
    growth = sample_growth(n_grid)
    initial = numpyro.sample("initial_log_mean", dist.Normal(0, 1))
    integral = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (growth[:-1] + growth[1:]))])
    mean_curve = numpyro.deterministic("mean_curve", jnp.exp(initial + integral))
    log_noise = numpyro.sample(
        "log_relative_noise", dist.Normal(jnp.log(RELATIVE_NOISE_MEDIAN), RELATIVE_NOISE_LOG_SD),
    )
    noise = numpyro.deterministic("relative_noise", jnp.exp(log_noise))
    log_df = numpyro.sample("log_df_minus_two", dist.Normal(jnp.log(10.0), 0.9))
    df = numpyro.deterministic("degrees_freedom", 2 + jnp.exp(log_df))
    mean = mean_curve[obs_index]
    with numpyro.plate("observations", len(obs_index)):
        numpyro.sample("observed", dist.StudentT(df, mean, jnp.maximum(noise * mean, 1e-8)), obs=values)


def binary_model(values, obs_index, n_grid):
    growth = sample_growth(n_grid)
    intercept = numpyro.sample("detection_intercept", dist.Normal(0, 2))
    integral = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (growth[:-1] + growth[1:]))])
    probability = numpyro.deterministic(
        "detection_probability", -jnp.expm1(-jnp.exp(intercept + integral))
    )
    with numpyro.plate("observations", len(obs_index)):
        numpyro.sample(
            "observed", dist.Bernoulli(probs=jnp.clip(probability[obs_index], 1e-9, 1 - 1e-9)), obs=values,
        )


def fit_series(dates, values, model_name, scenario, target, seed):
    dense = ("mean_growth", "log_gp_amplitude")
    if model_name == "Detections":
        series = prepare_detection_series(dates, values, grid_frequency="daily")
        response = series["detections"]
        model = binary_model
        dense += ("detection_intercept",)
    else:
        series = prepare_load_series(dates, values)
        response = series["scaled_loads"]
        model = continuous_model
        dense += ("initial_log_mean", "log_relative_noise", "log_df_minus_two")

    kernel = NUTS(
        model, target_accept_prob=TARGET_ACCEPT_PROB,
        dense_mass=[dense], init_strategy=init_to_median(num_samples=20),
    )
    mcmc = MCMC(kernel, **SAMPLER)
    print(f"Fitting {model_name} ({scenario})", flush=True)
    mcmc.run(
        jax.random.PRNGKey(seed), values=jnp.asarray(response),
        obs_index=jnp.asarray(series["obs_index"], dtype=jnp.int32),
        n_grid=len(series["grid_dates"]),
    )
    posterior = {name: np.asarray(draws) for name, draws in mcmc.get_samples(group_by_chain=True).items()}
    scalar_draws = [draws for draws in posterior.values() if draws.ndim == 2 and np.std(draws) > 1e-12]
    diagnostics = dict(
        model=model_name, scenario=scenario, target_probability=target, seed=seed,
        divergences=int(mcmc.get_extra_fields()["diverging"].sum()),
        max_r_hat=max(float(array_stats.rhat(draws)) for draws in scalar_draws),
        min_ess_bulk=min(float(array_stats.ess(draws)) for draws in scalar_draws),
    )
    growth = posterior["growth_rate"].reshape(-1, len(series["grid_dates"]))
    reproduction = reproduction_number_samples(dict(posterior=dict(growth_rate=growth)), **GENERATION_INTERVAL)
    growth_quantiles = np.quantile(growth, [0.05, 0.5, 0.95], axis=0)
    reproduction_quantiles = np.quantile(reproduction, [0.05, 0.5, 0.95], axis=0)
    summary = pd.DataFrame(dict(
        date=series["grid_dates"], model=model_name, scenario=scenario, target_probability=target,
        growth_lower=growth_quantiles[0], growth_median=growth_quantiles[1], growth_upper=growth_quantiles[2],
        R_lower=reproduction_quantiles[0], R_median=reproduction_quantiles[1], R_upper=reproduction_quantiles[2],
    ))
    return summary, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, nargs="?", default=Path("data/raw"))
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("output/zurich-fixed28"))
    args = parser.parse_args()

    numpyro.set_host_device_count(SAMPLER["num_chains"])
    jax.config.update("jax_enable_x64", True)

    aligned = prepare_observations(args.input_dir)
    detections, simulation_summary = simulate_scenarios(aligned)
    print(f"Prepared {len(aligned)} observations ({aligned.Date.min():%Y-%m-%d} to {aligned.Date.max():%Y-%m-%d})")
    jobs = [
        ("Hospitalizations", "observed", np.nan, aligned.hospitalized.to_numpy(), 2100),
        ("New cases", "observed", np.nan, aligned.new_cases.to_numpy(), 2101),
        ("Wastewater load", "observed", np.nan, aligned.wastewater_load.to_numpy(), 2102),
    ]
    for index, row in enumerate(simulation_summary.itertuples(index=False)):
        values = detections.loc[detections.scenario.eq(row.scenario), "detected"].to_numpy()
        jobs.append(("Detections", row.scenario, row.target_probability, values, 2200 + index))
    results = [fit_series(aligned.Date, values, model, scenario, target, seed)
               for model, scenario, target, values, seed in jobs]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "observations": aligned,
        "detection_observations": detections,
        "simulation_summary": simulation_summary,
        "rt_posterior_summary": pd.concat([summary for summary, _ in results], ignore_index=True),
        "mcmc_diagnostics": pd.DataFrame([diagnostics for _, diagnostics in results]),
    }
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    metadata = dict(
        fixed_length_scale_days=LENGTH_SCALE_DAYS, convolution_radius_days=CONVOLUTION_RADIUS_DAYS,
        sampler=dict(SAMPLER, target_accept_prob=TARGET_ACCEPT_PROB),
        generation_interval=GENERATION_INTERVAL, simulation_seed=SIMULATION_SEED,
        n_observations=len(aligned), numpyro_version=numpyro.__version__, jax_version=jax.__version__,
    )
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote the Figure 1 fit summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
