"""Generate Figure 2 trajectories, state-quarter estimates, and correlation tables."""

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import irfft, next_fast_len, rfft

from restim.splines import NaturalSplineBasis

VIRUSES = ("Influenza A", "HMPV", "EV-D68", "RSV", "Influenza B", "SARS-CoV-2")
METHODS = ["Metagenomics detections", "Metagenomics RPKMF", "Quantitative ddPCR", "Clinical"]
RPKMF = "Metagenomics RPKMF"
INTERVALS = Path(__file__).with_name("generation_intervals.json")
QUARTERS = [
    dict(key="Q1", label="Jan–Mar", start="2026-01-01", end="2026-03-31", latest_start="2026-01-01"),
    dict(key="Q2", label="Apr–Jun", start="2026-04-01", end="2026-06-30", latest_start="2026-04-30"),
    dict(key="Q3", label="Jul–10 Sep", start="2026-07-01", end="2026-09-10", latest_start="2026-07-01"),
]
R_QUANTILES = ["R_lower95", "R_lower50", "R_median", "R_upper50", "R_upper95"]
MAP_SUMMARIES = ["mean_R_lower95", "mean_R_median", "mean_R_upper95",
                 "fraction_mean", "fraction_lower95", "fraction_median", "fraction_upper95"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def growth_to_r(growth, mean_days, sd_days):
    base = 1 + sd_days * sd_days / mean_days * growth
    if not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("Growth draw is outside the Gamma generation-interval domain.")
    return base ** ((mean_days / sd_days) ** 2)


def shared_r(linear, coefficients, basis, days, generation):
    growth = linear.reshape(-1, 1) + coefficients.reshape(-1, coefficients.shape[-1]) @ basis.design(days, 1).T
    return growth_to_r(growth, **generation)


def map_summaries(posterior, basis, origin, generation, draw_count, virus):
    """Estimate the fraction of days above one directly from each state's curve."""
    states = posterior["location_names"].astype(str)
    state_index = posterior["location_index"]
    observation_dates = pd.DatetimeIndex(posterior["observation_dates"])
    raw_linear, raw_coefficients = posterior["location_linear"], posterior["location_coefficients"]
    linear = raw_linear.reshape(-1, len(states))
    coefficients = raw_coefficients.reshape(-1, len(states), raw_coefficients.shape[-1])
    if len(linear) != draw_count or len(coefficients) != draw_count:
        raise ValueError(f"Map coefficients and trajectories use different draws for {virus}.")
    rows = []
    for index, state in enumerate(states):
        observed = observation_dates[state_index == index]
        for quarter in QUARTERS:
            start, end, latest_start = (pd.Timestamp(quarter[key]) for key in ("start", "end", "latest_start"))
            supported = observed.min() <= latest_start and observed.max() >= end
            row = dict(virus=virus, quarter=quarter["key"], state=state, supported=bool(supported),
                       quarter_start=quarter["start"], quarter_end=quarter["end"],
                       actual_start="", actual_end="", n_days=0)
            row.update(dict.fromkeys(MAP_SUMMARIES, np.nan))
            if supported:
                first = max(start, observed.min())
                dates = pd.date_range(first, end)
                design = basis.design((dates - origin).days.to_numpy(), 1)
                growth = linear[:, index, None] + coefficients[:, index, :] @ design.T
                state_r = growth_to_r(growth, **generation)
                fractions = (growth > 0).mean(axis=1)
                mean_r = np.quantile(state_r.mean(axis=1), [.025, .5, .975])
                fraction = np.quantile(fractions, [.025, .5, .975])
                row.update(dict(zip(MAP_SUMMARIES, [*mean_r, fractions.mean(), *fraction])))
                row.update(actual_start=str(first.date()), actual_end=str(end.date()), n_days=len(dates))
            rows.append(row)
    return pd.DataFrame(rows)


def zero_lag_pearson(x, y):
    """Compute draw-wise Pearson correlations with the original FFT arithmetic."""
    n = x.shape[1]
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    length = next_fast_len(2 * n - 1)
    product_sum = irfft(np.conj(rfft(x, length, axis=1)) * rfft(y, length, axis=1), length, axis=1)[:, 0]
    sum_x, sum_y = np.cumsum(x, axis=1)[:, -1], np.cumsum(y, axis=1)[:, -1]
    vx = np.cumsum(x * x, axis=1)[:, -1] - sum_x * sum_x / n
    vy = np.cumsum(y * y, axis=1)[:, -1] - sum_y * sum_y / n
    denominator = np.sqrt(np.maximum(vx, 0) * np.maximum(vy, 0))
    if not (denominator > 0).all():
        raise ValueError("A posterior trajectory is constant on the common calendar.")
    return np.clip((product_sum - sum_x * sum_y / n) / denominator, -1, 1)


def correlation_rows(virus, overall, rng):
    common = overall[0][0]
    for dates, _ in overall[1:]:
        common = common.intersection(dates)
    if len(common) < 3 or not common.equals(pd.date_range(common.min(), common.max())):
        raise ValueError(f"Missing common daily observation calendar for {virus}.")
    sampled = [values[rng.integers(0, len(values), 4000)][:, dates.get_indexer(common)] for dates, values in overall]
    rows = []
    for a, b in combinations(range(len(METHODS)), 2):
        r = zero_lag_pearson(sampled[a], sampled[b])
        lower, median, upper = np.quantile(r, [.025, .5, .975])
        rows.append(dict(virus=virus, method_a=METHODS[a], method_b=METHODS[b],
                         common_start=str(common.min().date()), common_end=str(common.max().date()), n_days=len(common),
                         zero_r_lower95=lower, zero_r_median=median, zero_r_upper95=upper, p_zero_r_gt0=(r > 0).mean()))
    return rows


def summarize(posterior_dir, output_dir, interval_scenario):
    input_manifest = json.loads((posterior_dir / "manifest.json").read_text())
    specs = {(record["virus"], record["signal"]): record for record in input_manifest["fits"]}
    if len(input_manifest["fits"]) != len(specs) or set(specs) != set(product(VIRUSES, METHODS)):
        raise ValueError("Expected one fit for each of the six viruses and four surveillance streams.")
    windows = [record["analysis_window"] for record in specs.values()]
    window = windows[0]
    if any(candidate != window for candidate in windows):
        raise ValueError("All fits must use the same analysis window.")
    intervals = json.loads(INTERVALS.read_text())[interval_scenario]
    parameters = ("mean_days", "sd_days")
    if set(intervals) != set(VIRUSES) or any(
            set(values) != set(parameters) or not np.isfinite(list(values.values())).all()
            or min(values.values()) <= 0 for values in intervals.values()):
        raise ValueError("Specify positive finite generation interval means and SDs for all six viruses.")
    rng = np.random.default_rng(20261111)
    curves, map_tables, correlations, sources = [], [], [], []

    for virus in VIRUSES:
        generation = intervals[virus]
        overall = []
        for method in METHODS:
            spec = specs[virus, method]
            if Path(spec["file"]).name != spec["file"]:
                raise ValueError("Posterior archive names must be relative to the posterior directory.")
            path = posterior_dir / spec["file"]
            checksum = sha256(path)
            if checksum != spec["sha256"]:
                raise ValueError(f"Posterior archive checksum mismatch: {path}")
            stride = spec["trajectory_draw_stride"]
            if not isinstance(stride, int) or stride < 1:
                raise ValueError(f"Invalid trajectory draw stride for {virus}, {method}.")
            with np.load(path, allow_pickle=False) as posterior:
                grid = pd.DatetimeIndex(posterior["grid_dates"])
                dates = grid[posterior["in_observed_range"].astype(bool)]
                observed = pd.DatetimeIndex(posterior["observation_dates"])
                origin = grid[spec["extrapolation_days"]]
                basis = NaturalSplineBasis(posterior["knots"], spec["penalty_time_scale_days"])
                np.testing.assert_allclose(basis.transform, posterior["basis_transform"], atol=1e-10, rtol=1e-10)
                linear, coefficient = posterior["shared_linear"], posterior["shared_coefficients"]
                # Weekly counts inform their full seven-day window. Pooled clinical positivity
                # and wastewater samples inform the interval between their first and last dates.
                first = observed.min() - pd.Timedelta(days=spec["observation_window_days"] - 1)
                plot_dates = dates[(dates >= first) & (dates <= observed.max())]
                values = shared_r(linear, coefficient, basis, (plot_dates - origin).days.to_numpy(), generation)
                overall.append((plot_dates, values))
                plot_values = shared_r(linear[:, ::stride], coefficient[:, ::stride], basis,
                                       (plot_dates - origin).days.to_numpy(), generation)
                quantiles = np.quantile(plot_values, [.025, .25, .5, .75, .975], axis=0)
                frame = pd.DataFrame(dict(date=plot_dates.strftime("%Y-%m-%d"), **dict(zip(R_QUANTILES, quantiles)),
                                          virus=virus, signal=method))
                curves.append(frame)
                if method == RPKMF:
                    map_tables.append(map_summaries(posterior, basis, origin, generation, len(plot_values), virus))
            sources.append(dict(virus=virus, signal=method, file=path.name, sha256=checksum,
                                trajectory_draws=len(plot_values), correlation_draws=len(values)))
        correlations.extend(correlation_rows(virus, overall, rng))
        print(f"Summarized Figure 2 inputs for {virus}.", flush=True)

    trajectories = pd.concat(curves, ignore_index=True)
    state_quarters = pd.concat(map_tables, ignore_index=True)
    summary_tables = {
        "trajectories.tsv": trajectories, "state_quarter_summaries.tsv": state_quarters,
        "pairwise_summary.tsv": pd.DataFrame(correlations),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in summary_tables.items():
        frame.to_csv(output_dir / name, sep="\t", index=False)
    manifest = dict(
        viruses=list(VIRUSES), quarters=QUARTERS, map_signal=RPKMF, maps_hierarchical=True,
        pooling_variant="state", analysis_window=window, plot_start=window["start"], plot_end=window["end"],
        generation_interval_scenario=interval_scenario, generation_intervals=intervals,
        sources=sources, correlation_seed=20261111, posterior_pairs=4000,
        files_sha256={name: sha256(output_dir / name) for name in summary_tables},
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posterior-dir", type=Path, default=Path("output/figure2-fitted-posteriors"))
    parser.add_argument("--interval-scenario", choices=tuple(json.loads(INTERVALS.read_text())), default="primary")
    parser.add_argument("--output-dir", type=Path, default=Path("output/figure2-summaries"))
    args = parser.parse_args()
    summarize(args.posterior_dir, args.output_dir, args.interval_scenario)
