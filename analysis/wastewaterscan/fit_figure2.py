"""Run the 24 harmonized WastewaterSCAN fits and export the Figure 2 posterior inputs."""

import argparse
import hashlib
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

RECIPE = Path(__file__).with_name("figure2_fits.json")
SOURCE = Path(__file__).resolve().parents[2] / "src" / "restim"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    handle, filename = tempfile.mkstemp(dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def sampler_for(recipe, overrides):
    sampler = {**recipe["sampler_defaults"], **overrides}
    if "dense_mass" in sampler:
        sampler["dense_mass"] = recipe["dense_mass_blocks"][sampler["dense_mass"]]
    return sampler


def job_key(recipe, job):
    sources = (Path(__file__), *(SOURCE / name for name in ("figure2_fit.py", "wastewater.py", "models.py", "splines.py")))
    configuration = dict(
        job=job, sampler_defaults=recipe["sampler_defaults"], dense_mass_blocks=recipe["dense_mass_blocks"],
        analysis_window=recipe["analysis_window"], spline_settings=recipe["spline_settings"],
        model_settings=recipe["model_settings"][job["model"]],
        source_sha256={path.name: sha256(path) for path in sources},
        packages={package: version(package) for package in ("jax", "jaxlib", "numpyro", "numpy", "pandas", "scipy", "arviz-stats")},
    )
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()


def record_path(output, job):
    return output / "fit-records" / f"{job['id']}.json"


def completed_fit(output, job, key):
    path = record_path(output, job)
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record["run_sha256"] != key:
        return None
    archive = output / record["file"]
    if not archive.is_file() or sha256(archive) != record["sha256"]:
        return None
    return record


def export_archive(output, name, arrays):
    import numpy as np

    # Zip writes seek within the file, so build the archive before copying it
    # into the result directory. A completed archive is installed atomically.
    with tempfile.TemporaryDirectory(prefix="restim-figure2-") as scratch:
        compressed = Path(scratch) / "posterior.npz"
        np.savez_compressed(compressed, **arrays)
        checksum = sha256(compressed)
        destination = output / f"{name}-{checksum[:16]}.npz"
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(compressed, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination.name, checksum


def run_fit(recipe, job, input_path, output, key):
    sampler = sampler_for(recipe, job["sampler"])
    os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={sampler['num_chains']} "
                               "--xla_cpu_multi_thread_eigen=false")
    os.environ["JAX_PLATFORMS"] = "cpu"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

    import jax
    import pandas as pd
    from restim.figure2_fit import diagnose_fit, posterior_arrays, prepare_fit, sample_fit

    jax.config.update("jax_enable_x64", True)
    if jax.local_device_count() != sampler["num_chains"]:
        raise RuntimeError("CPU device count differs from the planned number of chains.")
    group_or_total = {"weekly_counts": "location", "weekly_positivity": "n_enrolled"}.get(job["model"], "site_state")
    data = pd.read_csv(input_path, sep="\t", parse_dates=["date"], usecols=["date", job["response"], group_or_total])
    settings = {**recipe["spline_settings"], **recipe["model_settings"][job["model"]]}
    window = recipe["analysis_window"]
    model, basis, arguments, series = prepare_fit(data, job["model"], job["response"], settings, window)
    print(f"Fitting {job['id']} with {sampler['num_chains']} CPU chains.", flush=True)
    posterior, fields = sample_fit(model, arguments, sampler, job["seed"])
    quality = diagnose_fit(posterior, fields, basis, series, sampler, settings)
    quality = {name: value if isfinite(value) else None for name, value in quality.items()}
    quality_path = output / "fit-records" / f"{job['id']}.diagnostics.json"
    write_json(quality_path, quality)
    if not quality["diagnostics_ok"]:
        print(f"Warning: {job['id']} did not meet the original sampling thresholds. "
              f"Continuing with diagnostics_ok=false. See {quality_path}.", file=sys.stderr, flush=True)

    stride = job["trajectory_draw_stride"]
    arrays = posterior_arrays(posterior, series, basis, stride, job["signal"] == "Metagenomics RPKMF")
    filename, checksum = export_archive(output, job["id"], arrays)
    record = dict(
        id=job["id"], virus=job["virus"], signal=job["signal"], file=filename, sha256=checksum,
        analysis_window=window, observation_window_days=settings.get("observation_window_days", 1),
        fitted_rows=len(series["dates"]), spatial_units=len(series.get("location_names", ["pooled"])),
        penalty_time_scale_days=settings["penalty_time_scale_days"],
        extrapolation_days=settings["extrapolation_days"], trajectory_draw_stride=stride,
        run_sha256=key, data_sha256=job["data_sha256"], diagnostics=quality,
        posterior_draws_per_chain=arrays["shared_linear"].shape[1],
    )
    write_json(record_path(output, job), record)
    print(f"Saved {job['id']} posterior to {filename}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/figure2-fitted-posteriors"))
    parser.add_argument("--job", help="Run a single fit ID from figure2_fits.json.")
    args = parser.parse_args()
    recipe = json.loads(RECIPE.read_text())
    jobs = {job["id"]: job for job in recipe["fits"]}
    if args.job is not None and args.job not in jobs:
        parser.error(f"Unknown fit ID {args.job!r}. See figure2_fits.json.")
    selected = [jobs[args.job]] if args.job else list(jobs.values())
    inputs = {job["id"]: args.data_dir / job["data"] for job in selected}
    for job in selected:
        input_path = inputs[job["id"]]
        if not input_path.is_file():
            parser.error(f"Missing fitting snapshot for {job['id']}: {input_path}. See data/README.md.")
        if sha256(input_path) != job["data_sha256"]:
            parser.error(f"Input snapshot checksum differs for {job['id']}: {input_path}")
    output = args.output_dir
    (output / "fit-records").mkdir(parents=True, exist_ok=True)
    for job in selected:
        key = job_key(recipe, job)
        if completed_fit(output, job, key):
            print(f"Using the completed fit for {job['id']}.", flush=True)
        elif args.job is None:
            # Each worker initializes JAX with the recorded two or four devices.
            subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()),
                            "--data-dir", str(args.data_dir), "--output-dir", str(output),
                            "--job", job["id"]], check=True)
        else:
            run_fit(recipe, job, inputs[job["id"]], output, key)
    if not all(record_path(output, job).is_file() for job in jobs.values()):
        return
    records = [completed_fit(output, job, job_key(recipe, job)) for job in jobs.values()]
    if all(record is not None for record in records):
        write_json(output / "manifest.json", dict(fits=records))
        print(f"All 24 posterior inputs are ready in {output}.", flush=True)


if __name__ == "__main__":
    main()
