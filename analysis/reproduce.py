"""Refit the models and regenerate all five figures in a fresh output folder."""

import argparse
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
WASTEWATER = DATA / "wastewaterscan"
GEOGRAPHY = WASTEWATER / "geography"
METAGENOMIC = ROOT / "data/wastewaterscan/metagenomic"
ZURICH_INPUTS = (
    "2025-10-13-WISE-dPCR.csv",
    "covid19_cases_switzerland_openzh-phase2.csv",
    "covid19_hospitalized_switzerland_openzh-phase2.csv",
)
REQUIREMENTS = (ROOT / "requirements-figure1.txt", ROOT / "requirements-s3.txt")
R_PREFLIGHT = r"""
packages <- c("cmdstanr", "digest", "dplyr", "EpiSewer", "ggplot2", "jsonlite",
              "patchwork", "readr", "scales", "sf", "tidyr")
missing <- packages[!vapply(packages, requireNamespace, quietly = TRUE, logical(1))]
if (length(missing)) stop("Restore the R library from renv.lock. Missing packages: ",
                          paste(missing, collapse = ", "), call. = FALSE)
lock <- jsonlite::read_json("renv.lock")$Packages
for (pkg in packages) {
    installed <- utils::packageDescription(pkg)
    expected <- lock[[pkg]]
    if (package_version(installed$Version) != package_version(expected$Version) ||
        (!is.null(expected$RemoteSha) && !identical(installed$RemoteSha, expected$RemoteSha)))
        stop("Restore ", pkg, " to the version in renv.lock.", call. = FALSE)
}
source("analysis/zurich/s1/common.R")
invisible(generation_kernel())
if (nzchar(Sys.getenv("CMDSTAN"))) cmdstanr::set_cmdstan_path(Sys.getenv("CMDSTAN"))
if (!identical(as.character(cmdstanr::cmdstan_version()), "2.40.0"))
    stop("Set CMDSTAN to CmdStan 2.40.0 as documented in the README.", call. = FALSE)
cat("R", as.character(getRversion()), "\n")
for (pkg in packages)
    cat(pkg, as.character(utils::packageVersion(pkg)), "\n")
"""


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_inputs():
    recipe = json.loads((ROOT / "analysis/wastewaterscan/figure2_fits.json").read_text())
    fit_inputs = {ROOT / "data" / job["data"]: job["data_sha256"] for job in recipe["fits"]}
    paths = (*[DATA / name for name in ZURICH_INPUTS], GEOGRAPHY / "us_states_insets.gpkg", *fit_inputs)
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
    if missing:
        raise ValueError("Missing input snapshots. See data/README.md.\n  " + "\n  ".join(sorted(missing)))
    hashes = {path: sha256(path) for path in paths}
    for path, expected in fit_inputs.items():
        if hashes[path] != expected:
            raise ValueError(f"Input snapshot checksum differs for {path.relative_to(ROOT)}.")
    return hashes


def check_environment():
    package = find_spec("restim")
    if not package or not package.origin or not Path(package.origin).resolve().is_relative_to(ROOT / "src"):
        raise ValueError("Install this checkout with python -m pip install -e . "
                         "in the Python environment you are using for this command.")
    mismatches = []
    for requirements in REQUIREMENTS:
        for line in requirements.read_text().splitlines():
            pin = line.strip()
            if not pin or pin.startswith("#"):
                continue
            name, expected = pin.split("==")
            try:
                installed = version(name)
            except PackageNotFoundError:
                installed = "missing"
            if installed != expected:
                mismatches.append(f"{pin} ({installed})")
    if mismatches:
        raise ValueError("Install the pinned Python requirements from the README.\n  " + "\n  ".join(mismatches))

    rscript = shutil.which("Rscript")
    if not rscript:
        raise ValueError("Rscript was not found on PATH. See the environment setup in README.md.")
    env = os.environ.copy()
    env.setdefault("R_LIBS_USER", str(ROOT / ".r-library"))
    cmdstan = ROOT / "output/cmdstan/cmdstan-2.40.0"
    if cmdstan.is_dir():
        env.setdefault("CMDSTAN", str(cmdstan))
    probe = subprocess.run([rscript, "--vanilla", "-e", R_PREFLIGHT], cwd=ROOT, env=env,
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise ValueError("R or CmdStan setup is incomplete. See README.md.\n" + probe.stderr.strip())
    return rscript, env, probe.stdout


def run_signature(inputs, r_versions):
    code = (ROOT / "analysis", ROOT / "src/restim")
    files = [path for directory in code for path in directory.rglob("*")
             if path.is_file() and path.suffix in (".py", ".R", ".json")]
    files.extend((*REQUIREMENTS, ROOT / "renv.lock", ROOT / "pyproject.toml"))
    hashes = {str(path.relative_to(ROOT)): value for path, value in inputs.items()}
    hashes.update({str(path.relative_to(ROOT)): sha256(path) for path in files})
    state = dict(files=hashes, python=sys.version, r=r_versions)
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def workflow(run, rscript):
    py = (sys.executable, "-I")
    r = (rscript, "--vanilla")
    zurich = run / "zurich-fixed28"
    efficiency = run / "zurich-efficiency"
    epiestim = run / "zurich-epiestim"
    episewer = run / "zurich-episewer"
    measurements = episewer / "measurements.csv"
    posteriors = run / "figure2-posteriors"
    summaries = run / "figure2-summaries"
    fit_figure2 = (*py, "analysis/wastewaterscan/fit_figure2.py", "--data-dir", ROOT / "data",
                   "--output-dir", posteriors)
    return (
        ("S2 sampling efficiency", (*r, "analysis/zurich/efficiency.R", DATA, efficiency)),
        ("Figure 1 fits", (*py, "analysis/zurich/fit_fixed28.py", DATA, zurich)),
        ("Figure 1 plot", (*r, "analysis/zurich/figure1.R", zurich, efficiency, run / "figure1")),
        ("S1 EpiEstim", (*r, "analysis/zurich/s1/fit_epiestim.R", DATA, epiestim)),
        ("S1 EpiSewer inputs", (*py, "analysis/zurich/s1/prepare_episewer.py",
                                zurich / "observations.csv", measurements)),
        ("S1 EpiSewer fit", (*r, "analysis/zurich/s1/fit_episewer.R", measurements, episewer)),
        ("S1 plot", (*r, "analysis/zurich/figure_s1.R", zurich, epiestim, episewer, run / "figure-s1")),
        ("S3 plot", (*py, "analysis/wastewaterscan/figure_s3.py", METAGENOMIC, run / "figure-s3")),
        ("Figure 2 EV-D68 clinical fit", (*fit_figure2, "--job", "enterovirus_d68-clinical")),
        ("Figure 2 remaining fits", fit_figure2),
        ("Figure 2 summaries", (*py, "analysis/wastewaterscan/summarize_figure2.py",
                                "--posterior-dir", posteriors, "--output-dir", summaries)),
        ("Figure 2 plot", (*r, "analysis/wastewaterscan/figure2.R", summaries, GEOGRAPHY, run / "figure2")),
    )


def save_progress(path, signature, completed):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(signature=signature, completed=completed), indent=2) + "\n")
    temporary.replace(path)


def reproduce(run, resume, signature, rscript, env):
    steps = workflow(run, rscript)
    progress = run / "progress.json"
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A reproduction is already running in {run}.") from error
        if resume:
            previous = json.loads(progress.read_text())
            if previous["signature"] != signature:
                raise ValueError("Code, inputs, or runtime versions changed. Start a fresh run.")
            completed = previous["completed"]
        else:
            completed = []
            save_progress(progress, signature, completed)
        print(f"Reproduction output: {run}", flush=True)
        for name, command in steps:
            if name in completed:
                print(f"Already finished: {name}", flush=True)
                continue
            print(f"\nRunning {name}", flush=True)
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            completed.append(name)
            save_progress(progress, signature, completed)
    print(f"Finished all five figures. Results: {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check the inputs and environment without fitting.")
    mode.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Continue a previous run.")
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        raise ValueError("Use the Python 3.12 environment documented in README.md.")
    inputs = check_inputs()
    rscript, env, r_versions = check_environment()
    if args.check:
        print(f"Ready to run with {len(inputs)} input snapshots, {sys.executable}, and {rscript}.")
        return
    signature = run_signature(inputs, r_versions)
    if args.resume:
        run = args.resume.resolve()
        if not (run / "progress.json").is_file():
            raise ValueError(f"No reproduction progress file in {run}. Use the output folder printed at startup.")
    else:
        output = ROOT / "output"
        output.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="reproduction-", dir=output))
    try:
        reproduce(run, args.resume is not None, signature, rscript, env)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        if (run / "progress.json").is_file():
            print(f"Resume this run with --resume {run}", file=sys.stderr)
        raise


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)
