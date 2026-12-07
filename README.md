# restim-paper-code

Reproduction code for *Sequencing-based estimation of epidemic dynamics from wastewater surveillance*.

## Reproduce all figures

To rerun the analysis, obtain the 22 prepared input snapshots listed in the [input manifest](data/README.md) and place them in the specified directories.

Create a dedicated Python environment from the repository root. In a shell with Conda activation configured, run:

```sh
mamba env create --prefix "$PWD/.mamba-env" --file environment.yml
conda activate "$PWD/.mamba-env"
python -m pip install --no-build-isolation -r requirements-figure1.txt -r requirements-s3.txt -e .
python -m pip check
```

Restore the [R 4.5.2 library](#environment) and set up [CmdStan 2.40.0 for S1](#supplementary-figure-s1--zurich-method-comparison) once. Use the same Python environment to run the analysis.

```sh
python -I analysis/reproduce.py --check
python -I analysis/reproduce.py
```

The full run refits the models and renders Figures 1 and 2 and Supplementary Figures S1–S3. It prints the path to a fresh, Git-ignored `output/reproduction-*` directory. Figure 2 fits can take several hours.

To continue after an interruption, pass that same directory to `--resume`. Completed stages are reused, and an interrupted Figure 2 batch resumes from its saved individual fits. Start a new run after changes to the inputs, code, or installed versions.

```sh
python -I analysis/reproduce.py --resume output/reproduction-XXXXXXXX
```

## Supplementary Figure S2 · Zurich sampling efficiency

This workflow runs the Zurich growth-rate bootstrap and produces the four-panel sampling-efficiency figure. It also generates the inputs for the efficiency panel in Figure 1.

### Environment

The reference run uses R 4.5.2. From the repository root, restore the package versions recorded in `renv.lock` into a local library.

```sh
mkdir -p .r-library
R_LIBS_USER="$PWD/.r-library" Rscript --vanilla -e '
  if (!requireNamespace("renv", quietly = TRUE)) {
    install.packages("renv", repos = "https://cloud.r-project.org")
  }
  renv::restore(library = Sys.getenv("R_LIBS_USER"), prompt = FALSE)
'
```

### Run

Use the three snapshots listed in the [input manifest](data/README.md). The script defaults to `data/raw/` and accepts an input directory and an output directory as positional arguments.

```sh
R_LIBS_USER="$PWD/.r-library" Rscript --vanilla analysis/zurich/efficiency.R
```

The command writes `efficiency_composite.pdf` and `efficiency_composite.png` to `output/zurich-efficiency/`, alongside the bootstrap and summary tables. Figure 1 uses `observations.csv`, `information_ess.csv`, and `bootstrap_estimates.csv` from the same run.

The reference run uses 200 bootstrap replicates and master seed `20261011`. The aligned data contain 31 daily observations with 8,073 reported cases. The selected hospital alignment is +12 days.

## Figure 1 · Zurich surveillance and simulated detections

Figure 1 uses the same three Swiss snapshots as Figure S2. The fit command aligns 240 daily observations from March to October 2021 and simulates nine detection series. It fits three quantitative and nine detection models using a fixed Gaussian-process length scale of 28 days.

### Python environment

Use the [Mamba environment](#reproduce-all-figures) for the full workflow. For Figure 1 alone, install the shared package and the Figure 1 pins in a dedicated Python 3.12 environment.

```sh
python -m pip install -r requirements-figure1.txt -e .
```

### Fit and plot

Run the fit command, then run the plot command. The plot command also uses the S2 tables from the run above and the same R environment.

```sh
python analysis/zurich/fit_fixed28.py
R_LIBS_USER="$PWD/.r-library" Rscript --vanilla analysis/zurich/figure1.R
```

The fit command defaults to `data/raw/` and `output/zurich-fixed28/`. It accepts alternative input and output directories as positional arguments. The fixed-28-day fits use four NUTS chains with 750 warmup iterations and 750 retained draws per chain. It writes the prepared observations, detection simulations, posterior summaries and diagnostics.

The plot command accepts a fit directory, an S2 output directory, and a figure output directory as positional arguments. By default it uses `output/zurich-fixed28/` and `output/zurich-efficiency/` and writes the PDF, PNG, and panel F tables to `output/figure1/`.

## Supplementary Figure S1 · Zurich method comparison

S1 reads the three quantitative GP trajectories and their 90% intervals directly from the Fig. 1 fit summaries. The clinical comparator uses the original 28-day EpiEstim windows and 56 days of clinical prehistory. The script evaluates the exact per-window Gamma posteriors using the same discrete generation kernel as EpiSewer. The hospital calculation treats occupancy as an exploratory proxy.

Use the Python environment for Fig. 1, restore the R library from the updated `renv.lock`, and build CmdStan 2.40.0 once. The fit also accepts an existing installation of that version via `CMDSTAN`. [CmdStan installation guide](https://mc-stan.org/docs/cmdstan-guide/installation.html)

```sh
mkdir -p output/cmdstan
export R_LIBS_USER="$PWD/.r-library"
Rscript --vanilla -e 'cmdstanr::install_cmdstan(dir = "output/cmdstan", version = "2.40.0", cores = 4)'
export CMDSTAN="$PWD/output/cmdstan/cmdstan-2.40.0"
```

After the Fig. 1 fits are available, run the comparison from the repository root.

```sh
Rscript --vanilla analysis/zurich/s1/fit_epiestim.R
python analysis/zurich/s1/prepare_episewer.py
Rscript --vanilla analysis/zurich/s1/fit_episewer.R
Rscript --vanilla analysis/zurich/figure_s1.R
```

EpiSewer reuses the Fig. 1 wastewater observations scaled by their temporal median. The script applies the original Stan patch to the pinned EpiSewer revision and runs four CmdStan chains with 1,000 warmup iterations and 1,000 retained draws per chain. The original fit took about 11 minutes with four chains in parallel. [EpiSewer source revision](https://github.com/adrian-lison/EpiSewer/tree/e542b98f01281f7ce1046c4d69453e56e57f7100)

S1 plots EpiEstim at the exact window midpoints, 13.5 days before the final date of each window, and excludes EpiSewer's initial seeding period. The PDF, PNG, trajectories, and input checksums go to `output/figure-s1/`.

## Supplementary Figure S3 · WastewaterSCAN sequencing detections

S3 plots the six-target sequencing snapshot described in the [input manifest](data/README.md#wastewaterscan-sequencing-inputs). Each panel shows the same 2,519 samples from 32 pseudonymized locations across 22 states. Separate samples collected at the same location on the same day get separate tiles.

From the repository root, use Python 3.12 and install the pinned plotting dependencies.

```sh
python -m pip install -r requirements-s3.txt
python analysis/wastewaterscan/figure_s3.py
```

The script defaults to the local inputs in `data/wastewaterscan/metagenomic/` and writes the PDF, PNG, sample counts, plotted data, location labels, and input checksums to `output/figure-s3/`. It accepts alternative input and output directories as positional arguments.

## Figure 2 · WastewaterSCAN comparison

All wastewater fits use one curve per state, with partial pooling across states. Every sample contributes separately to its state's likelihood, including samples collected on the same day. The detection model uses the individual Bernoulli outcomes. The quantitative models use a zero-inflated lognormal likelihood for each RPKMF or RT-dPCR measurement, scaled by the median positive measurement in that state and stream. The maps use the state RPKMF fits and show state polygons. The curves labelled **detections** and **detections + RPKMF** show the two metagenomic fits.

The fits share a calendar of 2 November 2025 through 12 September 2026, the 45 complete Sunday-to-Saturday weeks inside the common wastewater and clinical coverage. The spline basis has the same knots across all 24 fits, with a maximum spacing of 21 days, a 14-day penalty time scale, and 14 days of extrapolation in the computational grid. Weekly clinical counts use seven-day observation windows. The pooled EV-D68 clinical positivity uses its Saturday observation date. Clinical geography follows the source series. The shared wastewater curve uses an equal-state constraint on the deviations, and each state's sample count contributes to the likelihood. [Input windows and counts](data/README.md#figure-2-analysis-window)

### Fit and plot Figure 2 separately

Use the Python and R environments from the full workflow.

```sh
python -I analysis/wastewaterscan/fit_figure2.py
python -I analysis/wastewaterscan/summarize_figure2.py
R_LIBS_USER="$PWD/.r-library" Rscript --vanilla analysis/wastewaterscan/figure2.R
```

The [fit recipe](analysis/wastewaterscan/figure2_fits.json) lists the input checksums, sampler settings, and seeds. Influenza A sequencing is fit directly at the state level on the common spline grid. The fitter saves completed posteriors, prints warnings for flagged sampling diagnostics, and records the diagnostics alongside the archives. Use `--job influenza_a-rpkmf` to run a single model. Rerunning the command reuses matching archives and writes the manifest for the summary step once all 24 are ready.

The Figure 2 commands use the prepared RT-dPCR data matched to sequencing by plant and collection date. All six targets use the same 2,424 RT-dPCR samples. The summary step saves trajectories and state-quarter estimates. It writes all 36 pairwise correlations, calculated over the common daily span of the fitted curves, to `pairwise_summary.tsv`.

### Generation intervals for R(t)

The reporting step uses a Gamma generation interval to convert each posterior growth-rate draw to R(t). Figure 2 uses the primary settings in the [reporting configuration](analysis/wastewaterscan/generation_intervals.json). To regenerate the shorter-interval summaries from an existing full run, use the printed run directory in place of `RUN_DIR`.

```sh
python -I analysis/wastewaterscan/summarize_figure2.py \
  --posterior-dir RUN_DIR/figure2-posteriors --interval-scenario shorter \
  --output-dir RUN_DIR/figure2-summaries-shorter
R_LIBS_USER="$PWD/.r-library" Rscript --vanilla analysis/wastewaterscan/figure2.R \
  RUN_DIR/figure2-summaries-shorter data/raw/wastewaterscan/geography RUN_DIR/figure2-shorter
```
