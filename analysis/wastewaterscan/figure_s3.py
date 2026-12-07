"""Six-target sample-level sequencing timelines for Supplementary Figure S3."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

TARGETS = [
    ("influenza_a", "Influenza A"),
    ("hmpv", "HMPV"),
    ("enterovirus_d68", "EV-D68"),
    ("rsv", "RSV"),
    ("influenza_b", "Influenza B"),
    ("sars_cov2", "SARS-CoV-2"),
]
STATE_NAMES = "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming".split("|")
STATE_ABBREVIATIONS = dict(zip(STATE_NAMES, "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, nargs="?",
                        default=Path("data/wastewaterscan/metagenomic"))
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("output/figure-s3"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames, sources = [], []
    reference = None
    for key, label in TARGETS:
        path = args.input_dir / f"{key}.tsv"
        data = pd.read_csv(path, sep="\t", parse_dates=["date"],
                           usecols=["sample_id", "date", "site_state", "site_code", "detected", "RPKMF"])
        states = data.site_state.map(STATE_ABBREVIATIONS)
        city_numbers = data.site_code.str.fullmatch(r"City [1-9][0-9]*", na=False)
        state_codes = data.site_code.str.fullmatch(r"[A-Z]{2}-[0-9]{2}", na=False) & data.site_code.str[:2].eq(states)
        if not (data.sample_id.is_unique and states.notna().all() and (city_numbers | state_codes).all()):
            raise ValueError(f"Invalid sample IDs, states, or site codes in {path.name}.")
        identity = data[["sample_id", "date", "site_state", "site_code"]].sort_values("sample_id").reset_index(drop=True)
        if reference is None:
            reference = identity
        else:
            pd.testing.assert_frame_equal(reference, identity)
        assert len(data) == 2519
        assert np.isfinite(data.RPKMF).all() and data.RPKMF.ge(0).all()
        np.testing.assert_array_equal(data.detected, data.RPKMF.gt(0).astype(int))
        data["virus"] = label
        frames.append(data)
        sources.append(dict(virus=label, file=path.name, sha256=sha(path)))
    all_data = pd.concat(frames, ignore_index=True)
    sites = reference[["site_state", "site_code"]].drop_duplicates().sort_values(["site_state", "site_code"]).reset_index(drop=True)
    assert len(sites) == 32 and sites.site_state.nunique() == 22
    site_index = {tuple(row): i for i, row in enumerate(sites.to_numpy())}
    labels = [f"{STATE_ABBREVIATIONS[state]} · {alias}" if alias.startswith("City ") else alias
              for state, alias in sites.itertuples(index=False, name=None)]
    minimum, maximum = all_data.date.min(), all_data.date.max()
    positives = all_data.loc[all_data.detected.eq(1), "RPKMF"]
    cmap = LinearSegmentedColormap.from_list("positive_RPKMF", ["#FDD0A2", "#FDAE6B", "#F16913", "#D94801", "#7F2704"])
    norm = LogNorm(vmin=10.**np.floor(np.log10(positives.min())), vmax=10.**np.ceil(np.log10(positives.max())))
    negative = "#56B4E9"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(250 / 25.4, 290 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.205, right=.985, bottom=.065, top=.925, wspace=.075, hspace=.17)
    fig.legend(handles=[Patch(facecolor="white", edgecolor="#AAAAAA", linewidth=.5, label="No sample"),
                        Patch(facecolor=negative, edgecolor="none", label="Not detected")],
               loc="upper left", bbox_to_anchor=(.205, .980), frameon=False, ncol=2, fontsize=7,
               borderaxespad=0, handlelength=1.1, handleheight=.9, columnspacing=1.3)
    cax = fig.add_axes([.62, .969, .34, .008])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                            ticks=[.001, .01, .1, 1, 10, 100, 1000])
    colorbar.minorticks_off()
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=6, length=2, width=.4, pad=1)
    colorbar.set_ticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1000"])
    colorbar.ax.set_title("Positive samples: RPKMF (log scale)", fontsize=7, pad=3)
    audits, plotted = [], []
    for index, ((_, label), data, ax) in enumerate(zip(TARGETS, frames, axes.flat)):
        data = data.sort_values(["date", "site_state", "site_code", "sample_id"]).copy()
        grouping = data.groupby(["site_state", "site_code", "date"], sort=False)
        data["same_day_index"] = grouping.cumcount()
        data["same_day_count"] = grouping.RPKMF.transform("size")
        vertices, colors = [], []
        for row in data.itertuples():
            x = mdates.date2num(row.date)
            site = site_index[row.site_state, row.site_code]
            y0 = site - .45 + .9 * row.same_day_index / row.same_day_count
            y1 = site - .45 + .9 * (row.same_day_index + 1) / row.same_day_count
            vertices.append([(x-.46, y0), (x+.46, y0), (x+.46, y1), (x-.46, y1)])
            colors.append(cmap(norm(row.RPKMF)) if row.detected else matplotlib.colors.to_rgba(negative))
        ax.add_collection(PolyCollection(vertices, facecolors=colors, edgecolors="none", linewidths=0))
        ax.set_xlim(mdates.date2num(minimum)-.5, mdates.date2num(maximum)+.5)
        ax.set_ylim(len(sites)-.5, -.5)
        ax.set_yticks(range(len(sites)), labels)
        ax.tick_params(axis="y", length=0, labelsize=6.1, pad=3)
        ax.tick_params(axis="x", length=2, width=.5, labelsize=7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E8E8E8", linewidth=.4)
        for y in np.arange(.5, len(sites), 1):
            ax.axhline(y, color="#EEEEEE", linewidth=.25, zorder=0)
        for spine in ax.spines.values():
            spine.set_color("#BBBBBB")
            spine.set_linewidth(.5)
        ax.set_title(f"{chr(65+index)}  {label}", loc="left", fontweight="bold", fontsize=9.5, pad=5)
        audits.append(dict(virus=label, samples=len(data), positive=int(data.detected.sum()),
                           negative=int(data.detected.eq(0).sum()), locations=len(sites), states=22,
                           start=str(minimum.date()), end=str(maximum.date()),
                           repeated_location_days=int(grouping.size().gt(1).sum())))
        plotted.append(data[["virus", "sample_id", "date", "site_state", "site_code", "detected", "RPKMF", "same_day_index", "same_day_count"]])
    stem = args.output_dir / "wastewaterscan_six_targets_sequencing_tiles"
    with tempfile.NamedTemporaryFile(suffix=".pdf", dir=args.output_dir, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        fig.savefig(temporary, facecolor="white")
        temporary.replace(stem.with_suffix(".pdf"))
    finally:
        temporary.unlink(missing_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=250, facecolor="white")
    plt.close(fig)
    pd.DataFrame(audits).to_csv(args.output_dir / "sample_counts.tsv", sep="\t", index=False)
    pd.concat(plotted, ignore_index=True).to_csv(args.output_dir / "plotted_samples.tsv", sep="\t", index=False)
    sites.assign(label=labels).to_csv(args.output_dir / "locations.tsv", sep="\t", index=False)
    manifest = dict(sources=sources, source_code_sha256=sha(__file__), samples_per_target=2519,
                    locations=32, states=22, targets=[label for _, label in TARGETS],
                    start=str(minimum.date()), end=str(maximum.date()), detection="RPKMF > 0",
                    positive_color_scale="Shared logarithmic RPKMF scale; no clipping",
                    positive_color_min=float(positives.min()), positive_color_max=float(positives.max()),
                    repeated_samples="Separate vertically subdivided tiles; no averaging or pooling",
                    pdf_sha256=sha(stem.with_suffix(".pdf")))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(pd.DataFrame(audits).to_string(index=False))
    print("EXPORTED", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
