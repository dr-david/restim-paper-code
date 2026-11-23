"""Write the public sequencing tables from local, named source snapshots."""

import argparse
import json
import os
from pathlib import Path
from random import SystemRandom

import numpy as np
import pandas as pd


TARGETS = ("influenza_a", "influenza_b", "hmpv", "enterovirus_d68", "rsv", "sars_cov2")
IDENTITY = ["input_row", "date", "site_state", "site_city"]
PUBLIC = ["sample_id", "date", "site_state", "site_code", "detected", "RPKMF"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--aliases", type=Path, default=Path("data/local/site_aliases.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/wastewaterscan/metagenomic"))
    args = parser.parse_args()
    if args.source_dir.resolve() == args.output_dir.resolve():
        parser.error("Use different source and destination directories.")
    frames = {}
    for target in TARGETS:
        frame = pd.read_csv(args.source_dir / f"{target}.tsv", sep="\t",
                            usecols=[*IDENTITY, "detected", "RPKMF"], dtype={"RPKMF": str})
        frame = frame.sort_values("input_row").reset_index(drop=True)
        values = frame.RPKMF.astype(float)
        if (frame[IDENTITY].isna().any().any() or not frame.input_row.is_unique
                or not np.isfinite(values).all() or values.lt(0).any()
                or not frame.detected.eq(values.gt(0)).all()):
            raise ValueError(f"Invalid sample identity or detection values in {target}.")
        frames[target] = frame
    reference = frames[TARGETS[0]][IDENTITY].copy()
    for frame in frames.values():
        pd.testing.assert_frame_equal(frame[IDENTITY], reference)

    groups = reference[["site_state", "site_city"]].drop_duplicates().groupby("site_state")["site_city"]
    cities_by_state = groups.agg(set).to_dict()
    if args.aliases.is_file():
        aliases = json.loads(args.aliases.read_text())
    else:
        aliases = {}
        rng = SystemRandom()
        for state, cities in cities_by_state.items():
            names = sorted(cities)
            rng.shuffle(names)
            aliases[state] = {name: f"City {i}" for i, name in enumerate(names, 1)}
        args.aliases.parent.mkdir(parents=True, exist_ok=True)
        with open(args.aliases, "x", opener=private_file) as stream:
            json.dump(aliases, stream, indent=2, sort_keys=True)
            stream.write("\n")
    if set(aliases) != set(cities_by_state) or any(
        set(aliases[state]) != cities or set(aliases[state].values()) != {f"City {i}" for i in range(1, len(cities) + 1)}
        for state, cities in cities_by_state.items()
    ):
        raise ValueError("The local dictionary must map each source city to a unique City number within its state.")

    reference["site_code"] = [aliases[state][city] for state, city in zip(reference.site_state, reference.site_city)]
    reference = reference.sort_values(["date", "site_state", "site_code", "input_row"])
    reference["sample_id"] = np.arange(1, len(reference) + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for target, frame in frames.items():
        public = reference.join(frame[["detected", "RPKMF"]])
        public[PUBLIC].to_csv(args.output_dir / f"{target}.tsv", sep="\t", index=False)
    print(f"Wrote {len(frames)} public TSVs with {len(reference)} samples per target.")


def private_file(path, flags):
    return os.open(path, flags, 0o600)


if __name__ == "__main__":
    main()
