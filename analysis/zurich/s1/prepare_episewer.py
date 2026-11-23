"""Create the EpiSewer measurement table from the Fig. 1 observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, nargs="?",
                        default=Path("output/zurich-fixed28/observations.csv"))
    parser.add_argument("output", type=Path, nargs="?",
                        default=Path("output/zurich-episewer/measurements.csv"))
    args = parser.parse_args()

    observations = pd.read_csv(args.observations, parse_dates=["Date"])
    dates = observations["Date"]
    loads = observations["wastewater_load"]
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Expected complete, unique, increasing measurement dates.")
    if loads.empty or not np.isfinite(loads).all() or not loads.gt(0).all():
        raise ValueError("EpiSewer requires finite, positive loads.")
    measurements = pd.DataFrame(dict(date=dates, concentration=loads / loads.median()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    measurements.to_csv(args.output, index=False)
    print(f"Wrote {len(measurements)} EpiSewer measurements to {args.output}")


if __name__ == "__main__":
    main()
