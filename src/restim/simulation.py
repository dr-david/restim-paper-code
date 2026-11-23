"""Simulation helpers for presence/absence surveillance."""

import numpy as np


def simulate_detections(loads, *, target_probability=0.6, seed=1):
    """Simulate detections with the target probability at the median load."""
    loads = np.asarray(loads, dtype=float)
    if not 0 < target_probability < 1:
        raise ValueError("target_probability must lie strictly between zero and one.")
    if loads.size == 0 or not np.isfinite(loads).all() or (loads < 0).any():
        raise ValueError("loads must be a finite, non-negative, non-empty array.")
    median = np.median(loads)
    if median <= 0:
        raise ValueError("The median load must be positive.")
    sensitivity = -np.log1p(-target_probability) / median
    probability = -np.expm1(-sensitivity * loads)
    detected = np.random.default_rng(seed).binomial(1, probability)
    return {"detections": detected, "probability": probability,
            "sensitivity": sensitivity, "target_probability": target_probability}
