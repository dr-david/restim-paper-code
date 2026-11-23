"""Natural cubic spline basis shared by the wastewater analyses."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space, solve_triangular


@dataclass
class NaturalSplineBasis:
    """All natural-cubic degrees of freedom, with a whitened curvature penalty.

    Time is in calendar days. The penalty is integral [d²eta/du²]² du,
    where u = t / penalty_time_scale_days. The two affine directions are
    modeled separately; no ridge is added to them and no modes are dropped.
    """

    knots: np.ndarray
    penalty_time_scale_days: float = 14.0

    def __post_init__(self):
        self.knots = np.asarray(self.knots, dtype=float)
        if (self.knots.ndim != 1 or len(self.knots) < 3
                or not np.isfinite(self.knots).all() or np.any(np.diff(self.knots) <= 0)):
            raise ValueError("At least three finite, strictly increasing knots are required.")
        if not np.isfinite(self.penalty_time_scale_days) or self.penalty_time_scale_days <= 0:
            raise ValueError("penalty_time_scale_days must be finite and positive.")
        self.center = float((self.knots[0] + self.knots[-1]) / 2)
        self._cardinal = CubicSpline(self.knots, np.eye(len(self.knots)), bc_type="natural")
        # eta'' is linear on every interval, so two-point Gauss quadrature
        # integrates every pairwise product exactly (up to roundoff).
        half = np.diff(self.knots) / 2
        middle = (self.knots[1:] + self.knots[:-1]) / 2
        nodes = (middle[:, None] + half[:, None] * np.array([-1, 1]) / np.sqrt(3)).ravel()
        weights = np.repeat(half, 2)
        second = self._cardinal(nodes, 2)
        self.penalty = (second.T @ (weights[:, None] * second)
                        * self.penalty_time_scale_days**3)
        affine = np.column_stack([np.ones(len(self.knots)), self.knots - self.center])
        self.contrast = null_space(affine.T)
        reduced = self.contrast.T @ self.penalty @ self.contrast
        self.cholesky = np.linalg.cholesky((reduced + reduced.T) / 2)
        # If v = C L^-T z, then v' K v = z'z exactly.
        self.transform = self.contrast @ solve_triangular(
            self.cholesky.T, np.eye(len(self.knots) - 2), lower=False
        )

    @classmethod
    def from_range(cls, first_day, last_day, knot_spacing_days=7.0,
                   penalty_time_scale_days=14.0):
        if (not np.isfinite([first_day, last_day, knot_spacing_days]).all()
                or last_day <= first_day or knot_spacing_days <= 0):
            raise ValueError("Time range and knot spacing must be finite and positive.")
        intervals = max(2, int(np.ceil((last_day - first_day) / knot_spacing_days)))
        return cls(np.linspace(first_day, last_day, intervals + 1), penalty_time_scale_days)

    def design(self, days, derivative=0):
        """Evaluate eta (0), d eta/d day (1), or d² eta/d day² (2).

        SciPy's default extrapolation continues the end cubic. We explicitly
        replace it by a line, so growth is constant outside either boundary.
        """
        days = np.asarray(days, dtype=float)
        if days.ndim != 1 or not np.isfinite(days).all() or derivative not in (0, 1, 2):
            raise ValueError("Use finite one-dimensional times and derivative 0, 1, or 2.")
        clipped = np.clip(days, self.knots[0], self.knots[-1])
        matrix = self._cardinal(clipped, derivative)
        outside = days != clipped
        if derivative == 0:
            matrix += (days - clipped)[:, None] * self._cardinal(clipped, 1)
        elif derivative == 2:
            matrix[outside] = 0
        return matrix @ self.transform

    def affine_design(self, days, derivative=0):
        days = np.asarray(days, dtype=float)
        if derivative == 0:
            return np.column_stack([np.ones(len(days)), days - self.center])
        if derivative == 1:
            return np.column_stack([np.zeros(len(days)), np.ones(len(days))])
        if derivative == 2:
            return np.zeros((len(days), 2))
        raise ValueError("derivative must be 0, 1, or 2.")
