"""
Implied volatility surface: a grid of vols by moneyness (strike / spot) and expiry.

Interpolation:
  - Across strikes:   linear in vol
  - Across expiries:  linear in total variance, w = vol^2 * T
  - Outside the grid: flat (the nearest edge vol is used)

Total variance is used across expiries because variance adds up over time: vol
itself does not, so a straight line in vol has no such meaning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class VolSurface:
    """
    spot      : share price the moneyness grid refers to
    expiries  : years, increasing
    moneyness : strike / spot, increasing (1.0 = at the money)
    vols      : decimals, one row per expiry and one column per moneyness
    """

    spot: float
    expiries: np.ndarray
    moneyness: np.ndarray
    vols: np.ndarray

    def __post_init__(self) -> None:
        # frozen=True blocks normal assignment, so convert the inputs this way
        for name in ("expiries", "moneyness", "vols"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))

        if self.vols.shape != (len(self.expiries), len(self.moneyness)):
            raise ValueError("vols needs one row per expiry and one column per moneyness")
        for name in ("expiries", "moneyness"):
            grid = getattr(self, name)
            if not (np.all(grid > 0) and np.all(np.diff(grid) > 0)):
                raise ValueError(f"{name} must be positive and strictly increasing")
        if not (np.all(np.isfinite(self.vols)) and np.all(self.vols > 0)):
            raise ValueError("every vol must be a positive number")
        if self.spot <= 0:
            raise ValueError("spot must be positive")

    def vol(self, strike: float, T: float) -> float:
        """Implied vol for a strike (in dollars) and an expiry (in years)."""
        if strike <= 0 or T <= 0:
            raise ValueError("strike and T must be positive")
        m = strike / self.spot

        # Across strikes, on every expiry row (np.interp is flat outside the grid)
        by_expiry = np.array([np.interp(m, self.moneyness, row) for row in self.vols])

        # Across expiries: flat vol outside the grid, linear in total variance inside
        if T <= self.expiries[0]:
            return float(by_expiry[0])
        if T >= self.expiries[-1]:
            return float(by_expiry[-1])
        total_variance = np.interp(T, self.expiries, by_expiry**2 * self.expiries)
        return math.sqrt(total_variance / T)

    @classmethod
    def from_csv(cls, path: str | Path, spot: float) -> VolSurface:
        """
        Load a surface from a CSV file.

        First row:  expiry,0.70,0.80,...   (moneyness as decimals)
        Then:       expiry in years, followed by one vol per moneyness
        Vols may be in percent or decimals. Lines starting with # are comments.
        """
        lines = [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines()]
        rows = [[cell.strip() for cell in line.split(",")]
                for line in lines if line and not line.startswith("#")]
        if len(rows) < 2 or rows[0][0].lower() != "expiry":
            raise ValueError(f"{path}: the first row must be 'expiry,<moneyness>,...', followed by vols")
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(f"{path}: every row must have the same number of columns")

        moneyness = np.array([float(x) for x in rows[0][1:]])
        body = np.array([[float(x) for x in row] for row in rows[1:]])
        expiries, vols = body[:, 0], body[:, 1:]

        if np.any(moneyness > 10):
            raise ValueError(f"{path}: moneyness must be in decimals (0.70, not 70)")
        # A real equity vol is far above 3% and far below 300%, so 3 separates the two units
        if np.all(vols >= 3):
            vols = vols / 100.0
        elif np.any(vols >= 3):
            raise ValueError(f"{path}: vols mix percent and decimals")
        return cls(spot=spot, expiries=expiries, moneyness=moneyness, vols=vols)
