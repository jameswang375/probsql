import numpy as np
from dataclasses import dataclass
from numpy.typing import ArrayLike, NDArray

from probsql.result import Error, ErrorKind, Ok, Result

# Levels closer than this are treated as equal. It absorbs float noise like
# (1 - 0.9) / 2 == 0.04999999999999999.
_TOL = 1e-9


def _check_grid(grid: ArrayLike, levels: ArrayLike) -> Result[tuple[NDArray, NDArray]]:
    grid = np.asarray(grid, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if grid.ndim != 2 or grid.shape[1] != len(levels):
        return Error(
            ErrorKind.INVALID,
            f"Grid must have shape (n_rows, {len(levels)}), got {grid.shape}."
        )
    return Ok((grid, levels))


def quantile_at(grid: ArrayLike, levels: ArrayLike, p: float) -> Result[NDArray]:
    """For every row, return the value at the given quantile.

    Levels on the grid return that column exactly; levels between two grid
    points are linearly interpolated. Levels outside the given range
    return Error, because the grid has no information there.
    """
    checked = _check_grid(grid, levels)
    if isinstance(checked, Error):
        return checked
    grid, levels = checked.value
    if not np.isfinite(p):
        return Error(ErrorKind.INVALID, "Level must be a finite number.")
    lo, hi = levels[0], levels[-1]
    if p < lo - _TOL or p > hi + _TOL:
        return Error(ErrorKind.INVALID, f"level {p} is outside the supported range [{lo}, {hi}]")
    p = min(max(float(p), lo), hi)  # snap float noise at the edges

    j = int(np.searchsorted(levels, p))  # first index with levels[j] >= p
    if abs(levels[j] - p) <= _TOL:
        return Ok(grid[:, j])
    if j > 0 and abs(levels[j - 1] - p) <= _TOL:
        return Ok(grid[:, j - 1])
    # Linear interpolation between levels[j - 1] and levels[j].
    weight = (p - levels[j - 1]) / (levels[j] - levels[j - 1])
    return Ok(grid[:, j - 1] * (1 - weight) + grid[:, j] * weight)


def interval_levels(level: float) -> Result[tuple[float, float]]:
    """Central interval of the given coverage -> (lower level, upper level)."""
    if not (0 < level < 1):
        return Error(ErrorKind.INVALID, "Interval level must be strictly between 0 and 1.")
    tail = (1 - level) / 2
    return Ok((tail, 1 - tail))


def predict(grid: ArrayLike, levels: ArrayLike) -> Result[NDArray]:
    """Point prediction: the median."""
    return quantile_at(grid, levels, 0.5)


def low(grid: ArrayLike, levels: ArrayLike, level: float) -> Result[NDArray]:
    """Lower end of the central interval with the given coverage."""
    bounds = interval_levels(level)
    if isinstance(bounds, Error):
        return bounds
    return quantile_at(grid, levels, bounds.value[0])


def high(grid: ArrayLike, levels: ArrayLike, level: float) -> Result[NDArray]:
    """Upper end of the central interval with the given coverage."""
    bounds = interval_levels(level)
    if isinstance(bounds, Error):
        return bounds
    return quantile_at(grid, levels, bounds.value[1])


def prob_exceeds(grid: ArrayLike, levels: ArrayLike, threshold: float) -> Result[NDArray]:
    """For each row, return the chance that the value is above the threshold.

    The result has one number per row.

    The grid only covers chances from 0.01 to 0.99, so the answer is never below
    0.01 or above 0.99. If the threshold is far outside what the model expects
    for a row, the real chance could be even smaller or larger than that, so
    treat 0.01 and 0.99 as limits, not exact values.
    """

    checked = _check_grid(grid, levels)
    if isinstance(checked, Error):
        return checked
    grid, levels = checked.value
    if not np.isfinite(threshold):
        return Error(ErrorKind.INVALID, "Threshold must be a finite number")
    n, k = grid.shape
    idx = (grid < threshold).sum(axis=1)  # how many prices in each row are below the threshold
    cdf = np.empty(n)
    cdf[idx == 0] = levels[0] # below every price: clamp to the first level
    cdf[idx == k] = levels[-1] # above every price: clamp to the last level

    mid = (idx > 0) & (idx < k) # Rows where the threshold is between two grid points
    rows = np.nonzero(mid)[0]
    i = idx[mid]
    x0, x1 = grid[rows, i - 1], grid[rows, i] # price just below, price just above
    y0, y1 = levels[i - 1], levels[i] # level just below, level just above
    weight = (threshold - x0)/ (x1 - x0) # linear interpolation weight
    cdf[mid] = y0 * (1 - weight) + y1 * weight

    return Ok(1.0 - cdf)

@dataclass(frozen=True)
class Construct:
    name: str  # SQL name, uppercase
    n_args: int # number of arguments in the SQL call



REGISTRY = {
    "PSQL_PREDICT": Construct("PSQL_PREDICT", 1),   # PSQL_PREDICT(col)
    "PSQL_LOW": Construct("PSQL_LOW", 2),           # PSQL_LOW(col, level)
    "PSQL_HIGH": Construct("PSQL_HIGH", 2),         # PSQL_HIGH(col, level)
    "PSQL_PROBABILITY": Construct("PSQL_PROBABILITY", 1),   # PSQL_PROBABILITY(col > number)
}

