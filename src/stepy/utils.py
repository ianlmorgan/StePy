"""Small validation helpers shared by StePy modules."""

import numpy as np


def validate_trajectory(time, trace):
    """Validate and return one-dimensional trajectory arrays.

    Parameters
    ----------
    time, trace : array_like
        Coordinate and signal arrays. They must both be one-dimensional and
        contain the same number of samples.

    Returns
    -------
    time, trace : tuple of numpy.ndarray
        NumPy views or copies of the supplied arrays.

    Raises
    ------
    ValueError
        If either input is not one-dimensional or their lengths differ.

    Notes
    -----
    Finite-value validation is deliberately left to individual algorithms.
    Detection currently requires the full trace, while fitting can omit paired
    non-finite samples from an otherwise usable region.
    """
    time = np.asarray(time)
    trace = np.asarray(trace)
    if time.ndim != 1 or trace.ndim != 1:
        raise ValueError("time and trace must be one-dimensional")
    if time.size != trace.size:
        raise ValueError("time and trace must have the same length")
    return time, trace


def finite_pairs(x, y):
    """Return coordinates and values where both arrays are finite.

    Parameters
    ----------
    x, y : array_like
        One-dimensional arrays with matching lengths.

    Returns
    -------
    finite_x, finite_y : tuple of numpy.ndarray
        Paired finite samples, preserving their original order.
    mask : numpy.ndarray
        Boolean mask selecting the returned samples from the inputs.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be one-dimensional arrays of equal length")
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask], mask


def contiguous_true_regions(condition):
    """Return half-open index ranges for contiguous true values.

    Parameters
    ----------
    condition : array_like of bool
        One-dimensional mask.

    Returns
    -------
    numpy.ndarray
        Integer array with shape ``(n_regions, 2)``. Each row is a half-open
        ``[start, stop)`` range suitable for constructing a Python slice.
    """
    condition = np.asarray(condition, dtype=bool)
    if condition.ndim != 1:
        raise ValueError("condition must be one-dimensional")
    if condition.size == 0:
        return np.empty((0, 2), dtype=int)

    changes = np.diff(condition.astype(np.int8))
    starts = np.flatnonzero(changes == 1) + 1
    stops = np.flatnonzero(changes == -1) + 1
    if condition[0]:
        starts = np.insert(starts, 0, 0)
    if condition[-1]:
        stops = np.append(stops, condition.size)
    return np.column_stack((starts, stops)).astype(int, copy=False)
