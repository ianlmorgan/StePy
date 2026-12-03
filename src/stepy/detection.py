"""Step-detection functions for single-molecule trajectories.

This module contains detection and thresholding routines that do not depend on
the fitting or plotting layers of :mod:`stepy`.
"""

import numpy as np
from scipy.stats import ttest_ind


def rolling_ttest(trace, window_length=100, **kwargs):
    """Calculate a rolling two-sample t-test along a trajectory.

    At each point, the function compares adjacent windows before and after the
    point. The trace is reflected at both ends so that the returned arrays have
    the same length as the input trace.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal trajectory.
    window_length : int, optional
        Number of samples in each comparison window. The default is 100.
    **kwargs
        Additional keyword arguments passed to :func:`scipy.stats.ttest_ind`.

    Returns
    -------
    tscore : numpy.ndarray
        T-statistic at each point in the trajectory.
    pvalue : numpy.ndarray
        Two-sided p-value at each point in the trajectory.
    differences : numpy.ndarray
        Difference between the means of the forward and backward windows.
    """
    # Adds reflected values on either side of trace to avoid edge effects
    a = np.pad(trace, window_length, "reflect")
    # Creates a sliding window view
    a = np.lib.stride_tricks.sliding_window_view(a, window_length)[:-1]
    mean1 = np.mean(a[window_length:].T, axis=0)
    mean2 = np.mean(a[:-window_length].T, axis=0)
    diffs = mean1 - mean2
    tscore, pvalue = ttest_ind(
        a[window_length:].T,  # all windows before point
        a[:-window_length].T,  # all windows after point
        **kwargs,
    )
    return tscore, pvalue, diffs


def otsu_threshold(arr):
    """Estimate a threshold using between-class variance maximization.

    Candidate thresholds are drawn from the unique values in ``arr``. The
    threshold that maximizes the weighted separation between values below and
    above it is returned. The first four and final unique values are excluded,
    preserving the behavior of the original implementation.

    Parameters
    ----------
    arr : array_like
        Values to divide into lower and upper classes.

    Returns
    -------
    float
        Selected threshold. Returns ``0`` when there are too few unique values
        to evaluate a candidate threshold.
    """
    final_threshold = 0
    final_value = 0
    for t in sorted(np.unique(arr)[4:-1]):
        msk = arr > t
        Wb = len(arr[~msk])
        Wf = len(arr[msk])

        mub = np.nanmean(arr[~msk])
        muf = np.nanmean(arr[msk])

        value = Wb * Wf * (mub - muf) ** 2
        if value > final_value:
            final_threshold = t
            final_value = value
    return final_threshold
