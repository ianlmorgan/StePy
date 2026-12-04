"""Step-detection functions for single-molecule trajectories.

Detection is independent of fitting and plotting. The high-level
:func:`detect_steps` dispatcher returns a :class:`DetectionResult` containing
both diagnostic arrays and candidate regions for later fitting.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import ttest_ind

from .utils import contiguous_true_regions


@dataclass(frozen=True)
class DetectionResult:
    """Outputs from applying a step detector to one trace.

    Attributes
    ----------
    score : numpy.ndarray
        Detector score at each sample. For the t-test detector this is the
        t-statistic.
    pvalue : numpy.ndarray or None
        Detector p-value at each sample, when defined by the method.
    differences : numpy.ndarray or None
        Forward-window mean minus backward-window mean, when defined by the
        method.
    metric : numpy.ndarray
        Method-specific metric used to select or display candidate changes.
    threshold : float or None
        Detection threshold, when the method uses one.
    regions : numpy.ndarray
        Candidate half-open index ranges with shape ``(n_regions, 2)``.
    method : str
        Short name identifying the detection algorithm.
    metric_label : str
        Human-readable label suitable for plotting ``metric``.
    changepoints : numpy.ndarray
        Representative candidate indexes. For the t-test detector these are
        the metric maxima within the selected regions.
    diagnostics : mapping
        Additional method-specific diagnostic values. Existing t-test fields
        remain directly accessible for backward compatibility.
    """

    score: np.ndarray
    pvalue: np.ndarray | None
    differences: np.ndarray | None
    metric: np.ndarray
    threshold: float | None
    regions: np.ndarray
    method: str = "ttest"
    metric_label: str = "Detection metric"
    changepoints: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=int)
    )
    diagnostics: Mapping[str, object] = field(default_factory=dict)


def detect_steps(
    trace,
    method="ttest",
    window_length=100,
    threshold=None,
    min_jump=-np.inf,
    **kwargs,
):
    """Detect candidate signal changes with the requested method.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal trajectory.
    method : {"ttest"}, optional
        Detection algorithm. This dispatcher is the extension point for future
        changepoint methods.
    window_length : int, optional
        Number of samples in each rolling comparison window.
    threshold : float, optional
        Threshold for the smoothed detection metric. When omitted, it is
        estimated with :func:`otsu_threshold`.
    min_jump : float, optional
        Minimum positive rolling mean difference required within a candidate
        region.
    **kwargs
        Additional keyword arguments passed to the selected detector.

    Returns
    -------
    DetectionResult
        Diagnostic arrays, selected threshold, and candidate regions.
    """
    if method == "ttest":
        return detect_ttest_steps(
            trace,
            window_length=window_length,
            threshold=threshold,
            min_jump=min_jump,
            **kwargs,
        )
    raise ValueError(f"Unsupported detection method: {method!r}")


def detect_ttest_steps(
    trace,
    window_length=100,
    threshold=None,
    min_jump=-np.inf,
    smooth_sigma=10,
    **kwargs,
):
    """Detect steps from a rolling two-sample t-test.

    The p-values are converted to a negative log10 metric and smoothed before
    region selection. Broad significant regions are split at valleys in that
    metric so neighboring transitions can be fitted separately.
    """
    smooth_sigma = _positive_scalar(smooth_sigma, "smooth_sigma")
    min_jump = _non_nan_scalar(min_jump, "min_jump")
    if threshold is not None:
        threshold = _non_nan_scalar(threshold, "threshold")

    score, pvalue, differences = rolling_ttest(
        trace, window_length=window_length, **kwargs
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        metric = -np.log10(pvalue)
    metric = gaussian_filter1d(metric, smooth_sigma)

    if threshold is None:
        threshold = otsu_threshold(metric)
    regions = select_ttest_regions(
        metric,
        differences,
        window_length=window_length,
        threshold=threshold,
        min_jump=min_jump,
    )
    changepoints = _region_changepoints(metric, regions)
    return DetectionResult(
        score=score,
        pvalue=pvalue,
        differences=differences,
        metric=metric,
        threshold=threshold,
        regions=regions,
        method="ttest",
        metric_label=r"Smoothed $-\log_{10}(p)$",
        changepoints=changepoints,
        diagnostics={
            "t_statistic": score,
            "pvalue": pvalue,
            "mean_difference": differences,
        },
    )


def select_ttest_regions(
    metric,
    differences,
    window_length,
    threshold,
    min_jump=-np.inf,
):
    """Convert a rolling t-test metric into candidate fit regions.

    Parameters
    ----------
    metric : array_like
        Smoothed negative log10 p-values.
    differences : array_like
        Forward-window minus backward-window means.
    window_length : int
        Rolling t-test window length used to reject very short regions.
    threshold : float
        Required detection-metric threshold.
    min_jump : float, optional
        Required positive mean difference.

    Returns
    -------
    numpy.ndarray
        Non-overlapping half-open index ranges with shape ``(n_regions, 2)``.
    """
    metric = np.asarray(metric)
    differences = np.asarray(differences)
    if metric.ndim != 1 or differences.ndim != 1:
        raise ValueError("metric and differences must be one-dimensional")
    if metric.size != differences.size:
        raise ValueError("metric and differences must have the same length")
    _validate_window_length(window_length, metric.size)
    threshold = _non_nan_scalar(threshold, "threshold")
    min_jump = _non_nan_scalar(min_jump, "min_jump")

    broad_regions = contiguous_true_regions(metric > 1)
    selected = []
    for start, stop in broad_regions:
        region_length = stop - start
        region_slice = slice(start, stop)
        if region_length < window_length / 2:
            continue
        if (metric[region_slice] > threshold).sum() <= 5:
            continue
        if (differences[region_slice] > min_jump).sum() <= 5:
            continue

        # Local minima divide a broad significant region into separate steps.
        valleys, _ = find_peaks(
            -metric[region_slice],
            prominence=threshold,
        )
        boundaries = np.concatenate(([0], valleys, [region_length])) + start
        selected.extend(
            (boundaries[i], boundaries[i + 1])
            for i in range(boundaries.size - 1)
        )
    return np.asarray(selected, dtype=int).reshape(-1, 2)


def rolling_ttest(trace, window_length=100, **kwargs):
    """Calculate a rolling two-sample t-test along a trajectory.

    At each point, the function compares adjacent windows before and after the
    point. The trace is reflected at both ends so the returned arrays have the
    same length as the input trace.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal trajectory.
    window_length : int, optional
        Number of samples in each comparison window.
    **kwargs
        Additional keyword arguments passed to :func:`scipy.stats.ttest_ind`.

    Returns
    -------
    tscore, pvalue, differences : tuple of numpy.ndarray
        T-statistics, two-sided p-values, and forward-minus-backward window
        means for every sample.
    """
    trace = _validate_detection_trace(trace)
    window_length = _validate_window_length(window_length, trace.size)
    padded = np.pad(trace, window_length, "reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, window_length
    )[:-1]
    forward = windows[window_length:].T
    backward = windows[:-window_length].T
    differences = np.mean(forward, axis=0) - np.mean(backward, axis=0)
    tscore, pvalue = ttest_ind(forward, backward, **kwargs)
    return tscore, pvalue, differences


def _validate_detection_trace(trace):
    """Return a finite, one-dimensional floating-point signal."""
    try:
        trace = np.asarray(trace, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("trace must contain numeric values") from None
    if trace.ndim != 1:
        raise ValueError("trace must be one-dimensional")
    if trace.size < 3:
        raise ValueError("trace must contain at least three samples")
    if not np.all(np.isfinite(trace)):
        raise ValueError("trace must contain only finite values")
    return trace


def _validate_window_length(window_length, sample_count):
    """Validate a rolling window against the available number of samples."""
    if isinstance(window_length, (bool, np.bool_)) or not isinstance(
        window_length, (int, np.integer)
    ):
        raise ValueError("window_length must be an integer")
    window_length = int(window_length)
    if window_length < 2:
        raise ValueError("window_length must be at least 2")
    if window_length >= sample_count:
        raise ValueError("window_length must be smaller than the trace length")
    return window_length


def _non_nan_scalar(value, name):
    """Return a numeric scalar while allowing infinite bounds."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a numeric scalar") from None
    if np.isnan(value):
        raise ValueError(f"{name} must not be NaN")
    return value


def _positive_scalar(value, name):
    """Return a finite positive numeric scalar."""
    value = _non_nan_scalar(value, name)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _region_changepoints(metric, regions):
    """Choose the strongest metric index within each selected region."""
    changepoints = []
    for start, stop in regions:
        local_metric = metric[start:stop]
        if np.isfinite(local_metric).any():
            changepoint = start + int(np.nanargmax(local_metric))
        else:
            changepoint = start + (stop - start) // 2
        changepoints.append(changepoint)
    return np.asarray(changepoints, dtype=int)


def otsu_threshold(arr):
    """Estimate a threshold by maximizing between-class variance.

    Candidate thresholds come from unique values in ``arr``. The first four
    and final unique values are excluded to preserve the historical detector's
    behavior. Zero is returned when no candidate can be evaluated.
    """
    final_threshold = 0
    final_value = 0
    for candidate in sorted(np.unique(arr)[4:-1]):
        upper = arr > candidate
        lower_weight = len(arr[~upper])
        upper_weight = len(arr[upper])
        lower_mean = np.nanmean(arr[~upper])
        upper_mean = np.nanmean(arr[upper])
        value = lower_weight * upper_weight * (lower_mean - upper_mean) ** 2
        if value > final_value:
            final_threshold = candidate
            final_value = value
    return final_threshold
