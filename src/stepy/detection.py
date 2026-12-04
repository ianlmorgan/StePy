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
        Signed detector score at each sample. Effect detectors report a
        standardized location difference; the t-test reports its statistic.
    pvalue : numpy.ndarray or None
        Detector p-value at each sample, when defined by the method.
    differences : numpy.ndarray or None
        Unstandardized forward-window minus backward-window location
        difference, when defined by the method.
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
        Representative candidate indexes chosen as the metric maxima within
        the selected regions.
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
    method: str = "mean_effect"
    metric_label: str = "Detection metric"
    changepoints: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    diagnostics: Mapping[str, object] = field(default_factory=dict)


def detect_steps(
    trace,
    method="mean_effect",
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
    method : {"mean_effect", "median_effect", "ttest"}, optional
        Detection algorithm. ``"mean_effect"`` uses Cohen's d and is the
        default. ``"median_effect"`` is a robust median/MAD alternative.
    window_length : int, optional
        Number of samples in each rolling comparison window.
    threshold : float or {"otsu"}, optional
        Threshold for the detection metric. Effect detectors default to one
        local noise unit, and the t-test defaults to ``5.0`` on its
        :math:`-\\log_{10}(p)` scale. Pass ``"otsu"`` with any detector to use
        an adaptive estimate bounded below by ``otsu_min_threshold``.
    min_jump : float, optional
        Minimum signed rolling location difference required within a candidate
        region.
    **kwargs
        Additional keyword arguments passed to the selected detector.

    Returns
    -------
    DetectionResult
        Diagnostic arrays, selected threshold, and candidate regions.
    """
    if method == "mean_effect":
        return detect_mean_effect_steps(
            trace,
            window_length=window_length,
            threshold=threshold,
            min_jump=min_jump,
            **kwargs,
        )
    if method == "median_effect":
        return detect_median_effect_steps(
            trace,
            window_length=window_length,
            threshold=threshold,
            min_jump=min_jump,
            **kwargs,
        )
    if method == "ttest":
        return detect_ttest_steps(
            trace,
            window_length=window_length,
            threshold=threshold,
            min_jump=min_jump,
            **kwargs,
        )
    raise ValueError(f"Unsupported detection method: {method!r}")


def detect_mean_effect_steps(
    trace,
    window_length=100,
    threshold=None,
    min_jump=-np.inf,
    support_threshold=None,
    noise_floor=None,
    smooth_sigma=0.0,
    min_samples=6,
    split_regions=True,
    valley_prominence=None,
    otsu_min_threshold=1.0,
):
    """Detect changes using a rolling standardized mean difference.

    Adjacent windows are compared with Cohen's d: their signed mean
    difference divided by their pooled standard deviation. Candidate strength
    is therefore expressed in local noise units rather than as a p-value.

    Parameters
    ----------
    trace : array_like
        One-dimensional signal trajectory.
    window_length : int, optional
        Samples in each adjacent comparison window.
    threshold : float or {"otsu"}, optional
        Required absolute effect score. Defaults to ``1.0``. Pass ``"otsu"``
        to estimate a per-trace threshold bounded below by
        ``otsu_min_threshold``.
    min_jump : float, optional
        Required signed mean difference within a candidate region.
    support_threshold : float, optional
        Lower effect score used to define the full candidate extent. Defaults
        to ``min(0.5, threshold)``.
    noise_floor : float, optional
        Lower bound for the pooled standard deviation in signal units.
    smooth_sigma : float, optional
        Gaussian smoothing width applied to the absolute effect score.
        Smoothing is disabled by default; provide a positive value to enable
        it.
    min_samples : int, optional
        Samples that must exceed both ``threshold`` and ``min_jump``.
    split_regions : bool, optional
        Split qualified broad regions at valleys in the detection metric.
        Enabled by default; set to ``False`` to retain broad merged regions.
    valley_prominence : float, optional
        Required valley prominence when splitting. Defaults to ``threshold``.
    otsu_min_threshold : float, optional
        Evidence floor for guarded Otsu thresholding. Defaults to ``1.0``;
        use ``None`` only to request unguarded Otsu.

    Returns
    -------
    DetectionResult
        Effect scores, candidate regions, and mean/scale diagnostics.
    """
    score, differences, scale = rolling_mean_effect(
        trace,
        window_length=window_length,
        noise_floor=noise_floor,
    )
    return _effect_detection_result(
        score=score,
        differences=differences,
        scale=scale,
        window_length=window_length,
        threshold=threshold,
        min_jump=min_jump,
        support_threshold=support_threshold,
        noise_floor=noise_floor,
        smooth_sigma=smooth_sigma,
        min_samples=min_samples,
        split_regions=split_regions,
        valley_prominence=valley_prominence,
        otsu_min_threshold=otsu_min_threshold,
        method="mean_effect",
        metric_label=r"Mean effect, $|d|$",
        difference_name="mean_difference",
        scale_name="pooled_standard_deviation",
    )


def detect_median_effect_steps(
    trace,
    window_length=100,
    threshold=None,
    min_jump=-np.inf,
    support_threshold=None,
    noise_floor=None,
    smooth_sigma=0.0,
    min_samples=6,
    split_regions=True,
    valley_prominence=None,
    otsu_min_threshold=1.0,
):
    """Detect changes using a rolling median/MAD effect score.

    The signed difference between adjacent window medians is divided by a
    pooled, normally scaled median absolute deviation. This reduces the
    influence of isolated extreme measurements compared with mean/SD scoring.
    The result is an effect score, not a formal hypothesis test.

    Parameters are equivalent to :func:`detect_mean_effect_steps`, except
    ``noise_floor`` bounds the pooled scaled MAD.
    """
    score, differences, scale = rolling_median_effect(
        trace,
        window_length=window_length,
        noise_floor=noise_floor,
    )
    return _effect_detection_result(
        score=score,
        differences=differences,
        scale=scale,
        window_length=window_length,
        threshold=threshold,
        min_jump=min_jump,
        support_threshold=support_threshold,
        noise_floor=noise_floor,
        smooth_sigma=smooth_sigma,
        min_samples=min_samples,
        split_regions=split_regions,
        valley_prominence=valley_prominence,
        otsu_min_threshold=otsu_min_threshold,
        method="median_effect",
        metric_label="Median/MAD effect",
        difference_name="median_difference",
        scale_name="pooled_scaled_mad",
    )


def rolling_mean_effect(trace, window_length=100, noise_floor=None):
    """Calculate rolling signed Cohen's d for adjacent signal windows.

    Returns
    -------
    score, differences, scale : tuple of numpy.ndarray
        Signed standardized mean differences, unscaled mean differences, and
        pooled standard deviations at every sample.
    """
    trace, forward, backward = _rolling_adjacent_windows(trace, window_length)
    forward_mean = np.mean(forward, axis=0)
    backward_mean = np.mean(backward, axis=0)
    differences = forward_mean - backward_mean

    forward_variance = np.var(forward, axis=0, ddof=1)
    backward_variance = np.var(backward, axis=0, ddof=1)
    scale = np.sqrt((forward_variance + backward_variance) / 2)
    score = _standardize_effect(differences, scale, trace, noise_floor)
    return score, differences, scale


def rolling_median_effect(trace, window_length=100, noise_floor=None):
    """Calculate a rolling signed median/MAD effect score.

    Each MAD is multiplied by ``1.4826`` so that it estimates standard
    deviation for normally distributed noise. The returned scale is the root
    mean square of the forward and backward scaled MAD values.

    Returns
    -------
    score, differences, scale : tuple of numpy.ndarray
        Signed standardized median differences, unscaled median differences,
        and pooled scaled MAD values at every sample.
    """
    trace, forward, backward = _rolling_adjacent_windows(trace, window_length)
    forward_median = np.median(forward, axis=0)
    backward_median = np.median(backward, axis=0)
    differences = forward_median - backward_median

    forward_mad = 1.4826 * np.median(
        np.abs(forward - forward_median),
        axis=0,
    )
    backward_mad = 1.4826 * np.median(
        np.abs(backward - backward_median),
        axis=0,
    )
    scale = np.sqrt((forward_mad**2 + backward_mad**2) / 2)
    score = _standardize_effect(differences, scale, trace, noise_floor)
    return score, differences, scale


def select_effect_regions(
    metric,
    differences,
    window_length,
    threshold=1.0,
    support_threshold=0.5,
    min_jump=-np.inf,
    min_samples=6,
    split_regions=True,
    valley_prominence=None,
):
    """Select broad candidate regions from a standardized effect metric.

    ``support_threshold`` defines candidate boundaries, while ``threshold``
    determines whether a candidate contains a sustained effect. Separating
    these roles keeps a stronger qualification threshold from fragmenting one
    broad transition into several narrow regions. Optional valley splitting is
    applied only after a broad region passes the qualification checks.
    """
    metric = np.asarray(metric)
    differences = np.asarray(differences)
    if metric.ndim != 1 or differences.ndim != 1:
        raise ValueError("metric and differences must be one-dimensional")
    if metric.size != differences.size:
        raise ValueError("metric and differences must have the same length")
    window_length = _validate_window_length(window_length, metric.size)
    threshold = _nonnegative_scalar(threshold, "threshold")
    support_threshold = _nonnegative_scalar(
        support_threshold,
        "support_threshold",
    )
    if support_threshold > threshold:
        raise ValueError("support_threshold must not exceed threshold")
    min_jump = _non_nan_scalar(min_jump, "min_jump")
    min_samples = _positive_integer(min_samples, "min_samples")
    split_regions = _boolean_scalar(split_regions, "split_regions")
    if valley_prominence is None:
        valley_prominence = threshold
    valley_prominence = _nonnegative_scalar(
        valley_prominence,
        "valley_prominence",
    )

    minimum_region_length = max(
        min_samples,
        int(np.ceil(window_length / 2)),
    )
    selected = []
    for start, stop in contiguous_true_regions(metric > support_threshold):
        if stop - start < minimum_region_length:
            continue
        region_slice = slice(start, stop)
        strong_effect = metric[region_slice] > threshold
        if strong_effect.sum() < min_samples:
            continue
        jump_allowed = differences[region_slice] > min_jump
        if (strong_effect & jump_allowed).sum() < min_samples:
            continue
        selected.append((start, stop))
    regions = np.asarray(selected, dtype=int).reshape(-1, 2)
    if not split_regions:
        return regions
    return _split_regions_at_valleys(metric, regions, valley_prominence)


def detect_ttest_steps(
    trace,
    window_length=100,
    threshold=5.0,
    min_jump=-np.inf,
    smooth_sigma=0.0,
    split_regions=True,
    valley_prominence=None,
    otsu_min_threshold=5.0,
    **kwargs,
):
    """Detect steps from a rolling two-sample t-test.

    The p-values are converted to a negative log10 metric before region
    selection. Optional Gaussian smoothing can be requested with
    ``smooth_sigma``. The default threshold is a fixed ``5.0``. Pass
    ``threshold="otsu"`` to estimate a separate threshold for each trace and
    bound it below by ``otsu_min_threshold`` so a noise-only metric is not
    automatically forced into event and non-event classes. With Otsu selected,
    set ``otsu_min_threshold=None`` to recover unguarded thresholding.
    """
    smooth_sigma = _nonnegative_scalar(
        smooth_sigma,
        "smooth_sigma",
        finite=True,
    )
    min_jump = _non_nan_scalar(min_jump, "min_jump")
    if otsu_min_threshold is not None:
        otsu_min_threshold = _nonnegative_scalar(
            otsu_min_threshold,
            "otsu_min_threshold",
            finite=True,
        )
    use_otsu = isinstance(threshold, str)
    if use_otsu and threshold != "otsu":
        raise ValueError("threshold must be numeric, None, or 'otsu'")
    if threshold is None:
        threshold = 5.0
    elif not use_otsu:
        threshold = _non_nan_scalar(threshold, "threshold")

    score, pvalue, differences = rolling_ttest(
        trace, window_length=window_length, **kwargs
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        metric = -np.log10(pvalue)
    if smooth_sigma > 0:
        metric = gaussian_filter1d(metric, smooth_sigma)

    raw_otsu_threshold = None
    if use_otsu:
        raw_otsu_threshold = float(otsu_threshold(metric))
        threshold = raw_otsu_threshold
        if otsu_min_threshold is not None:
            threshold = max(threshold, otsu_min_threshold)
    regions = select_ttest_regions(
        metric,
        differences,
        window_length=window_length,
        threshold=threshold,
        min_jump=min_jump,
        split_regions=split_regions,
        valley_prominence=valley_prominence,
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
        metric_label=(
            r"Smoothed $-\log_{10}(p)$" if smooth_sigma > 0 else r"$-\log_{10}(p)$"
        ),
        changepoints=changepoints,
        diagnostics={
            "t_statistic": score,
            "pvalue": pvalue,
            "mean_difference": differences,
            "smooth_sigma": smooth_sigma,
            "otsu_threshold": raw_otsu_threshold,
            "otsu_min_threshold": otsu_min_threshold,
            "split_regions": split_regions,
            "valley_prominence": (
                threshold if valley_prominence is None else valley_prominence
            ),
        },
    )


def select_ttest_regions(
    metric,
    differences,
    window_length,
    threshold,
    min_jump=-np.inf,
    split_regions=True,
    valley_prominence=None,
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
    split_regions : bool, optional
        Split qualified broad regions at valleys in the detection metric.
    valley_prominence : float, optional
        Required valley prominence when splitting. Defaults to ``threshold``.
        Positive infinity disables splitting while preserving qualified broad
        regions.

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
    split_regions = _boolean_scalar(split_regions, "split_regions")
    if valley_prominence is None:
        valley_prominence = threshold
    valley_prominence = _nonnegative_scalar(
        valley_prominence,
        "valley_prominence",
    )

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

        selected.append((start, stop))

    regions = np.asarray(selected, dtype=int).reshape(-1, 2)
    if not split_regions:
        return regions
    return _split_regions_at_valleys(metric, regions, valley_prominence)


def _split_regions_at_valleys(metric, regions, prominence):
    """Split qualified regions at local minima of sufficient prominence."""
    split_regions = []
    for start, stop in regions:
        region_slice = slice(start, stop)
        valleys, _ = find_peaks(
            -metric[region_slice],
            prominence=prominence,
        )
        boundaries = np.concatenate(([0], valleys, [stop - start])) + start
        split_regions.extend(
            (boundaries[index], boundaries[index + 1])
            for index in range(boundaries.size - 1)
        )
    return np.asarray(split_regions, dtype=int).reshape(-1, 2)


def _effect_detection_result(
    *,
    score,
    differences,
    scale,
    window_length,
    threshold,
    min_jump,
    support_threshold,
    noise_floor,
    smooth_sigma,
    min_samples,
    split_regions,
    valley_prominence,
    otsu_min_threshold,
    method,
    metric_label,
    difference_name,
    scale_name,
):
    """Build a :class:`DetectionResult` for either effect detector."""
    min_jump = _non_nan_scalar(min_jump, "min_jump")
    smooth_sigma = _nonnegative_scalar(
        smooth_sigma,
        "smooth_sigma",
        finite=True,
    )
    min_samples = _positive_integer(min_samples, "min_samples")

    metric = np.abs(score)
    if smooth_sigma > 0:
        metric = gaussian_filter1d(metric, smooth_sigma)

    threshold, raw_otsu_threshold = _resolve_effect_threshold(
        metric,
        threshold,
        otsu_min_threshold,
    )
    if support_threshold is None:
        support_threshold = min(0.5, threshold)
    support_threshold = _nonnegative_scalar(
        support_threshold,
        "support_threshold",
    )
    regions = select_effect_regions(
        metric,
        differences,
        window_length=window_length,
        threshold=threshold,
        support_threshold=support_threshold,
        min_jump=min_jump,
        min_samples=min_samples,
        split_regions=split_regions,
        valley_prominence=valley_prominence,
    )
    changepoints = _region_changepoints(metric, regions)
    return DetectionResult(
        score=score,
        pvalue=None,
        differences=differences,
        metric=metric,
        threshold=threshold,
        regions=regions,
        method=method,
        metric_label=metric_label,
        changepoints=changepoints,
        diagnostics={
            "effect_score": score,
            difference_name: differences,
            scale_name: scale,
            "support_threshold": support_threshold,
            "noise_floor": noise_floor,
            "smooth_sigma": smooth_sigma,
            "otsu_threshold": raw_otsu_threshold,
            "otsu_min_threshold": otsu_min_threshold,
            "split_regions": split_regions,
            "valley_prominence": (
                threshold if valley_prominence is None else valley_prominence
            ),
        },
    )


def _resolve_effect_threshold(metric, threshold, otsu_min_threshold):
    """Resolve a fixed or guarded-Otsu effect-score threshold."""
    if otsu_min_threshold is not None:
        otsu_min_threshold = _nonnegative_scalar(
            otsu_min_threshold,
            "otsu_min_threshold",
            finite=True,
        )

    use_otsu = isinstance(threshold, str)
    if use_otsu and threshold != "otsu":
        raise ValueError("threshold must be numeric, None, or 'otsu'")
    if not use_otsu:
        if threshold is None:
            threshold = 1.0
        return _nonnegative_scalar(threshold, "threshold"), None

    raw_otsu_threshold = float(otsu_threshold(metric))
    threshold = raw_otsu_threshold
    if otsu_min_threshold is not None:
        threshold = max(threshold, otsu_min_threshold)
    return threshold, raw_otsu_threshold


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
    _, forward, backward = _rolling_adjacent_windows(trace, window_length)
    differences = np.mean(forward, axis=0) - np.mean(backward, axis=0)
    tscore, pvalue = ttest_ind(forward, backward, **kwargs)
    return tscore, pvalue, differences


def _rolling_adjacent_windows(trace, window_length):
    """Return validated trace and reflected adjacent rolling windows."""
    trace = _validate_detection_trace(trace)
    window_length = _validate_window_length(window_length, trace.size)
    padded = np.pad(trace, window_length, "reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        window_length,
    )[:-1]
    forward = windows[window_length:].T
    backward = windows[:-window_length].T
    return trace, forward, backward


def _standardize_effect(differences, scale, trace, noise_floor):
    """Standardize a location difference without division by zero."""
    numerical_floor = np.finfo(float).eps * max(
        1.0,
        float(np.max(np.abs(trace))),
    )
    if noise_floor is not None:
        noise_floor = _nonnegative_scalar(
            noise_floor,
            "noise_floor",
            finite=True,
        )
        numerical_floor = max(numerical_floor, noise_floor)
    return differences / np.maximum(scale, numerical_floor)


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


def _nonnegative_scalar(value, name, finite=False):
    """Return a nonnegative numeric scalar with optional finiteness."""
    value = _non_nan_scalar(value, name)
    if value < 0 or (finite and not np.isfinite(value)):
        qualifier = "finite and nonnegative" if finite else "nonnegative"
        raise ValueError(f"{name} must be {qualifier}")
    return value


def _positive_integer(value, name):
    """Return a positive integer while rejecting booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _boolean_scalar(value, name):
    """Return a Python bool after rejecting ambiguous flag values."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")
    return bool(value)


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
