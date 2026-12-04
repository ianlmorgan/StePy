"""Tests for rolling t-test detection and candidate-region selection."""

import numpy as np
import pytest

from stepy.detection import detect_steps, rolling_ttest, select_ttest_regions


def test_rolling_ttest_identifies_a_known_positive_step():
    generator = np.random.default_rng(4)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] += 2.0

    score, pvalue, differences = rolling_ttest(
        trace, window_length=20, equal_var=True
    )

    assert score.shape == trace.shape
    assert pvalue.shape == trace.shape
    assert differences.shape == trace.shape
    assert differences[100] > 1.8
    assert pvalue[100] < 1e-10


def test_ttest_detection_reports_method_neutral_metadata():
    generator = np.random.default_rng(5)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] += 2.0

    result = detect_steps(
        trace,
        method="ttest",
        window_length=20,
        threshold=2.0,
        smooth_sigma=2.0,
        equal_var=True,
    )

    assert result.method == "ttest"
    assert result.metric_label == r"Smoothed $-\log_{10}(p)$"
    assert result.pvalue is not None
    assert result.differences is not None
    assert len(result.regions) >= 1
    assert result.changepoints.shape == (len(result.regions),)
    assert result.diagnostics["pvalue"] is result.pvalue
    assert result.diagnostics["mean_difference"] is result.differences
    for changepoint, (start, stop) in zip(result.changepoints, result.regions):
        assert start <= changepoint < stop


def test_select_ttest_regions_returns_half_open_candidate_ranges():
    metric = np.zeros(30)
    metric[5:20] = 6.0
    differences = np.zeros(30)
    differences[5:20] = 2.0

    regions = select_ttest_regions(
        metric,
        differences,
        window_length=10,
        threshold=5.0,
        min_jump=1.0,
    )

    np.testing.assert_array_equal(regions, [[5, 20]])


def test_select_ttest_regions_rejects_mismatched_diagnostic_arrays():
    with pytest.raises(ValueError, match="same length"):
        select_ttest_regions(
            metric=np.zeros(10),
            differences=np.zeros(9),
            window_length=4,
            threshold=2.0,
        )


def test_detect_steps_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="Unsupported detection method"):
        detect_steps(np.arange(10.0), method="unknown")


@pytest.mark.parametrize(
    ("trace", "window_length", "message"),
    [
        (np.ones((2, 3)), 2, "one-dimensional"),
        ([0.0, np.nan, 1.0], 2, "finite"),
        ([0.0, 1.0], 1, "at least three"),
        ([0.0, 1.0, 2.0], 1, "at least 2"),
        ([0.0, 1.0, 2.0], 3, "smaller than the trace length"),
        ([0.0, 1.0, 2.0], 2.5, "integer"),
        (["a", "b", "c"], 2, "numeric"),
    ],
)
def test_rolling_ttest_validates_trace_and_window(
    trace, window_length, message
):
    with pytest.raises(ValueError, match=message):
        rolling_ttest(trace, window_length=window_length)


@pytest.mark.parametrize(
    "arguments",
    [
        {"threshold": np.nan},
        {"min_jump": np.nan},
        {"smooth_sigma": 0},
    ],
)
def test_ttest_detection_validates_scalar_controls(arguments):
    with pytest.raises(ValueError):
        detect_steps(np.arange(10.0), window_length=3, **arguments)

