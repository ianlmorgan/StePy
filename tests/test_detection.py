"""Tests for rolling effect and t-test step detection."""

import numpy as np
import pytest

from stepy.detection import (
    detect_steps,
    rolling_mean_effect,
    rolling_median_effect,
    rolling_ttest,
    select_effect_regions,
    select_ttest_regions,
)


def test_mean_effect_is_the_default_detector():
    generator = np.random.default_rng(3)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] += 2.0

    result = detect_steps(
        trace,
        window_length=20,
        threshold=1.0,
    )

    assert result.method == "mean_effect"
    assert result.pvalue is None
    assert result.metric_label == r"Mean effect, $|d|$"
    np.testing.assert_allclose(result.metric, np.abs(result.score))
    assert len(result.regions) == 1
    assert abs(result.changepoints[0] - 100) <= 2


def test_rolling_effect_scores_identify_a_known_positive_step():
    generator = np.random.default_rng(4)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] += 2.0

    mean_score, mean_difference, mean_scale = rolling_mean_effect(
        trace,
        window_length=20,
    )
    median_score, median_difference, median_scale = rolling_median_effect(
        trace,
        window_length=20,
    )

    assert mean_score.shape == trace.shape
    assert median_score.shape == trace.shape
    assert mean_difference[100] > 1.8
    assert median_difference[100] > 1.8
    assert mean_score[100] > 20
    assert median_score[100] > 20
    assert np.all(mean_scale >= 0)
    assert np.all(median_scale >= 0)


@pytest.mark.parametrize("method", ["mean_effect", "median_effect"])
def test_effect_detectors_default_to_fixed_threshold(method):
    generator = np.random.default_rng(17)
    trace = generator.normal(0.0, 1.0, 400)

    result = detect_steps(
        trace,
        method=method,
        window_length=50,
        threshold=None,
    )

    assert result.threshold == 1.0
    assert result.diagnostics["otsu_threshold"] is None


@pytest.mark.parametrize("method", ["mean_effect", "median_effect"])
def test_effect_otsu_threshold_has_configurable_evidence_floor(method):
    generator = np.random.default_rng(17)
    trace = generator.normal(0.0, 1.0, 400)
    trace[200:] += 2.0

    guarded = detect_steps(
        trace,
        method=method,
        window_length=50,
        threshold="otsu",
    )
    unguarded = detect_steps(
        trace,
        method=method,
        window_length=50,
        threshold="otsu",
        otsu_min_threshold=None,
    )

    assert guarded.threshold >= 1.0
    assert guarded.diagnostics["otsu_min_threshold"] == 1.0
    assert guarded.diagnostics["otsu_threshold"] == unguarded.threshold
    assert unguarded.diagnostics["otsu_min_threshold"] is None


def test_median_effect_ignores_an_isolated_outlier_on_a_constant_trace():
    trace = np.zeros(101)
    trace[50] = 100.0

    mean_score, _, _ = rolling_mean_effect(trace, window_length=20)
    median_score, _, _ = rolling_median_effect(trace, window_length=20)

    assert np.max(np.abs(mean_score)) > 0
    np.testing.assert_array_equal(median_score, np.zeros_like(median_score))


def test_effect_scores_remain_finite_when_local_scale_is_zero():
    trace = np.ones(50)

    mean_score, _, _ = rolling_mean_effect(trace, window_length=10)
    median_score, _, _ = rolling_median_effect(trace, window_length=10)

    assert np.all(np.isfinite(mean_score))
    assert np.all(np.isfinite(median_score))
    np.testing.assert_array_equal(mean_score, np.zeros_like(mean_score))
    np.testing.assert_array_equal(median_score, np.zeros_like(median_score))


def test_effect_region_extent_uses_the_lower_support_threshold():
    metric = np.zeros(30)
    metric[5:25] = 0.75
    metric[9:13] = 2.0
    metric[17:21] = 2.0
    differences = np.ones(30)

    regions = select_effect_regions(
        metric,
        differences,
        window_length=10,
        threshold=1.0,
        support_threshold=0.5,
        min_samples=6,
        split_regions=False,
    )

    np.testing.assert_array_equal(regions, [[5, 25]])


def test_effect_regions_can_split_at_metric_valleys():
    metric = np.zeros(30)
    metric[5:25] = 0.75
    metric[8:12] = 2.0
    metric[18:22] = 2.0
    differences = np.ones(30)

    merged = select_effect_regions(
        metric,
        differences,
        window_length=10,
        threshold=1.0,
        support_threshold=0.5,
        min_samples=6,
        split_regions=False,
    )
    split = select_effect_regions(
        metric,
        differences,
        window_length=10,
        threshold=1.0,
        support_threshold=0.5,
        min_samples=6,
    )

    np.testing.assert_array_equal(merged, [[5, 25]])
    assert split.shape == (2, 2)
    np.testing.assert_array_equal(split[[0, -1], [0, 1]], [5, 25])


def test_min_jump_can_reject_a_negative_effect():
    generator = np.random.default_rng(6)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] -= 2.0

    unrestricted = detect_steps(
        trace,
        method="median_effect",
        window_length=20,
        threshold=3.0,
        smooth_sigma=0,
    )
    positive_only = detect_steps(
        trace,
        method="median_effect",
        window_length=20,
        threshold=3.0,
        min_jump=0,
        smooth_sigma=0,
    )

    assert len(unrestricted.regions) == 1
    assert len(positive_only.regions) == 0


def test_rolling_ttest_identifies_a_known_positive_step():
    generator = np.random.default_rng(4)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] += 2.0

    score, pvalue, differences = rolling_ttest(trace, window_length=20, equal_var=True)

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


def test_ttest_metric_is_unsmoothed_by_default():
    generator = np.random.default_rng(7)
    trace = generator.normal(0.0, 0.05, 200)
    trace[100:] += 2.0

    result = detect_steps(
        trace,
        method="ttest",
        window_length=20,
        threshold=2.0,
        equal_var=True,
    )

    with np.errstate(divide="ignore"):
        expected = -np.log10(result.pvalue)
    np.testing.assert_allclose(result.metric, expected)
    assert result.metric_label == r"$-\log_{10}(p)$"
    assert result.diagnostics["smooth_sigma"] == 0


def test_ttest_defaults_to_fixed_threshold():
    generator = np.random.default_rng(17)
    trace = generator.normal(0.0, 1.0, 400)

    result = detect_steps(
        trace,
        method="ttest",
        window_length=50,
        threshold=None,
    )

    assert result.threshold == 5.0
    assert result.diagnostics["otsu_threshold"] is None


def test_ttest_automatic_threshold_has_configurable_evidence_floor():
    generator = np.random.default_rng(17)
    trace = generator.normal(0.0, 1.0, 400)

    guarded = detect_steps(
        trace,
        method="ttest",
        window_length=50,
        threshold="otsu",
    )
    unguarded = detect_steps(
        trace,
        method="ttest",
        window_length=50,
        threshold="otsu",
        otsu_min_threshold=None,
    )

    assert guarded.threshold >= 5.0
    assert guarded.diagnostics["otsu_min_threshold"] == 5.0
    assert guarded.diagnostics["otsu_threshold"] == unguarded.threshold
    assert unguarded.diagnostics["otsu_min_threshold"] is None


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
def test_rolling_ttest_validates_trace_and_window(trace, window_length, message):
    with pytest.raises(ValueError, match=message):
        rolling_ttest(trace, window_length=window_length)


@pytest.mark.parametrize(
    "arguments",
    [
        {"threshold": np.nan},
        {"threshold": "invalid"},
        {"min_jump": np.nan},
        {"smooth_sigma": -1},
        {"otsu_min_threshold": -1},
        {"split_regions": "yes"},
        {"valley_prominence": -1},
    ],
)
def test_ttest_detection_validates_scalar_controls(arguments):
    with pytest.raises(ValueError):
        detect_steps(
            np.arange(10.0),
            method="ttest",
            window_length=3,
            **arguments,
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {"threshold": -1},
        {"threshold": "invalid"},
        {"threshold": 1, "support_threshold": 2},
        {"noise_floor": -1},
        {"smooth_sigma": -1},
        {"min_samples": 0},
        {"otsu_min_threshold": -1},
        {"split_regions": "yes"},
        {"valley_prominence": -1},
    ],
)
def test_effect_detection_validates_scalar_controls(arguments):
    with pytest.raises(ValueError):
        detect_steps(
            np.arange(10.0),
            method="mean_effect",
            window_length=3,
            **arguments,
        )
