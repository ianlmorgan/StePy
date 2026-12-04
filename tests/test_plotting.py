"""Focused tests for the optional Matplotlib plotting interface."""

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stepy import FitSignal  # noqa: E402
from stepy.plotting import (  # noqa: E402
    plot_fit_comparison,
    plot_fit_signal,
    plot_signal_fit,
)


@pytest.fixture(autouse=True)
def _close_figures():
    """Keep figures from one test from affecting another test."""
    yield
    plt.close("all")


def _parameter(value):
    """Create the small parameter interface consumed by plotting helpers."""
    return SimpleNamespace(value=value)


def _analysis(offset=0.0):
    """Build a fitted analysis fixture without running detection or fitting."""
    time = np.arange(10.0)
    trace = offset + np.where(time < 5.0, 0.0, 2.0)
    metric = np.array([0.0, 0.2, 1.0, 2.0, 3.0, 2.0, 1.0, 0.2, 0.0, 0.0])
    parameters = {
        "baseline": _parameter(offset),
        "amplitude": _parameter(2.0),
        "center": _parameter(4.5),
        "sigma": _parameter(1.0),
    }

    analysis = FitSignal.__new__(FitSignal)
    analysis.time = time
    analysis.trace = trace
    analysis.window_length = 3
    analysis.regions = np.array([[2, 8]])
    analysis.detection_result = SimpleNamespace(
        metric=metric,
        threshold=1.5,
        metric_label=r"$-\log_{10}(p)$",
    )
    analysis.regional_outputs = [SimpleNamespace(params=parameters)]
    analysis.xdata = [time]
    analysis.form = "linear"
    analysis.nsteps = 1
    return analysis


def _assert_tick_interval(axis, interval):
    """Assert that adjacent visible major ticks use the requested interval."""
    ticks = axis.get_yticks()
    assert np.diff(ticks) == pytest.approx(interval)


def test_diagnostic_plot_accepts_size_and_linking_number_tick_interval():
    figure, axes = plot_fit_signal(
        _analysis(),
        figsize=(6.0, 4.0),
        y_tick_interval=2,
    )

    assert figure.get_size_inches() == pytest.approx((6.0, 4.0))
    assert len(axes) == 2
    _assert_tick_interval(axes[1], 2)


def test_diagnostic_plot_keeps_long_detection_label_inside_figure():
    analysis = _analysis()
    analysis.detection_result.metric_label = "Median/MAD effect"

    figure, axes = plot_fit_signal(analysis, figsize=(6.0, 4.0))
    figure.canvas.draw()

    label_bounds = axes[0].yaxis.label.get_window_extent(figure.canvas.get_renderer())
    assert label_bounds.x0 >= figure.bbox.x0
    assert label_bounds.y1 <= figure.bbox.y1


def test_median_guide_does_not_repeat_a_noisy_endpoint():
    analysis = _analysis()
    analysis.trace = np.array([10.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    analysis.window_length = 5

    _, axes = plot_fit_signal(analysis)
    guide = next(
        line for line in axes[1].lines if line.get_label() == "Median-filtered guide"
    )

    assert guide.get_ydata()[0] == pytest.approx(0.0)


def test_fit_signal_plot_routes_to_fit_only_view():
    figure, axis = _analysis().plot(
        kind="fit",
        figsize=(5.0, 2.5),
        y_tick_interval=1,
    )

    assert figure.get_size_inches() == pytest.approx((5.0, 2.5))
    assert axis.get_xlabel() == "Time"
    _assert_tick_interval(axis, 1)


def test_comparison_plot_supports_labels_size_and_baseline_subtraction():
    figure, axis = plot_fit_comparison(
        [_analysis(offset=4.0), _analysis(offset=-3.0)],
        labels=["Condition A", "Condition B"],
        figsize=(8.0, 3.0),
        baseline_duration=2.0,
        y_tick_interval=2,
    )

    assert figure.get_size_inches() == pytest.approx((8.0, 3.0))
    assert [text.get_text() for text in axis.get_legend().get_texts()] == [
        "Condition A",
        "Condition B",
    ]
    _assert_tick_interval(axis, 2)


def test_signal_plot_rejects_nonpositive_tick_intervals():
    with pytest.raises(ValueError, match="greater than zero"):
        plot_signal_fit(_analysis(), y_tick_interval=0)
