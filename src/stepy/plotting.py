"""Publication-oriented plots for detected and fitted trajectories.

The plotting helpers deliberately accept a loose analysis-object interface so
that this module does not import :class:`stepy.FitSignal` and create a circular
dependency. Matplotlib remains optional and is imported only when plotting is
requested.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy.ndimage import median_filter

from .fitting import global_step_model, step_model


BLUE = "#0072B2"
VERMILLION = "#D55E00"
SKY_BLUE = "#56B4E9"
GREEN = "#009E73"
RAW_GRAY = "#A7A9AC"
DARK_GRAY = "#252525"
COMPARISON_COLORS = (BLUE, GREEN, VERMILLION, SKY_BLUE, DARK_GRAY)

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.2,
}


def plot_fit_signal(
    analysis,
    *,
    figsize: tuple[float, float] = (7.2, 4.5),
    xlabel: str = "Time",
    ylabel: str = "Signal",
    title: str | None = None,
    y_tick_interval: float | None = None,
    show_legend: bool = True,
):
    """Plot detection diagnostics and the current trajectory fit.

    Parameters
    ----------
    analysis : stepy.FitSignal
        Analysis containing a trajectory and optional regional or global fit.
    figsize : tuple of float, default=(7.2, 4.5)
        Figure width and height in inches.
    xlabel, ylabel : str
        Axis labels. These are intentionally generic because StePy can be
        used for measurements other than linking number.
    title : str, optional
        Left-aligned figure title shown above the detection panel.
    y_tick_interval : float, optional
        Fixed spacing between signal-axis major ticks. For example, use
        ``2`` for two-turn linking-number intervals. Automatic Matplotlib
        spacing is retained when omitted.
    show_legend : bool, default=True
        Whether to show the signal-panel legend.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    axes : numpy.ndarray
        Detection and signal axes, in that order.
    """
    _validate_tick_interval(y_tick_interval)
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(
            2,
            sharex=True,
            figsize=figsize,
            layout="constrained",
            gridspec_kw={"hspace": 0.08, "height_ratios": [1, 2.4]},
        )
        _plot_detection(analysis, axes[0])
        _plot_signal(
            analysis,
            axes[1],
            show_regions=True,
            show_legend=show_legend,
        )
        _style_axis(axes[0])
        _style_axis(axes[1], y_tick_interval=y_tick_interval)

        axes[0].tick_params(labelbottom=False)
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel(ylabel)
        if title is not None:
            axes[0].set_title(title, loc="left", pad=6)
        fig.align_ylabels(axes)
    return fig, axes


def plot_signal_fit(
    analysis,
    *,
    figsize: tuple[float, float] = (7.2, 3.2),
    xlabel: str = "Time",
    ylabel: str = "Signal",
    title: str | None = None,
    y_tick_interval: float | None = None,
    show_legend: bool = True,
):
    """Plot a trajectory and its available fit without diagnostics.

    ``figsize`` is expressed as ``(width, height)`` in inches. Set
    ``y_tick_interval=1`` or ``2`` for linking-number plots, while leaving it
    unset preserves a suitable automatic scale for other signal types.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    axis : matplotlib.axes.Axes
        Signal axis.
    """
    _validate_tick_interval(y_tick_interval)
    with plt.rc_context(PLOT_STYLE):
        fig, axis = plt.subplots(figsize=figsize)
        _plot_signal(
            analysis,
            axis,
            show_regions=False,
            show_legend=show_legend,
        )
        _style_axis(axis, y_tick_interval=y_tick_interval)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        if title is not None:
            axis.set_title(title, loc="left", pad=7)
        fig.tight_layout()
    return fig, axis


def plot_fit_comparison(
    analyses: Sequence,
    *,
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    figsize: tuple[float, float] = (7.2, 3.4),
    xlabel: str = "Time",
    ylabel: str = "Signal",
    title: str | None = None,
    y_tick_interval: float | None = None,
    baseline_duration: float | None = None,
    show_raw: bool = True,
    show_legend: bool = True,
):
    """Co-plot fitted trajectories for visual comparison.

    Parameters
    ----------
    analyses : sequence of stepy.FitSignal
        Analyses to draw on the same axes. Regional and global fits are both
        supported.
    labels, colors : sequence of str, optional
        Per-trajectory labels and colors. Defaults are generated when these
        are omitted.
    figsize : tuple of float, default=(7.2, 3.4)
        Figure width and height in inches.
    xlabel, ylabel, title : str, optional
        Plot annotation. ``title`` is omitted by default.
    y_tick_interval : float, optional
        Fixed major-tick spacing for the y axis.
    baseline_duration : float, optional
        If provided, subtract the median signal measured during this duration
        from the beginning of each trajectory. No baseline subtraction is
        performed by default.
    show_raw : bool, default=True
        Draw the underlying raw trajectories with low opacity.
    show_legend : bool, default=True
        Show the trajectory labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    axis : matplotlib.axes.Axes
        Shared comparison axis.
    """
    analyses = tuple(analyses)
    if not analyses:
        raise ValueError("analyses must contain at least one trajectory")
    _validate_tick_interval(y_tick_interval)
    if baseline_duration is not None and baseline_duration <= 0:
        raise ValueError("baseline_duration must be greater than zero")

    if labels is None:
        labels = tuple(f"Trajectory {index + 1}" for index in range(len(analyses)))
    if len(labels) != len(analyses):
        raise ValueError("labels must have the same length as analyses")

    with plt.rc_context(PLOT_STYLE):
        fig, axis = plt.subplots(figsize=figsize)
        if colors is None:
            colors = tuple(
                COMPARISON_COLORS[index % len(COMPARISON_COLORS)]
                for index in range(len(analyses))
            )
        if len(colors) != len(analyses):
            raise ValueError("colors must have the same length as analyses")

        for analysis, label, color in zip(analyses, labels, colors):
            baseline = _initial_baseline(analysis, baseline_duration)
            if show_raw:
                axis.plot(
                    analysis.time,
                    analysis.trace - baseline,
                    color=color,
                    linewidth=0.45,
                    alpha=0.18,
                )
            _plot_available_fit(
                analysis,
                axis,
                color=color,
                label=label,
                baseline=baseline,
                mark_transitions=False,
            )

        if baseline_duration is not None:
            axis.axhline(0, color="0.5", linewidth=0.7, zorder=0)
        _style_axis(axis, y_tick_interval=y_tick_interval)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        if title is not None:
            axis.set_title(title, loc="left", pad=7)
        if show_legend:
            axis.legend(loc="best", frameon=True, framealpha=0.95)
        fig.tight_layout()
    return fig, axis


def _plot_detection(analysis, axis) -> None:
    """Plot the detection metric, threshold, and candidate regions."""
    detection = analysis.detection_result
    axis.plot(analysis.time, detection.metric, color=BLUE, linewidth=1.1)
    if detection.threshold is not None:
        axis.axhline(
            detection.threshold,
            color=VERMILLION,
            linestyle=(0, (4, 2)),
            linewidth=1,
        )
    for start, stop in analysis.regions:
        axis.axvspan(
            analysis.time[start],
            analysis.time[stop - 1],
            color=SKY_BLUE,
            alpha=0.16,
            linewidth=0,
        )
    axis.set_ylabel(detection.metric_label)


def _plot_signal(
    analysis,
    axis,
    *,
    show_regions: bool,
    show_legend: bool,
) -> None:
    """Plot the raw signal, a display-only median, and available fits."""
    if show_regions:
        for start, stop in analysis.regions:
            axis.axvspan(
                analysis.time[start],
                analysis.time[stop - 1],
                color=SKY_BLUE,
                alpha=0.12,
                linewidth=0,
            )
    axis.plot(
        analysis.time,
        analysis.trace,
        color=RAW_GRAY,
        linewidth=0.45,
        alpha=0.7,
        label="Raw trajectory",
    )
    axis.plot(
        analysis.time,
        _display_median(analysis.trace, analysis.window_length),
        color=DARK_GRAY,
        linewidth=1,
        label="Median-filtered guide",
    )
    _plot_available_fit(analysis, axis)
    if show_legend:
        axis.legend(loc="best", frameon=True, framealpha=0.95)


def _plot_available_fit(
    analysis,
    axis,
    *,
    color: str = BLUE,
    label: str | None = None,
    baseline: float = 0.0,
    mark_transitions: bool = True,
) -> None:
    """Draw the global fit when present, otherwise draw regional fits."""
    if getattr(analysis, "global_output", None) is not None:
        fitted = global_step_model(
            analysis.time,
            analysis.global_output.params,
            analysis.nsteps,
            analysis.form,
        )
        axis.plot(
            analysis.time,
            fitted - baseline,
            color=color,
            linewidth=2.1,
            label=label or "Global fit",
        )
        if mark_transitions:
            params = analysis.global_output.params
            for index in range(analysis.nsteps):
                _mark_transition(
                    axis,
                    params[f"s{index}_center"].value,
                    params[f"s{index}_sigma"].value,
                )
        return

    outputs = getattr(analysis, "regional_outputs", ())
    xdata = getattr(analysis, "xdata", ())
    for index, (xvalues, output) in enumerate(zip(xdata, outputs)):
        params = output.params
        fitted = step_model(
            xvalues,
            baseline=params["baseline"].value,
            amplitude=params["amplitude"].value,
            center=params["center"].value,
            sigma=params["sigma"].value,
            form=analysis.form,
        )
        axis.plot(
            xvalues,
            fitted - baseline,
            color=color,
            linewidth=2.1,
            label=(label or "Regional fit") if index == 0 else None,
        )
        if mark_transitions:
            _mark_transition(
                axis,
                params["center"].value,
                params["sigma"].value,
            )


def _display_median(trace, window_length: int):
    """Return an odd-width median filter used only as a visual guide.

    Reflecting measured values at the boundaries avoids allowing one noisy
    endpoint to dominate the displayed guide through repeated padding.
    """
    size = min(window_length, trace.size)
    if size % 2 == 0:
        size += 1
    if size > trace.size:
        size -= 2
    return median_filter(trace, size=max(size, 1), mode="reflect")


def _mark_transition(axis, center: float, width: float) -> None:
    """Mark a fitted transition center and approximate fitted width."""
    axis.axvline(center, color=VERMILLION, linewidth=0.8, alpha=0.75, zorder=4)
    axis.axvspan(
        center - width / 2,
        center + width / 2,
        color=VERMILLION,
        alpha=0.14,
        linewidth=0,
        zorder=1,
    )


def _style_axis(axis, *, y_tick_interval: float | None = None) -> None:
    """Apply boxed scientific axes with inward major ticks only."""
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    axis.minorticks_off()
    if y_tick_interval is not None:
        axis.yaxis.set_major_locator(MultipleLocator(y_tick_interval))
    axis.grid(axis="y", color="0.88", linewidth=0.55)
    axis.set_axisbelow(True)
    axis.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        labeltop=False,
        labelright=False,
        length=5,
        width=0.8,
    )


def _initial_baseline(analysis, duration: float | None) -> float:
    """Return the initial median baseline requested for comparison plots."""
    if duration is None:
        return 0.0
    end_time = analysis.time[0] + duration
    initial = analysis.trace[analysis.time <= end_time]
    if initial.size == 0:
        initial = analysis.trace[:1]
    return float(np.median(initial))


def _validate_tick_interval(interval: float | None) -> None:
    """Reject tick intervals that Matplotlib cannot use meaningfully."""
    if interval is not None and interval <= 0:
        raise ValueError("y_tick_interval must be greater than zero")


__all__ = ["plot_fit_comparison", "plot_fit_signal", "plot_signal_fit"]
