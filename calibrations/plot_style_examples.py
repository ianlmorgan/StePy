"""Prototype publication-style diagnostic, fit, and comparison figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import median_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from stepy import FitSignal, global_step_model, step_model


CALIBRATION_DIRECTORY = Path(__file__).resolve().parent
EXPERIMENTAL_DATA_DIRECTORY = CALIBRATION_DIRECTORY / "data" / "experimental"
OUTPUT_DIRECTORY = CALIBRATION_DIRECTORY / "plot_style_examples"

BLUE = "#0072B2"
VERMILLION = "#D55E00"
SKY_BLUE = "#56B4E9"
GREEN = "#009E73"
RAW_GRAY = "#A7A9AC"
DARK_GRAY = "#252525"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.2,
    "savefig.dpi": 300,
}


def main() -> None:
    """Generate three candidate plotting styles from real trajectories."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    test_data = _load_analysis(
        EXPERIMENTAL_DATA_DIRECTORY / "test_data.csv",
        time_column="tv",
        signal_column="y_lk",
        window_length=100,
        global_refinement=False,
    )
    staircase = _load_analysis(
        EXPERIMENTAL_DATA_DIRECTORY / "two_turn_staircase.csv",
        time_column="time_s",
        signal_column="y_deltaLk",
        window_length=100,
        global_refinement=True,
    )
    quick_rise = _load_analysis(
        EXPERIMENTAL_DATA_DIRECTORY / "quick_rise_to_12_deltaLk.csv",
        time_column="time_s",
        signal_column="y_deltaLk",
        window_length=100,
        global_refinement=True,
    )

    with plt.rc_context(STYLE):
        _plot_diagnostic_example(test_data)
        _plot_fit_example(staircase)
        _plot_comparison_example(staircase, quick_rise)

    print(f"Wrote plotting examples to {OUTPUT_DIRECTORY}")


def _load_analysis(
    path: Path,
    time_column: str,
    signal_column: str,
    window_length: int,
    global_refinement: bool,
) -> FitSignal:
    """Load one CSV and run the requested fixed analysis workflow."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    analysis = FitSignal(
        np.asarray(data[time_column], dtype=float),
        np.asarray(data[signal_column], dtype=float),
        window_length=window_length,
    )
    analysis.fit_regional(form="linear")
    if global_refinement:
        analysis.refine_global()
    return analysis


def _plot_diagnostic_example(analysis: FitSignal) -> None:
    """Create a compact two-panel detection and regional-fit figure."""
    figure, axes = plt.subplots(
        2,
        sharex=True,
        figsize=(7.2, 4.5),
        gridspec_kw={"height_ratios": [1, 2.4], "hspace": 0.08},
        constrained_layout=False,
    )
    detection_axis, signal_axis = axes

    detection_axis.plot(
        analysis.time,
        analysis.detection_metric,
        color=BLUE,
        linewidth=1.1,
    )
    detection_axis.axhline(
        analysis.threshold,
        color=VERMILLION,
        linestyle=(0, (4, 2)),
        linewidth=1,
    )
    for start, stop in analysis.regions:
        left = analysis.time[start]
        right = analysis.time[stop - 1]
        detection_axis.axvspan(left, right, color=SKY_BLUE, alpha=0.16)
        signal_axis.axvspan(left, right, color=SKY_BLUE, alpha=0.12)

    signal_axis.plot(
        analysis.time,
        analysis.trace,
        color=RAW_GRAY,
        linewidth=0.45,
        alpha=0.7,
    )
    signal_axis.plot(
        analysis.time,
        _display_median(analysis.trace, analysis.window_length),
        color=DARK_GRAY,
        linewidth=1,
    )
    for xvalues, output in zip(analysis.xdata, analysis.regional_outputs):
        params = output.params
        fitted = step_model(
            xvalues,
            baseline=params["baseline"].value,
            amplitude=params["amplitude"].value,
            center=params["center"].value,
            sigma=params["sigma"].value,
            form=analysis.form,
        )
        signal_axis.plot(xvalues, fitted, color=BLUE, linewidth=2.1)
        _mark_transition(signal_axis, params["center"].value, params["sigma"].value)

    detection_axis.set_ylabel(analysis.detection_result.metric_label)
    signal_axis.set_xlabel("Time (s)")
    signal_axis.set_ylabel(r"Linking-number change, $\Delta Lk$")
    detection_axis.set_title("Detection and regional fit", loc="left", pad=6)
    _style_axis(detection_axis)
    _style_axis(signal_axis, y_tick_interval=2)
    detection_axis.tick_params(labelbottom=False)

    legend_handles = [
        Line2D([], [], color=RAW_GRAY, linewidth=1, label="Raw trajectory"),
        Line2D([], [], color=DARK_GRAY, linewidth=1, label="1 s median (display only)"),
        Line2D([], [], color=BLUE, linewidth=2, label="Regional fit"),
        Patch(facecolor=SKY_BLUE, alpha=0.16, label="Candidate region"),
        Patch(facecolor=VERMILLION, alpha=0.16, label="Fitted transition width"),
    ]
    signal_axis.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )
    figure.align_ylabels(axes)
    figure.savefig(
        OUTPUT_DIRECTORY / "diagnostic_plot.png",
        bbox_inches="tight",
    )
    figure.savefig(
        OUTPUT_DIRECTORY / "diagnostic_plot.svg",
        bbox_inches="tight",
    )
    plt.close(figure)


def _plot_fit_example(analysis: FitSignal) -> None:
    """Create a clean signal-only figure for a refined global fit."""
    figure, axis = plt.subplots(figsize=(7.2, 3.2))
    fitted = global_step_model(
        analysis.time,
        analysis.global_output.params,
        analysis.nsteps,
        analysis.form,
    )
    axis.plot(
        analysis.time,
        analysis.trace,
        color=RAW_GRAY,
        linewidth=0.45,
        alpha=0.65,
        label="Raw trajectory",
    )
    axis.plot(
        analysis.time,
        _display_median(analysis.trace, analysis.window_length),
        color=DARK_GRAY,
        linewidth=0.9,
        label="1 s median (display only)",
    )
    axis.plot(
        analysis.time,
        fitted,
        color=BLUE,
        linewidth=2.2,
        label="Global fit",
    )

    params = analysis.global_output.params
    for index in range(analysis.nsteps):
        _mark_transition(
            axis,
            params[f"s{index}_center"].value,
            params[f"s{index}_sigma"].value,
        )

    axis.set_xlabel("Time (s)")
    axis.set_ylabel(r"Turns relaxed, $\Delta Lk$")
    axis.set_title("Topoisomerase relaxation", loc="left", pad=7)
    _style_axis(axis, y_tick_interval=2)
    axis.legend(loc="lower right", frameon=True, framealpha=0.95)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIRECTORY / "fit_plot.png", bbox_inches="tight")
    figure.savefig(OUTPUT_DIRECTORY / "fit_plot.svg", bbox_inches="tight")
    plt.close(figure)


def _plot_comparison_example(
    staircase: FitSignal,
    quick_rise: FitSignal,
) -> None:
    """Co-plot baseline-subtracted traces and fitted models on one axis."""
    figure, axis = plt.subplots(figsize=(7.2, 3.4))
    datasets = (
        (staircase, "Two-turn staircase", BLUE),
        (quick_rise, "Quick rise", GREEN),
    )
    for analysis, label, color in datasets:
        fitted = global_step_model(
            analysis.time,
            analysis.global_output.params,
            analysis.nsteps,
            analysis.form,
        )
        initial_samples = max(3, int(round(0.5 / np.median(np.diff(analysis.time)))))
        baseline = float(np.median(analysis.trace[:initial_samples]))
        axis.plot(
            analysis.time,
            analysis.trace - baseline,
            color=color,
            linewidth=0.4,
            alpha=0.16,
        )
        axis.plot(
            analysis.time,
            fitted - baseline,
            color=color,
            linewidth=2,
            label=label,
        )

    axis.axhline(0, color="0.5", linewidth=0.7, zorder=0)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel(r"Change from initial state, $\Delta Lk$")
    axis.set_title("Co-plot of multiple trajectories", loc="left", pad=7)
    _style_axis(axis, y_tick_interval=2)
    axis.legend(loc="lower right", frameon=True, framealpha=0.95)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIRECTORY / "comparison_plot.png", bbox_inches="tight")
    figure.savefig(OUTPUT_DIRECTORY / "comparison_plot.svg", bbox_inches="tight")
    plt.close(figure)


def _display_median(trace: np.ndarray, window_length: int) -> np.ndarray:
    """Return an odd-width median filter used only as a visual guide."""
    size = min(window_length, trace.size)
    if size % 2 == 0:
        size += 1
    if size > trace.size:
        size -= 2
    return median_filter(trace, size=max(size, 1), mode="nearest")


def _mark_transition(axis, center: float, width: float) -> None:
    """Draw a fitted center and distinguish its width from detection regions."""
    axis.axvline(
        center,
        color=VERMILLION,
        linewidth=0.8,
        alpha=0.75,
        zorder=4,
    )
    axis.axvspan(
        center - width / 2,
        center + width / 2,
        color=VERMILLION,
        alpha=0.14,
        linewidth=0,
        zorder=1,
    )


def _style_axis(axis, y_tick_interval: float | None = None) -> None:
    """Apply boxed scientific axes with optional fixed y-tick spacing."""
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
    )
    axis.tick_params(which="major", length=5, width=0.8)


if __name__ == "__main__":
    main()
