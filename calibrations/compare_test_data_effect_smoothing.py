"""Evaluate effect-score smoothing on the experimental test trajectory."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stepy import detect_steps


CALIBRATION_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = (
    CALIBRATION_DIRECTORY / "data" / "experimental" / "test_data.csv"
)
OUTPUT_PATH = (
    CALIBRATION_DIRECTORY
    / "test_data"
    / "effect_scores"
    / "smoothing_comparison.png"
)

WINDOW_LENGTH = 100
SMOOTH_SIGMAS = (0.0, 1.0, 2.0, 5.0, 10.0)
METHODS = ("mean_effect", "median_effect")
EVENT_LIMITS = (12.0, 20.0)

BLUE = "#0072B2"
GREEN = "#009E73"
VERMILLION = "#D55E00"
SKY_BLUE = "#56B4E9"
GRAY = "#666666"


def main() -> None:
    """Generate a visual and numeric smoothing comparison."""
    data = np.genfromtxt(INPUT_PATH, delimiter=",", names=True)
    time = np.asarray(data["tv"], dtype=float)
    trace = np.asarray(data["y_lk"], dtype=float)
    sample_interval = float(np.median(np.diff(time)))

    results = {
        method: [
            detect_steps(
                trace,
                method=method,
                window_length=WINDOW_LENGTH,
                threshold=1.0,
                support_threshold=0.5,
                smooth_sigma=sigma,
            )
            for sigma in SMOOTH_SIGMAS
        ]
        for method in METHODS
    }
    summaries = [
        _summarize(time, result, method, sigma)
        for method in METHODS
        for sigma, result in zip(SMOOTH_SIGMAS, results[method])
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _plot(time, trace, sample_interval, results, summaries)
    _print_summaries(summaries, sample_interval)
    print(f"Wrote smoothing comparison to {OUTPUT_PATH}")


def _summarize(time, result, method, sigma) -> dict:
    """Return detection and background measurements for one result."""
    peak_index = int(np.argmax(result.metric))
    outside_event = (time < EVENT_LIMITS[0]) | (time > EVENT_LIMITS[1])
    background = result.metric[outside_event]

    region_start = np.nan
    region_stop = np.nan
    for start, stop in result.regions:
        if start <= peak_index < stop:
            region_start = time[start]
            region_stop = time[stop - 1]
            break

    return {
        "method": method,
        "sigma": sigma,
        "region_count": len(result.regions),
        "peak_score": result.metric[peak_index],
        "peak_time": time[peak_index],
        "region_start": region_start,
        "region_stop": region_stop,
        "background_99": np.quantile(background, 0.99),
        "background_max": np.max(background),
    }


def _plot(time, trace, sample_interval, results, summaries) -> None:
    """Plot full-range and event-focused views for every smoothing width."""
    figure = plt.figure(figsize=(15, 13))
    grid = figure.add_gridspec(
        len(SMOOTH_SIGMAS) + 1,
        4,
        height_ratios=[1.25, 1, 1, 1, 1, 1],
        hspace=0.12,
        wspace=0.18,
    )
    trace_axis = figure.add_subplot(grid[0, :])
    trace_axis.plot(time, trace, color=GRAY, linewidth=0.55)
    trace_axis.axvspan(*EVENT_LIMITS, color=SKY_BLUE, alpha=0.1, linewidth=0)
    trace_axis.set_ylabel(r"Signal ($Lk$)")
    trace_axis.set_title(
        "test_data.csv: effect-score smoothing comparison",
        loc="left",
        pad=7,
    )

    axes = np.empty((len(SMOOTH_SIGMAS), 4), dtype=object)
    for row in range(len(SMOOTH_SIGMAS)):
        for column in range(4):
            share_y = axes[0, column] if row > 0 else None
            axes[row, column] = figure.add_subplot(
                grid[row + 1, column],
                sharex=trace_axis if column % 2 == 0 else None,
                sharey=share_y,
            )

    column_titles = (
        "Mean effect: full trace",
        "Mean effect: transition detail",
        "Median effect: full trace",
        "Median effect: transition detail",
    )
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, loc="left", fontsize=10)

    summary_lookup = {
        (summary["method"], summary["sigma"]): summary
        for summary in summaries
    }
    for row, sigma in enumerate(SMOOTH_SIGMAS):
        for method_index, method in enumerate(METHODS):
            result = results[method][row]
            summary = summary_lookup[(method, sigma)]
            color = BLUE if method == "mean_effect" else GREEN
            for detail_index in range(2):
                column = method_index * 2 + detail_index
                axis = axes[row, column]
                axis.plot(time, result.metric, color=color, linewidth=0.9)
                axis.axhline(
                    result.threshold,
                    color=VERMILLION,
                    linestyle="--",
                    linewidth=0.8,
                )
                for start, stop in result.regions:
                    axis.axvspan(
                        time[start],
                        time[stop - 1],
                        color=SKY_BLUE,
                        alpha=0.16,
                        linewidth=0,
                    )
                if detail_index == 1:
                    axis.set_xlim(EVENT_LIMITS)
                axis.minorticks_off()
                axis.tick_params(direction="in", top=True, right=True)
                axis.grid(axis="y", color="0.9", linewidth=0.5)

            axes[row, method_index * 2 + 1].text(
                0.98,
                0.9,
                f"peak {summary['peak_score']:.2f} at "
                f"{summary['peak_time']:.2f} s\n"
                f"background 99% {summary['background_99']:.2f}",
                transform=axes[row, method_index * 2 + 1].transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
            )

        sigma_seconds = sigma * sample_interval
        axes[row, 0].set_ylabel(
            f"$\\sigma$={sigma:g} samples\n{sigma_seconds:.3f} s",
        )

    for axis in axes[:-1, :].flat:
        axis.tick_params(labelbottom=False)
    for axis in axes[-1, :]:
        axis.set_xlabel("Time (s)")
    trace_axis.tick_params(labelbottom=False, direction="in", top=True, right=True)
    trace_axis.minorticks_off()
    trace_axis.grid(axis="y", color="0.9", linewidth=0.5)

    figure.suptitle(
        f"Window: {WINDOW_LENGTH} samples "
        f"({WINDOW_LENGTH * sample_interval:.2f} s); effect threshold: 1.0",
        y=0.995,
        fontsize=10,
    )
    figure.savefig(OUTPUT_PATH, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _print_summaries(summaries, sample_interval) -> None:
    """Print a compact table without creating another output file."""
    header = (
        "method sigma_samples sigma_s regions peak peak_time_s "
        "region_start_s region_stop_s background_99 background_max"
    )
    print(header)
    for summary in summaries:
        print(
            f"{summary['method']} {summary['sigma']:g} "
            f"{summary['sigma'] * sample_interval:.3f} "
            f"{summary['region_count']} {summary['peak_score']:.4f} "
            f"{summary['peak_time']:.3f} "
            f"{summary['region_start']:.3f} {summary['region_stop']:.3f} "
            f"{summary['background_99']:.4f} "
            f"{summary['background_max']:.4f}"
        )


if __name__ == "__main__":
    main()
