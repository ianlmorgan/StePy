"""Compare detector scores across window sizes for ``test_data.csv``.

This calibration deliberately remains outside the installed package.  It
compares the current t-test detector with exploratory mean/SD and median/MAD
effect scores before either effect detector is added to StePy.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_test_data_effect_scores import (
    rolling_cohens_d,
    rolling_median_mad_effect,
)
from stepy import detect_steps
from stepy.utils import contiguous_true_regions


CALIBRATION_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = (
    CALIBRATION_DIRECTORY / "data" / "experimental" / "test_data.csv"
)
OUTPUT_PATH = (
    CALIBRATION_DIRECTORY
    / "test_data"
    / "effect_scores"
    / "window_method_comparison.png"
)

WINDOW_LENGTHS = (25, 50, 100, 200)
EFFECT_THRESHOLD = 1.0
SUPPORT_THRESHOLD = 0.5
MINIMUM_SAMPLES_ABOVE_THRESHOLD = 6
EFFECT_SMOOTH_SIGMA = 2.0

BLUE = "#0072B2"
GREEN = "#009E73"
VERMILLION = "#D55E00"
SKY_BLUE = "#56B4E9"
GRAY = "#666666"


def main() -> None:
    """Generate one window-by-method comparison figure."""
    data = np.genfromtxt(INPUT_PATH, delimiter=",", names=True)
    time = np.asarray(data["tv"], dtype=float)
    trace = np.asarray(data["y_lk"], dtype=float)
    sample_interval = float(np.median(np.diff(time)))

    comparisons = [
        _calculate_window(trace, window_length)
        for window_length in WINDOW_LENGTHS
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _plot_comparisons(time, trace, sample_interval, comparisons)
    print(f"Wrote detector window comparison to {OUTPUT_PATH}")


def _calculate_window(trace: np.ndarray, window_length: int) -> dict:
    """Calculate all three metrics and candidate regions for one window."""
    ttest = detect_steps(
        trace,
        method="ttest",
        window_length=window_length,
        threshold="otsu",
        equal_var=True,
    )

    mean_score, _, _ = rolling_cohens_d(trace, window_length)
    mean_metric = gaussian_filter1d(
        np.abs(mean_score),
        EFFECT_SMOOTH_SIGMA,
    )
    mean_regions = _select_effect_regions(mean_metric, window_length)

    median_score, _, _ = rolling_median_mad_effect(trace, window_length)
    median_metric = gaussian_filter1d(
        np.abs(median_score),
        EFFECT_SMOOTH_SIGMA,
    )
    median_regions = _select_effect_regions(median_metric, window_length)

    return {
        "window_length": window_length,
        "ttest_metric": ttest.metric,
        "ttest_threshold": ttest.threshold,
        "ttest_regions": ttest.regions,
        "mean_metric": mean_metric,
        "mean_regions": mean_regions,
        "median_metric": median_metric,
        "median_regions": median_regions,
    }


def _select_effect_regions(metric: np.ndarray, window_length: int) -> np.ndarray:
    """Select broad effect regions that contain sustained strong evidence.

    The support threshold defines a region's extent, while the main effect
    threshold only determines whether that entire region is retained.  This
    avoids fragmenting a broad event whenever the main threshold is raised.
    """
    minimum_region_length = max(
        MINIMUM_SAMPLES_ABOVE_THRESHOLD,
        int(np.ceil(window_length / 2)),
    )
    selected = []
    for start, stop in contiguous_true_regions(metric > SUPPORT_THRESHOLD):
        region_metric = metric[start:stop]
        if stop - start < minimum_region_length:
            continue
        samples_above_threshold = (region_metric > EFFECT_THRESHOLD).sum()
        if samples_above_threshold < MINIMUM_SAMPLES_ABOVE_THRESHOLD:
            continue
        selected.append((start, stop))
    return np.asarray(selected, dtype=int).reshape(-1, 2)


def _plot_comparisons(
    time: np.ndarray,
    trace: np.ndarray,
    sample_interval: float,
    comparisons: list[dict],
) -> None:
    """Plot one raw trace followed by the window-by-method score grid."""
    figure = plt.figure(figsize=(14, 12))
    grid = figure.add_gridspec(
        len(WINDOW_LENGTHS) + 1,
        3,
        height_ratios=[1.2, 1, 1, 1, 1],
        hspace=0.12,
        wspace=0.18,
    )
    trace_axis = figure.add_subplot(grid[0, :])
    trace_axis.plot(time, trace, color=GRAY, linewidth=0.55)
    trace_axis.set_ylabel(r"Signal ($Lk$)")
    trace_axis.set_title(
        "test_data.csv: detector method and window-size comparison",
        loc="left",
        pad=7,
    )

    axes = np.empty((len(WINDOW_LENGTHS), 3), dtype=object)
    for row in range(len(WINDOW_LENGTHS)):
        for column in range(3):
            share_y = axes[0, column] if row > 0 else None
            axes[row, column] = figure.add_subplot(
                grid[row + 1, column],
                sharex=trace_axis,
                sharey=share_y,
            )

    column_titles = (
        r"Current t-test: smoothed $-\log_{10}(p)$",
        "Mean effect: Cohen's d",
        "Median effect: median/MAD",
    )
    colors = (BLUE, BLUE, GREEN)
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, loc="left", fontsize=10)

    for row, comparison in enumerate(comparisons):
        window_length = comparison["window_length"]
        window_seconds = window_length * sample_interval
        metrics = (
            comparison["ttest_metric"],
            comparison["mean_metric"],
            comparison["median_metric"],
        )
        regions = (
            comparison["ttest_regions"],
            comparison["mean_regions"],
            comparison["median_regions"],
        )
        thresholds = (
            comparison["ttest_threshold"],
            EFFECT_THRESHOLD,
            EFFECT_THRESHOLD,
        )

        for column, (metric, method_regions, threshold, color) in enumerate(
            zip(metrics, regions, thresholds, colors)
        ):
            axis = axes[row, column]
            axis.plot(time, metric, color=color, linewidth=0.9)
            axis.axhline(
                threshold,
                color=VERMILLION,
                linestyle="--",
                linewidth=0.8,
            )
            for start, stop in method_regions:
                axis.axvspan(
                    time[start],
                    time[stop - 1],
                    color=SKY_BLUE,
                    alpha=0.16,
                    linewidth=0,
                )
            axis.text(
                0.985,
                0.88,
                f"{len(method_regions)} region(s)",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
            axis.minorticks_off()
            axis.tick_params(direction="in", top=True, right=True)
            axis.grid(axis="y", color="0.9", linewidth=0.5)

        axes[row, 0].set_ylabel(
            f"{window_length} samples\n{window_seconds:.2f} s",
        )

    for axis in axes[:-1, :].flat:
        axis.tick_params(labelbottom=False)
    for axis in axes[-1, :]:
        axis.set_xlabel("Time (s)")
    trace_axis.tick_params(labelbottom=False, direction="in", top=True, right=True)
    trace_axis.minorticks_off()
    trace_axis.grid(axis="y", color="0.9", linewidth=0.5)

    figure.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
