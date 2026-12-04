"""Compare t-test, Cohen's d, and median/MAD scores on ``test_data.csv``.

This is an exploratory calibration, not installed package code.  A fixed
one-second rolling window isolates differences between detector scores from
differences caused by window length.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stepy import detect_steps
from stepy.utils import contiguous_true_regions


CALIBRATION_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = (
    CALIBRATION_DIRECTORY / "data" / "experimental" / "test_data.csv"
)
OUTPUT_DIRECTORY = CALIBRATION_DIRECTORY / "test_data" / "effect_scores"

WINDOW_LENGTH = 100
SMOOTH_SIGMA = 2.0
THRESHOLDS = (0.5, 1.0, 1.5, 2.0, 3.0)
MINIMUM_SAMPLES_ABOVE_THRESHOLD = 6

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
GRAY = "#6B6B6B"


def main() -> None:
    """Calculate effect scores and write a comparison figure and event table."""
    data = np.genfromtxt(INPUT_PATH, delimiter=",", names=True)
    time = np.asarray(data["tv"], dtype=float)
    trace = np.asarray(data["y_lk"], dtype=float)
    sample_interval = float(np.median(np.diff(time)))

    cohen_score, mean_difference, pooled_sd = rolling_cohens_d(
        trace,
        WINDOW_LENGTH,
    )
    median_score, median_difference, pooled_mad = rolling_median_mad_effect(
        trace,
        WINDOW_LENGTH,
    )
    cohen_metric = gaussian_filter1d(np.abs(cohen_score), SMOOTH_SIGMA)
    median_metric = gaussian_filter1d(np.abs(median_score), SMOOTH_SIGMA)
    ttest = detect_steps(
        trace,
        method="ttest",
        window_length=WINDOW_LENGTH,
        threshold="otsu",
        equal_var=True,
    )

    rows = []
    rows.extend(
        _threshold_rows(
            "cohens_d",
            time,
            cohen_metric,
            cohen_score,
            mean_difference,
        )
    )
    rows.extend(
        _threshold_rows(
            "median_mad",
            time,
            median_metric,
            median_score,
            median_difference,
        )
    )

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    _plot_comparison(
        time,
        trace,
        ttest,
        cohen_metric,
        median_metric,
        sample_interval,
    )
    _write_rows(OUTPUT_DIRECTORY / "threshold_results.csv", rows)
    _write_score_summary(
        OUTPUT_DIRECTORY / "score_summary.csv",
        time,
        ttest,
        cohen_metric,
        median_metric,
        pooled_sd,
        pooled_mad,
    )
    print(f"Wrote effect-score comparison to {OUTPUT_DIRECTORY}")


def rolling_cohens_d(trace: np.ndarray, window_length: int):
    """Return signed Cohen's d for adjacent equal-length rolling windows."""
    forward, backward = _adjacent_windows(trace, window_length)
    forward_mean = np.mean(forward, axis=0)
    backward_mean = np.mean(backward, axis=0)
    difference = forward_mean - backward_mean

    forward_variance = np.var(forward, axis=0, ddof=1)
    backward_variance = np.var(backward, axis=0, ddof=1)
    pooled_sd = np.sqrt((forward_variance + backward_variance) / 2)
    score = _safe_standardize(difference, pooled_sd, trace)
    return score, difference, pooled_sd


def rolling_median_mad_effect(trace: np.ndarray, window_length: int):
    """Return a signed median difference standardized by pooled scaled MAD."""
    forward, backward = _adjacent_windows(trace, window_length)
    forward_median = np.median(forward, axis=0)
    backward_median = np.median(backward, axis=0)
    difference = forward_median - backward_median

    forward_mad = 1.4826 * np.median(
        np.abs(forward - forward_median),
        axis=0,
    )
    backward_mad = 1.4826 * np.median(
        np.abs(backward - backward_median),
        axis=0,
    )
    pooled_mad = np.sqrt((forward_mad**2 + backward_mad**2) / 2)
    score = _safe_standardize(difference, pooled_mad, trace)
    return score, difference, pooled_mad


def _adjacent_windows(trace: np.ndarray, window_length: int):
    """Construct reflected forward and backward windows at every sample."""
    padded = np.pad(trace, window_length, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        window_length,
    )[:-1]
    forward = windows[window_length:].T
    backward = windows[:-window_length].T
    return forward, backward


def _safe_standardize(
    difference: np.ndarray,
    scale: np.ndarray,
    trace: np.ndarray,
) -> np.ndarray:
    """Divide by local scale without producing NaN on zero-noise plateaus."""
    numerical_floor = np.finfo(float).eps * max(
        1.0,
        float(np.max(np.abs(trace))),
    )
    return difference / np.maximum(scale, numerical_floor)


def _threshold_rows(
    method: str,
    time: np.ndarray,
    metric: np.ndarray,
    signed_score: np.ndarray,
    difference: np.ndarray,
) -> list[dict]:
    """Summarize sustained threshold crossings and their strongest points."""
    rows = []
    for threshold in THRESHOLDS:
        regions = [
            region
            for region in contiguous_true_regions(metric > threshold)
            if region[1] - region[0] >= MINIMUM_SAMPLES_ABOVE_THRESHOLD
        ]
        if not regions:
            rows.append(
                {
                    "method": method,
                    "threshold": threshold,
                    "candidate_count": 0,
                    "candidate": "",
                    "region_start_s": "",
                    "region_stop_s": "",
                    "peak_time_s": "",
                    "peak_effect_score": "",
                    "signed_difference_lk": "",
                    "direction": "",
                }
            )
            continue

        for candidate, (start, stop) in enumerate(regions, start=1):
            peak = start + int(np.argmax(metric[start:stop]))
            rows.append(
                {
                    "method": method,
                    "threshold": threshold,
                    "candidate_count": len(regions),
                    "candidate": candidate,
                    "region_start_s": time[start],
                    "region_stop_s": time[stop - 1],
                    "peak_time_s": time[peak],
                    "peak_effect_score": metric[peak],
                    "signed_difference_lk": difference[peak],
                    "direction": "increase" if signed_score[peak] > 0 else "decrease",
                }
            )
    return rows


def _plot_comparison(
    time: np.ndarray,
    trace: np.ndarray,
    ttest,
    cohen_metric: np.ndarray,
    median_metric: np.ndarray,
    sample_interval: float,
) -> None:
    """Plot the trajectory and all three detection metrics on shared time."""
    figure, axes = plt.subplots(
        4,
        1,
        sharex=True,
        figsize=(9.0, 8.0),
        gridspec_kw={"height_ratios": [1.5, 1, 1, 1], "hspace": 0.1},
    )

    axes[0].plot(time, trace, color=GRAY, linewidth=0.55)
    axes[0].set_ylabel(r"Signal ($Lk$)")
    axes[0].set_title(
        "test_data.csv: rolling detector comparison\n"
        f"{WINDOW_LENGTH} samples = {WINDOW_LENGTH * sample_interval:.2f} s",
        loc="left",
    )

    axes[1].plot(time, ttest.metric, color=BLUE, linewidth=1)
    axes[1].axhline(
        ttest.threshold,
        color=VERMILLION,
        linestyle="--",
        linewidth=0.9,
        label=f"automatic threshold = {ttest.threshold:.2f}",
    )
    for start, stop in ttest.regions:
        axes[1].axvspan(time[start], time[stop - 1], color=BLUE, alpha=0.12)
    axes[1].set_ylabel(r"$-\log_{10}(p)$")
    axes[1].legend(loc="upper left", frameon=False)

    _plot_effect_metric(axes[2], time, cohen_metric, BLUE, "Cohen's d")
    _plot_effect_metric(
        axes[3],
        time,
        median_metric,
        GREEN,
        "Median/MAD effect",
    )
    axes[3].set_xlabel("Time (s)")

    for axis in axes:
        axis.minorticks_off()
        axis.tick_params(direction="in", top=True, right=True)
        axis.grid(axis="y", color="0.9", linewidth=0.5)

    figure.savefig(
        OUTPUT_DIRECTORY / "effect_score_comparison.png",
        dpi=220,
        bbox_inches="tight",
    )
    figure.savefig(
        OUTPUT_DIRECTORY / "effect_score_comparison.svg",
        bbox_inches="tight",
    )
    plt.close(figure)


def _plot_effect_metric(axis, time, metric, color, label) -> None:
    """Draw one absolute effect metric and its interpretable thresholds."""
    axis.plot(time, metric, color=color, linewidth=1)
    for threshold, linestyle in ((1.0, "--"), (2.0, ":"), (3.0, "-.")):
        axis.axhline(
            threshold,
            color=GRAY,
            linestyle=linestyle,
            linewidth=0.8,
            label=f"{threshold:g} noise units",
        )
    axis.set_ylabel(label)
    axis.legend(loc="upper left", frameon=False, ncol=3)


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Write the threshold-sensitivity results."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _write_score_summary(
    path: Path,
    time: np.ndarray,
    ttest,
    cohen_metric: np.ndarray,
    median_metric: np.ndarray,
    pooled_sd: np.ndarray,
    pooled_mad: np.ndarray,
) -> None:
    """Write maxima and typical local scale for quick numeric inspection."""
    rows = []
    for method, metric, scale in (
        ("ttest", ttest.metric, None),
        ("cohens_d", cohen_metric, pooled_sd),
        ("median_mad", median_metric, pooled_mad),
    ):
        peak = int(np.argmax(metric))
        rows.append(
            {
                "method": method,
                "maximum_score": metric[peak],
                "maximum_time_s": time[peak],
                "median_local_scale_lk": "" if scale is None else np.median(scale),
            }
        )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
