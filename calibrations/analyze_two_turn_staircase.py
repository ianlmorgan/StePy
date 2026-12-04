"""Analyze the experimental two-turn staircase calibration trajectory.

The script intentionally fixes one documented analysis configuration rather
than searching parameter combinations. It writes tabular results and figures
outside the installable package so the calibration can be reviewed and rerun
without becoming package data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stepy import FitSignal, global_step_model, step_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = (
    CALIBRATION_DIRECTORY
    / "data"
    / "experimental"
    / "two_turn_staircase.csv"
)
OUTPUT_DIRECTORY = CALIBRATION_DIRECTORY / "two_turn_staircase"

SIGNAL_COLUMN = "y_deltaLk"
WINDOW_LENGTH = 100
STEP_FORM = "linear"


def main() -> None:
    """Run detection, regional fitting, and global refinement once."""
    time, trace = _load_trajectory(INPUT_PATH, SIGNAL_COLUMN)
    analysis = FitSignal(time, trace, window_length=WINDOW_LENGTH)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    detection_rows = _detection_rows(analysis)
    _write_csv(OUTPUT_DIRECTORY / "detection_regions.csv", detection_rows)
    _plot_detection(analysis, OUTPUT_DIRECTORY / "detection.png")

    analysis.fit_regional(form=STEP_FORM)
    regional_rows = _regional_rows(analysis)
    _write_csv(OUTPUT_DIRECTORY / "regional_fit_results.csv", regional_rows)
    _plot_regional_fits(analysis, OUTPUT_DIRECTORY / "regional_fits.png")

    analysis.refine_global()
    global_rows = _global_rows(analysis)
    _write_csv(OUTPUT_DIRECTORY / "global_fit_results.csv", global_rows)
    _plot_global_fit(analysis, OUTPUT_DIRECTORY / "global_fit.png")

    summary = _summary(analysis, time, trace, regional_rows)
    with (OUTPUT_DIRECTORY / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    print(f"Wrote calibration results to {OUTPUT_DIRECTORY}")


def _load_trajectory(path: Path, signal_column: str) -> tuple[np.ndarray, np.ndarray]:
    """Load finite time and signal columns from the calibration CSV file."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.dtype.names is None:
        raise ValueError(f"Calibration file has no named columns: {path}")
    required = {"time_s", signal_column}
    missing = required.difference(data.dtype.names)
    if missing:
        raise ValueError(f"Calibration file is missing columns: {sorted(missing)}")

    time = np.asarray(data["time_s"], dtype=float)
    trace = np.asarray(data[signal_column], dtype=float)
    finite = np.isfinite(time) & np.isfinite(trace)
    if not np.all(finite):
        time = time[finite]
        trace = trace[finite]
    return time, trace


def _detection_rows(analysis: FitSignal) -> list[dict[str, int | float]]:
    """Create one row of detection diagnostics for each candidate region."""
    rows = []
    for event, (start, stop) in enumerate(analysis.regions, start=1):
        peak = start + int(
            np.nanargmax(analysis.detection_metric[start:stop])
        )
        rows.append(
            {
                "event": event,
                "start_index": int(start),
                "stop_index": int(stop),
                "start_time_s": float(analysis.time[start]),
                "stop_time_s": float(analysis.time[stop - 1]),
                "peak_index": int(peak),
                "peak_time_s": float(analysis.time[peak]),
                "peak_metric": float(analysis.detection_metric[peak]),
                "mean_difference_deltaLk": float(analysis.differences[peak]),
            }
        )
    return rows


def _regional_rows(analysis: FitSignal) -> list[dict[str, int | float | bool]]:
    """Create one row for each independently fitted transition."""
    rows = []
    for event, (region, output) in enumerate(
        zip(analysis.fit_regions, analysis.regional_outputs), start=1
    ):
        params = output.params
        start, stop = region
        rows.append(
            {
                "event": event,
                "region_start_index": int(start),
                "region_stop_index": int(stop),
                "region_start_time_s": float(analysis.time[start]),
                "region_stop_time_s": float(analysis.time[stop - 1]),
                "baseline_deltaLk": float(params["baseline"].value),
                "step_size_deltaLk": float(params["amplitude"].value),
                "center_time_s": float(params["center"].value),
                "width_s": float(params["sigma"].value),
                "success": bool(output.success),
                "chi_square": float(output.chisqr),
                "reduced_chi_square": float(output.redchi),
            }
        )
    return rows


def _global_rows(analysis: FitSignal) -> list[dict[str, int | float]]:
    """Create one row for each transition in the globally refined model."""
    params = analysis.global_output.params
    rows = []
    for index in range(analysis.nsteps):
        rows.append(
            {
                "event": index + 1,
                "global_baseline_deltaLk": float(params["baseline"].value),
                "step_size_deltaLk": float(params[f"s{index}_amplitude"].value),
                "center_time_s": float(params[f"s{index}_center"].value),
                "width_s": float(params[f"s{index}_sigma"].value),
                "global_chi_square": float(analysis.global_output.chisqr),
                "global_reduced_chi_square": float(analysis.global_output.redchi),
            }
        )
    return rows


def _summary(
    analysis: FitSignal,
    time: np.ndarray,
    trace: np.ndarray,
    regional_rows: list[dict[str, int | float | bool]],
) -> dict[str, object]:
    """Collect analysis settings and fit status in a machine-readable summary."""
    return {
        "input_file": str(INPUT_PATH.relative_to(REPOSITORY_ROOT)),
        "signal_column": SIGNAL_COLUMN,
        "sample_count": int(trace.size),
        "time_start_s": float(time[0]),
        "time_stop_s": float(time[-1]),
        "median_sample_interval_s": float(np.median(np.diff(time))),
        "detection_method": "ttest",
        "window_length_samples": WINDOW_LENGTH,
        "automatic_threshold": float(analysis.threshold),
        "candidate_region_count": int(len(analysis.regions)),
        "step_form": STEP_FORM,
        "regional_fit_count": int(analysis.nsteps),
        "regional_fits_successful": bool(
            all(bool(row["success"]) for row in regional_rows)
        ),
        "global_fit_successful": bool(analysis.global_output.success),
        "global_reduced_chi_square": float(analysis.global_output.redchi),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a non-empty collection of uniform dictionaries to CSV."""
    if not rows:
        raise ValueError(f"No rows were generated for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _plot_detection(analysis: FitSignal, path: Path) -> None:
    """Plot the raw trajectory and t-test detection metric."""
    figure, axes = plt.subplots(
        2,
        sharex=True,
        figsize=(11, 6),
        gridspec_kw={"height_ratios": [1, 2], "hspace": 0.08},
    )
    axes[0].plot(
        analysis.time,
        analysis.detection_metric,
        color="tab:blue",
        linewidth=1,
    )
    axes[0].axhline(
        analysis.threshold,
        color="black",
        linestyle="--",
        label=f"threshold = {analysis.threshold:.2f}",
    )
    axes[1].plot(analysis.time, analysis.trace, color="0.35", linewidth=0.7)

    for event, (start, stop) in enumerate(analysis.regions, start=1):
        left = analysis.time[start]
        right = analysis.time[stop - 1]
        axes[0].axvspan(left, right, color="tab:orange", alpha=0.18)
        axes[1].axvspan(left, right, color="tab:orange", alpha=0.18)
        axes[1].text(
            (left + right) / 2,
            axes[1].get_ylim()[1],
            str(event),
            ha="center",
            va="top",
        )

    axes[0].set_ylabel(analysis.detection_result.metric_label)
    axes[0].legend(loc="upper left")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"Signal ($\Delta Lk$)")
    figure.suptitle("Two-turn staircase: detected candidate regions")
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_regional_fits(analysis: FitSignal, path: Path) -> None:
    """Plot every independently fitted regional transition."""
    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(
        analysis.time,
        analysis.trace,
        color="0.6",
        linewidth=0.7,
        label="experimental trace",
    )
    for event, (xvalues, output) in enumerate(
        zip(analysis.xdata, analysis.regional_outputs), start=1
    ):
        params = output.params
        fitted = step_model(
            xvalues,
            baseline=params["baseline"].value,
            amplitude=params["amplitude"].value,
            center=params["center"].value,
            sigma=params["sigma"].value,
            form=analysis.form,
        )
        label = "regional fits" if event == 1 else None
        axis.plot(xvalues, fitted, color="tab:red", linewidth=2, label=label)
        axis.axvline(params["center"].value, color="tab:red", alpha=0.35)
        axis.text(
            params["center"].value,
            params["baseline"].value + params["amplitude"].value,
            str(event),
            color="tab:red",
            ha="center",
            va="bottom",
        )

    axis.set_xlabel("Time (s)")
    axis.set_ylabel(r"Signal ($\Delta Lk$)")
    axis.set_title("Two-turn staircase: independent regional fits")
    axis.legend(loc="upper left")
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_global_fit(analysis: FitSignal, path: Path) -> None:
    """Plot the continuous globally refined additive-step model."""
    fitted = global_step_model(
        analysis.time,
        analysis.global_output.params,
        analysis.nsteps,
        analysis.form,
    )
    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(
        analysis.time,
        analysis.trace,
        color="0.65",
        linewidth=0.7,
        label="experimental trace",
    )
    axis.plot(
        analysis.time,
        fitted,
        color="tab:blue",
        linewidth=2,
        label="global fit",
    )

    params = analysis.global_output.params
    for index in range(analysis.nsteps):
        center = params[f"s{index}_center"].value
        width = params[f"s{index}_sigma"].value
        axis.axvline(center, color="tab:blue", alpha=0.3)
        axis.axvspan(
            center - width / 2,
            center + width / 2,
            color="tab:red",
            alpha=0.15,
        )

    axis.set_xlabel("Time (s)")
    axis.set_ylabel(r"Signal ($\Delta Lk$)")
    axis.set_title("Two-turn staircase: global additive-step refinement")
    axis.legend(loc="upper left")
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
