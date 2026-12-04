"""Compare t-test window lengths for the real ``test_data.csv`` trace."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stepy import FitSignal, step_model


CALIBRATION_DIRECTORY = Path(__file__).resolve().parent
INPUT_PATH = (
    CALIBRATION_DIRECTORY / "data" / "experimental" / "test_data.csv"
)
OUTPUT_DIRECTORY = CALIBRATION_DIRECTORY / "test_data"
WINDOW_LENGTHS = (25, 50, 100, 200)


def main() -> None:
    """Run one regional analysis for each documented window length."""
    data = np.genfromtxt(INPUT_PATH, delimiter=",", names=True)
    time = np.asarray(data["tv"], dtype=float)
    trace = np.asarray(data["y_lk"], dtype=float)
    sample_interval = float(np.median(np.diff(time)))

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(WINDOW_LENGTHS),
        2,
        figsize=(15, 3.4 * len(WINDOW_LENGTHS)),
        squeeze=False,
    )
    rows = []

    for row_index, window_length in enumerate(WINDOW_LENGTHS):
        analysis = FitSignal(time, trace, window_length=window_length)
        analysis.fit_regional(form="linear")

        _plot_detection(axes[row_index, 0], analysis, sample_interval)
        _plot_fits(axes[row_index, 1], analysis, sample_interval)
        rows.extend(_result_rows(analysis, sample_interval))

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    figure.suptitle("test_data.csv: t-test window-length comparison", y=1.002)
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIRECTORY / "window_comparison.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    _write_results(OUTPUT_DIRECTORY / "window_comparison.csv", rows)
    print(f"Wrote window comparison to {OUTPUT_DIRECTORY}")


def _plot_detection(axis, analysis: FitSignal, sample_interval: float) -> None:
    """Plot one detection metric and its selected candidate regions."""
    axis.plot(analysis.time, analysis.detection_metric, linewidth=1)
    axis.axhline(analysis.threshold, color="black", linestyle="--")
    for start, stop in analysis.regions:
        axis.axvspan(
            analysis.time[start],
            analysis.time[stop - 1],
            color="tab:orange",
            alpha=0.18,
        )
    window_seconds = analysis.window_length * sample_interval
    axis.set_title(
        f"{analysis.window_length} samples ({window_seconds:.2f} s): "
        f"{len(analysis.regions)} region(s), threshold {analysis.threshold:.2f}"
    )
    axis.set_ylabel(analysis.detection_result.metric_label)


def _plot_fits(axis, analysis: FitSignal, sample_interval: float) -> None:
    """Plot the raw trace and every regional fit for one window length."""
    axis.plot(
        analysis.time,
        analysis.trace,
        color="tab:blue",
        linewidth=0.7,
        alpha=0.55,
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
        center = params["center"].value
        width = params["sigma"].value
        axis.plot(xvalues, fitted, color="black", linewidth=2)
        axis.axvline(center, color="black", linestyle="--", alpha=0.7)
        axis.axvspan(
            center - width / 2,
            center + width / 2,
            color="tab:red",
            alpha=0.16,
        )
    axis.set_title(
        f"Regional fit using a {analysis.window_length * sample_interval:.2f} s window"
    )
    axis.set_ylabel("Signal (Lk)")


def _result_rows(analysis: FitSignal, sample_interval: float) -> list[dict]:
    """Return one comparison row per fitted candidate region."""
    rows = []
    for event, (region, output) in enumerate(
        zip(analysis.fit_regions, analysis.regional_outputs), start=1
    ):
        start, stop = region
        params = output.params
        rows.append(
            {
                "window_length_samples": analysis.window_length,
                "window_length_s": analysis.window_length * sample_interval,
                "automatic_threshold": analysis.threshold,
                "candidate_region_count": len(analysis.regions),
                "event": event,
                "region_start_s": analysis.time[start],
                "region_stop_s": analysis.time[stop - 1],
                "center_time_s": params["center"].value,
                "step_size_lk": params["amplitude"].value,
                "width_s": params["sigma"].value,
                "reduced_chi_square": output.redchi,
                "success": bool(output.success),
            }
        )
    if not rows:
        rows.append(
            {
                "window_length_samples": analysis.window_length,
                "window_length_s": analysis.window_length * sample_interval,
                "automatic_threshold": analysis.threshold,
                "candidate_region_count": 0,
                "event": "",
                "region_start_s": "",
                "region_stop_s": "",
                "center_time_s": "",
                "step_size_lk": "",
                "width_s": "",
                "reduced_chi_square": "",
                "success": "",
            }
        )
    return rows


def _write_results(path: Path, rows: list[dict]) -> None:
    """Write the uniform comparison rows to CSV."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
