"""Test close-step detection across window lengths and separation ratios.

Every trace contains two equal abrupt upward steps. Detector window length and
the distance between the true steps are varied independently through their
dimensionless ratio. Valley splitting is enabled for every method so the
benchmark tests the current public defaults rather than segmentation policy.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stepy import rolling_mean_effect, rolling_median_effect, rolling_ttest
from stepy.detection import (
    otsu_threshold,
    select_effect_regions,
    select_ttest_regions,
)
from stepy.simulation import simulate_trace


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "results" / "step_separation"
SUMMARY_PATH = OUTPUT_DIRECTORY / "step_separation_summary.csv"
EXAMPLE_PLOT = OUTPUT_DIRECTORY / "step_separation_examples.png"
OUTCOME_PLOT = OUTPUT_DIRECTORY / "step_separation_outcomes.png"
QUALITY_PLOT = OUTPUT_DIRECTORY / "step_separation_quality.png"

DEFAULT_REPLICATES = 400
BOOTSTRAP_SAMPLES = 1_000
BASE_SEED = 577_215
WINDOW_LENGTHS = (25, 50, 100, 200)
SEPARATION_RATIOS = (0.5, 1.0, 1.5, 2.0)
DT = 0.01
DURATION = 10.0
NOISE_STD = 1.0
STEP_SIZE = 2.0
EFFECT_THRESHOLD = 1.0
EFFECT_SUPPORT_THRESHOLD = 0.5
TTEST_THRESHOLD = 5.0
OTSU_MIN_THRESHOLD = 5.0

METHODS = (
    "mean_effect",
    "median_effect",
    "ttest_fixed",
    "ttest_otsu",
)
METHOD_LABELS = {
    "mean_effect": "Mean effect (1.0)",
    "median_effect": "Median effect (1.0)",
    "ttest_fixed": r"T-test ($-\log_{10}(p)=5$)",
    "ttest_otsu": "T-test (guarded Otsu)",
}
WINDOW_COLORS = {
    25: "#0072B2",
    50: "#009E73",
    100: "#E69F00",
    200: "#CC79A7",
}
OUTCOMES = ("both_resolved", "merged", "one_caught", "both_missed")


@dataclass(frozen=True)
class DetectionView:
    """Minimal detector output required for close-pair classification."""

    metric: np.ndarray
    regions: np.ndarray


@dataclass(frozen=True)
class TraceMetrics:
    """Mutually exclusive pair outcome and secondary quality measurements."""

    outcome: str
    extra_regions: int
    timing_errors_s: tuple[float, ...]


@dataclass
class Aggregate:
    """Trace-level results retained for confidence intervals."""

    traces: list[TraceMetrics] = field(default_factory=list)


def main() -> None:
    """Run the seeded benchmark or redraw figures from its summary CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates",
        type=int,
        default=DEFAULT_REPLICATES,
        help="independent traces per window-ratio pair (default: 400)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="redraw figures from the existing summary CSV",
    )
    arguments = parser.parse_args()
    if arguments.replicates < 1:
        parser.error("--replicates must be positive")

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    _plot_examples()
    if arguments.plot_only:
        _plot_results(_read_summary())
        _print_outputs()
        return

    aggregates = _run_benchmark(arguments.replicates)
    rows = _summarize(aggregates, arguments.replicates)
    _write_summary(rows)
    _plot_results(rows)
    _print_outputs()


def _run_benchmark(
    replicates: int,
) -> dict[tuple[int, float, str], Aggregate]:
    """Stream every simulated trace through all detector configurations."""
    aggregates = {
        (window_length, ratio, method): Aggregate()
        for window_length in WINDOW_LENGTHS
        for ratio in SEPARATION_RATIOS
        for method in METHODS
    }
    total_cases = len(WINDOW_LENGTHS) * len(SEPARATION_RATIOS)
    case_index = 0
    for window_index, window_length in enumerate(WINDOW_LENGTHS):
        for ratio_index, ratio in enumerate(SEPARATION_RATIOS):
            case_index += 1
            print(
                f"Case {case_index}/{total_cases}: W={window_length}, "
                f"separation={ratio:g} W",
                flush=True,
            )
            step_times = _step_times(window_length, ratio)
            truth_indexes = np.rint(np.asarray(step_times) / DT).astype(int)
            for replicate in range(replicates):
                simulation = _simulate(
                    window_length,
                    ratio,
                    window_index,
                    ratio_index,
                    replicate,
                )
                for method, view in _detect_all(
                    simulation.trace,
                    window_length,
                ).items():
                    metrics = _classify_trace(
                        view,
                        truth_indexes,
                        simulation.time,
                    )
                    aggregates[(window_length, ratio, method)].traces.append(metrics)
    return aggregates


def _step_times(window_length: int, ratio: float) -> tuple[float, float]:
    """Return two step times centered in the trace at the requested spacing."""
    separation_s = ratio * window_length * DT
    return (DURATION / 2 - separation_s / 2, DURATION / 2 + separation_s / 2)


def _simulate(
    window_length: int,
    ratio: float,
    window_index: int,
    ratio_index: int,
    replicate: int,
):
    """Generate one deterministic close-pair trace."""
    seed = BASE_SEED + window_index * 100_000 + ratio_index * 10_000 + replicate
    return simulate_trace(
        duration=DURATION,
        dt=DT,
        step_times=_step_times(window_length, ratio),
        step_sizes=(STEP_SIZE, STEP_SIZE),
        noise_std=NOISE_STD,
        noise_seed=seed,
    )


def _detect_all(trace: np.ndarray, window_length: int) -> dict[str, DetectionView]:
    """Calculate each rolling score once and apply current split-region defaults."""
    mean_score, mean_difference, _ = rolling_mean_effect(
        trace,
        window_length=window_length,
    )
    median_score, median_difference, _ = rolling_median_effect(
        trace,
        window_length=window_length,
    )
    _, pvalue, ttest_difference = rolling_ttest(
        trace,
        window_length=window_length,
        equal_var=True,
    )
    mean_metric = np.abs(mean_score)
    median_metric = np.abs(median_score)
    with np.errstate(divide="ignore", invalid="ignore"):
        ttest_metric = -np.log10(pvalue)
    guarded_otsu = max(float(otsu_threshold(ttest_metric)), OTSU_MIN_THRESHOLD)

    return {
        "mean_effect": DetectionView(
            metric=mean_metric,
            regions=select_effect_regions(
                mean_metric,
                mean_difference,
                window_length=window_length,
                threshold=EFFECT_THRESHOLD,
                support_threshold=EFFECT_SUPPORT_THRESHOLD,
                split_regions=True,
            ),
        ),
        "median_effect": DetectionView(
            metric=median_metric,
            regions=select_effect_regions(
                median_metric,
                median_difference,
                window_length=window_length,
                threshold=EFFECT_THRESHOLD,
                support_threshold=EFFECT_SUPPORT_THRESHOLD,
                split_regions=True,
            ),
        ),
        "ttest_fixed": DetectionView(
            metric=ttest_metric,
            regions=select_ttest_regions(
                ttest_metric,
                ttest_difference,
                window_length=window_length,
                threshold=TTEST_THRESHOLD,
                split_regions=True,
            ),
        ),
        "ttest_otsu": DetectionView(
            metric=ttest_metric,
            regions=select_ttest_regions(
                ttest_metric,
                ttest_difference,
                window_length=window_length,
                threshold=guarded_otsu,
                split_regions=True,
            ),
        ),
    }


def _classify_trace(
    view: DetectionView,
    truth_indexes: np.ndarray,
    time: np.ndarray,
) -> TraceMetrics:
    """Classify pair resolution and measure unmatched regions and timing."""
    containing_regions = []
    for truth_index in truth_indexes:
        matches = np.flatnonzero(
            (view.regions[:, 0] <= truth_index) & (truth_index < view.regions[:, 1])
        )
        containing_regions.append(int(matches[0]) if matches.size else None)

    covered = sum(region is not None for region in containing_regions)
    associated_regions = {region for region in containing_regions if region is not None}
    if covered == 2:
        outcome = (
            "merged"
            if containing_regions[0] == containing_regions[1]
            else "both_resolved"
        )
    elif covered == 1:
        outcome = "one_caught"
    else:
        outcome = "both_missed"

    timing_errors = []
    region_event_counts = {
        region: containing_regions.count(region) for region in associated_regions
    }
    for truth_index, region_index in zip(truth_indexes, containing_regions):
        if region_index is not None and region_event_counts[region_index] == 1:
            start, stop = view.regions[region_index]
            changepoint = start + int(np.argmax(view.metric[start:stop]))
            timing_errors.append(abs(time[changepoint] - time[truth_index]))

    return TraceMetrics(
        outcome=outcome,
        extra_regions=len(view.regions) - len(associated_regions),
        timing_errors_s=tuple(float(error) for error in timing_errors),
    )


def _summarize(aggregates, replicates: int) -> list[dict]:
    """Calculate outcome rates and trace-clustered quality intervals."""
    rows = []
    for window_index, window_length in enumerate(WINDOW_LENGTHS):
        for ratio_index, ratio in enumerate(SEPARATION_RATIOS):
            for method_index, method in enumerate(METHODS):
                traces = aggregates[(window_length, ratio, method)].traces
                seed = (
                    BASE_SEED
                    + 80_000_000
                    + window_index * 10_000
                    + ratio_index * 100
                    + method_index
                )
                row = {
                    "window_length": window_length,
                    "window_duration_s": window_length * DT,
                    "separation_ratio": ratio,
                    "separation_s": ratio * window_length * DT,
                    "method": method,
                    "replicates": replicates,
                }
                for outcome in OUTCOMES:
                    successes = sum(trace.outcome == outcome for trace in traces)
                    estimate, low, high = _wilson_interval(successes, replicates)
                    row[f"{outcome}_rate"] = estimate
                    row[f"{outcome}_ci_low"] = low
                    row[f"{outcome}_ci_high"] = high

                extra_regions = np.asarray(
                    [trace.extra_regions for trace in traces],
                    dtype=float,
                )
                extra_mean, extra_low, extra_high = _bootstrap_mean(
                    extra_regions,
                    seed,
                )
                row["extra_regions_per_trace"] = extra_mean
                row["extra_regions_ci_low"] = extra_low
                row["extra_regions_ci_high"] = extra_high
                row.update(
                    _timing_summary(
                        traces,
                        window_length,
                        seed + 1,
                    )
                )
                rows.append(row)
    return rows


def _wilson_interval(successes: int, total: int) -> tuple[float, float, float]:
    """Return a proportion and its 95% Wilson confidence interval."""
    proportion = successes / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return proportion, center - half_width, center + half_width


def _bootstrap_mean(values: np.ndarray, seed: int) -> tuple[float, float, float]:
    """Return a trace-level mean and percentile bootstrap interval."""
    random = np.random.default_rng(seed)
    indexes = random.integers(
        0,
        values.size,
        size=(BOOTSTRAP_SAMPLES, values.size),
    )
    means = values[indexes].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


def _timing_summary(
    traces: list[TraceMetrics],
    window_length: int,
    seed: int,
) -> dict:
    """Bootstrap timing MAE as a ratio of trace-level sums and counts."""
    error_sums = np.asarray(
        [sum(trace.timing_errors_s) for trace in traces],
        dtype=float,
    )
    error_counts = np.asarray(
        [len(trace.timing_errors_s) for trace in traces],
        dtype=float,
    )
    if error_counts.sum() == 0:
        return {
            "timing_mae_s": "",
            "timing_mae_ci_low": "",
            "timing_mae_ci_high": "",
            "timing_mae_windows": "",
        }
    random = np.random.default_rng(seed)
    indexes = random.integers(
        0,
        len(traces),
        size=(BOOTSTRAP_SAMPLES, len(traces)),
    )
    sampled_counts = error_counts[indexes].sum(axis=1)
    sampled_sums = error_sums[indexes].sum(axis=1)
    valid = sampled_counts > 0
    bootstrap_means = sampled_sums[valid] / sampled_counts[valid]
    estimate = error_sums.sum() / error_counts.sum()
    low, high = np.quantile(bootstrap_means, (0.025, 0.975))
    return {
        "timing_mae_s": float(estimate),
        "timing_mae_ci_low": float(low),
        "timing_mae_ci_high": float(high),
        "timing_mae_windows": float(estimate / (window_length * DT)),
    }


def _write_summary(rows: list[dict]) -> None:
    """Write the complete window-by-separation summary table."""
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _read_summary() -> list[dict]:
    """Read an existing summary for plot-only regeneration."""
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Run the benchmark before using --plot-only: {SUMMARY_PATH}"
        )
    with SUMMARY_PATH.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _plot_examples() -> None:
    """Plot ratio-one close pairs for every tested detector window."""
    ratio = 1.0
    figure, axes = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
    for window_index, (axis, window_length) in enumerate(zip(axes, WINDOW_LENGTHS)):
        ratio_index = SEPARATION_RATIOS.index(ratio)
        simulation = _simulate(
            window_length,
            ratio,
            window_index,
            ratio_index,
            replicate=0,
        )
        window_duration = window_length * DT
        first_step, second_step = simulation.step_times
        axis.plot(
            simulation.time,
            simulation.trace,
            color="#A7A9AC",
            linewidth=0.5,
            alpha=0.75,
            label="Noisy trace",
        )
        axis.plot(
            simulation.time,
            simulation.clean_trace,
            color="#0072B2",
            linewidth=1.5,
            label="Ground truth",
        )
        for index, step_time in enumerate(simulation.step_times):
            axis.axvline(
                step_time,
                color="#D55E00",
                linewidth=0.9,
                label="True transition" if index == 0 else None,
            )
        axis.set_xlim(
            first_step - 1.5 * window_duration,
            second_step + 1.5 * window_duration,
        )
        axis.set_title(
            f"W = {window_length} samples ({window_duration:g} s)",
            loc="left",
            fontsize=9,
        )
        axis.set_xlabel("Time (s)")
        axis.tick_params(direction="in", top=True, right=True)
        axis.minorticks_off()
        axis.grid(axis="y", color="0.9", linewidth=0.5)
    axes[0].set_ylabel("Signal")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=False,
    )
    figure.savefig(EXAMPLE_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _plot_results(rows: list[dict]) -> None:
    """Write mutually exclusive outcome rates and secondary quality plots."""
    _plot_outcomes(rows)
    _plot_quality(rows)


def _plot_outcomes(rows: list[dict]) -> None:
    """Plot resolved, merged, partial, and missed pair rates."""
    outcome_labels = {
        "both_resolved": "Both resolved",
        "merged": "Both caught, merged",
        "one_caught": "Only one caught",
        "both_missed": "Both missed",
    }
    figure, axes = plt.subplots(
        len(OUTCOMES),
        len(METHODS),
        figsize=(14, 10.5),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    for column, method in enumerate(METHODS):
        for row_index, outcome in enumerate(OUTCOMES):
            axis = axes[row_index, column]
            for window_length in WINDOW_LENGTHS:
                selected = _selected_rows(rows, method, window_length)
                axis.plot(
                    [float(row["separation_ratio"]) for row in selected],
                    [float(row[f"{outcome}_rate"]) for row in selected],
                    color=WINDOW_COLORS[window_length],
                    marker="o",
                    label=f"W={window_length}",
                )
            if row_index == 0:
                axis.set_title(METHOD_LABELS[method])
            if column == 0:
                axis.set_ylabel(outcome_labels[outcome])
            axis.set_ylim(-0.02, 1.02)
            axis.tick_params(direction="in", top=True, right=True)
            axis.grid(alpha=0.2, linewidth=0.6)
    for axis in axes[-1, :]:
        axis.set_xlabel("Step separation / window length")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=len(WINDOW_LENGTHS),
        frameon=False,
    )
    figure.savefig(OUTCOME_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _plot_quality(rows: list[dict]) -> None:
    """Plot unmatched regions and timing error normalized by window duration."""
    metrics = (
        ("extra_regions_per_trace", "Extra regions / trace"),
        ("timing_mae_windows", "Timing MAE / window duration"),
    )
    figure, axes = plt.subplots(
        len(metrics),
        len(METHODS),
        figsize=(14, 6.5),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    for column, method in enumerate(METHODS):
        for row_index, (metric, label) in enumerate(metrics):
            axis = axes[row_index, column]
            for window_length in WINDOW_LENGTHS:
                selected = _selected_rows(rows, method, window_length)
                axis.plot(
                    [float(row["separation_ratio"]) for row in selected],
                    [_row_float(row[metric]) for row in selected],
                    color=WINDOW_COLORS[window_length],
                    marker="o",
                    label=f"W={window_length}",
                )
            if row_index == 0:
                axis.set_title(METHOD_LABELS[method])
            if column == 0:
                axis.set_ylabel(label)
            axis.tick_params(direction="in", top=True, right=True)
            axis.grid(alpha=0.2, linewidth=0.6)
    for axis in axes[-1, :]:
        axis.set_xlabel("Step separation / window length")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=len(WINDOW_LENGTHS),
        frameon=False,
    )
    figure.savefig(QUALITY_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _selected_rows(rows, method: str, window_length: int) -> list[dict]:
    """Return one method-window series in increasing ratio order."""
    selected = [
        row
        for row in rows
        if row["method"] == method and int(row["window_length"]) == window_length
    ]
    return sorted(selected, key=lambda row: float(row["separation_ratio"]))


def _row_float(value) -> float:
    """Convert CSV or in-memory metric values to plotting floats."""
    if value in ("", None):
        return np.nan
    return float(value)


def _print_outputs() -> None:
    """Report generated result locations."""
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Simulation examples: {EXAMPLE_PLOT}")
    print(f"Outcome figure: {OUTCOME_PLOT}")
    print(f"Quality figure: {QUALITY_PLOT}")


if __name__ == "__main__":
    main()
