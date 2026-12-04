"""Reproducible, memory-bounded threshold benchmarks for StePy detectors.

Trajectories are generated from fixed parameters and seeds, scored one at a
time, and immediately discarded. Only aggregate statistics, one composite
example plot, and two threshold-sweep plots are written to disk. Valley
splitting is enabled consistently for every detector so that the comparison
isolates the score and threshold rather than the region-processing policy.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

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
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "results" / "detector_thresholds"
EXAMPLE_PLOT = OUTPUT_DIRECTORY / "simulation_examples.png"
EFFECT_SWEEP_PLOT = OUTPUT_DIRECTORY / "effect_threshold_sweeps.png"
TTEST_SWEEP_PLOT = OUTPUT_DIRECTORY / "ttest_threshold_sweeps.png"
OLD_SWEEP_PLOT = OUTPUT_DIRECTORY / "threshold_sweeps.png"
SUMMARY_PATH = OUTPUT_DIRECTORY / "benchmark_summary.csv"

DEFAULT_REPLICATES = 400
BOOTSTRAP_SAMPLES = 1_000
WINDOW_LENGTH = 100
MATCH_TOLERANCE_S = 0.5
BASE_SEED = 1729
SPLIT_REGIONS = True
OTSU_MIN_THRESHOLD = 5.0

METHOD_COLORS = {
    "mean_effect": "#0072B2",
    "median_effect": "#009E73",
    "ttest": "#D55E00",
}
EFFECT_THRESHOLDS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
TTEST_THRESHOLDS = ("guarded_otsu", 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)


@dataclass(frozen=True)
class Scenario:
    """Parameters defining one reproducible benchmark simulation class."""

    name: str
    description: str
    step_times: tuple[float, ...]
    step_sizes: tuple[float, ...] | float
    step_widths: tuple[float, ...] | float = 0.0
    noise_std: float = 1.0
    duration: float = 10.0
    dt: float = 0.01
    outlier_count: int = 0
    outlier_size: float = 0.0


@dataclass
class Aggregate:
    """Small per-trace counters retained for clustered confidence intervals."""

    matched: list[int] = field(default_factory=list)
    detected: list[int] = field(default_factory=list)
    truth: list[int] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    runtimes_ms: list[float] = field(default_factory=list)
    thresholds: list[float] = field(default_factory=list)


SCENARIOS = (
    Scenario(
        name="null_noise",
        description="Gaussian noise without a step",
        step_times=(),
        step_sizes=(),
    ),
    Scenario(
        name="single_abrupt",
        description="Single instantaneous upward step",
        step_times=(5.0,),
        step_sizes=(2.0,),
    ),
    Scenario(
        name="single_gradual",
        description="Single upward change over one second",
        step_times=(5.0,),
        step_sizes=(2.0,),
        step_widths=(1.0,),
    ),
    Scenario(
        name="multiple_up",
        description="Three separated upward steps",
        step_times=(2.0, 5.0, 8.0),
        step_sizes=(2.0, 1.5, 2.0),
    ),
    Scenario(
        name="multiple_up_down",
        description="Separated upward and downward steps",
        step_times=(2.0, 5.0, 8.0),
        step_sizes=(2.0, -1.5, 2.0),
    ),
    Scenario(
        name="multiple_gradual_up",
        description="Upward transitions with different widths",
        step_times=(2.0, 5.0, 8.0),
        step_sizes=(2.0, 1.5, 2.0),
        step_widths=(0.25, 1.0, 0.5),
    ),
    Scenario(
        name="multiple_gradual_up_down",
        description="Mixed-direction transitions with different widths",
        step_times=(2.0, 5.0, 8.0),
        step_sizes=(2.0, -1.5, 2.0),
        step_widths=(0.25, 1.0, 0.5),
    ),
    Scenario(
        name="close_up_steps",
        description="Two upward steps separated by one detector window",
        step_times=(4.5, 5.5),
        step_sizes=(2.0, 2.0),
    ),
    Scenario(
        name="low_snr",
        description="Single step equal to the noise standard deviation",
        step_times=(5.0,),
        step_sizes=(1.0,),
    ),
    Scenario(
        name="outlier_contamination",
        description="Single step plus sparse large measurement spikes",
        step_times=(5.0,),
        step_sizes=(2.0,),
        noise_std=0.7,
        outlier_count=4,
        outlier_size=8.0,
    ),
)


def main() -> None:
    """Generate examples and run threshold sweeps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates",
        type=int,
        default=DEFAULT_REPLICATES,
        help="independent traces per scenario (default: 400)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="regenerate threshold figures from the existing summary CSV",
    )
    arguments = parser.parse_args()
    if arguments.replicates < 1:
        parser.error("--replicates must be positive")

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    if arguments.plot_only:
        rows = _read_summary()
        _plot_sweeps(rows)
        print(f"Wrote effect threshold sweeps to {EFFECT_SWEEP_PLOT}")
        print(f"Wrote t-test threshold sweeps to {TTEST_SWEEP_PLOT}")
        return

    _plot_examples()
    aggregates = _run_benchmark(arguments.replicates)
    rows = _summarize(aggregates, arguments.replicates)
    _write_summary(rows)
    _plot_sweeps(rows)
    print(f"Wrote simulation examples to {EXAMPLE_PLOT}")
    print(f"Wrote effect threshold sweeps to {EFFECT_SWEEP_PLOT}")
    print(f"Wrote t-test threshold sweeps to {TTEST_SWEEP_PLOT}")
    print(f"Wrote benchmark summary to {SUMMARY_PATH}")


def _simulate(scenario: Scenario, replicate: int):
    """Generate one scenario using deterministic noise and outlier seeds."""
    scenario_index = SCENARIOS.index(scenario)
    seed = BASE_SEED + scenario_index * 10_000 + replicate
    simulation = simulate_trace(
        duration=scenario.duration,
        dt=scenario.dt,
        step_times=scenario.step_times,
        step_sizes=scenario.step_sizes,
        step_widths=scenario.step_widths,
        noise_std=scenario.noise_std,
        noise_seed=seed,
    )
    if scenario.outlier_count == 0:
        return simulation

    generator = np.random.default_rng(seed + 5_000_000)
    indexes = generator.choice(
        simulation.trace.size,
        size=scenario.outlier_count,
        replace=False,
    )
    signs = generator.choice((-1.0, 1.0), size=scenario.outlier_count)
    trace = simulation.trace.copy()
    trace[indexes] += signs * scenario.outlier_size
    return replace(simulation, trace=trace)


def _plot_examples() -> None:
    """Save one compact panel for each simulation class."""
    figure, axes = plt.subplots(
        5,
        2,
        figsize=(10, 10),
        sharex=True,
        constrained_layout=True,
    )
    for axis, scenario in zip(axes.flat, SCENARIOS):
        simulation = _simulate(scenario, replicate=0)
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
        for step_time in simulation.step_times:
            axis.axvline(step_time, color="#D55E00", linewidth=0.7, alpha=0.8)
        axis.set_title(
            f"{scenario.name}: {scenario.description}",
            loc="left",
            fontsize=8.5,
        )
        axis.set_ylabel("Signal")
        axis.minorticks_off()
        axis.tick_params(direction="in", top=True, right=True)
        axis.grid(axis="y", color="0.9", linewidth=0.5)

    for axis in axes.flat[len(SCENARIOS) :]:
        axis.set_visible(False)
    for axis in axes[-1]:
        if axis.get_visible():
            axis.set_xlabel("Time (s)")
    axes[0, 0].legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    figure.savefig(EXAMPLE_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _run_benchmark(replicates: int) -> dict[tuple[str, str, str], Aggregate]:
    """Stream simulations and retain only per-trace evaluation counters."""
    aggregates = _empty_aggregates()
    for scenario_index, scenario in enumerate(SCENARIOS, start=1):
        print(f"Scenario {scenario_index}/{len(SCENARIOS)}: {scenario.name}")
        for replicate in range(replicates):
            simulation = _simulate(scenario, replicate)
            _evaluate_effect_method(
                simulation,
                scenario.name,
                "mean_effect",
                rolling_mean_effect,
                aggregates,
            )
            _evaluate_effect_method(
                simulation,
                scenario.name,
                "median_effect",
                rolling_median_effect,
                aggregates,
            )
            _evaluate_ttest(simulation, scenario.name, aggregates)
    return aggregates


def _empty_aggregates() -> dict[tuple[str, str, str], Aggregate]:
    """Create an accumulator for every scenario, method, and threshold."""
    aggregates = {}
    for scenario in SCENARIOS:
        for method in ("mean_effect", "median_effect"):
            for threshold in EFFECT_THRESHOLDS:
                aggregates[(scenario.name, method, str(threshold))] = Aggregate()
        for threshold in TTEST_THRESHOLDS:
            aggregates[(scenario.name, "ttest", str(threshold))] = Aggregate()
    return aggregates


def _evaluate_effect_method(
    simulation,
    scenario_name,
    method,
    scoring_function,
    aggregates,
) -> None:
    """Score one trace once, then reuse it across effect thresholds."""
    start = perf_counter()
    score, differences, _ = scoring_function(
        simulation.trace,
        window_length=WINDOW_LENGTH,
    )
    scoring_ms = 1000 * (perf_counter() - start)
    metric = np.abs(score)

    for threshold in EFFECT_THRESHOLDS:
        selection_start = perf_counter()
        regions = select_effect_regions(
            metric,
            differences,
            window_length=WINDOW_LENGTH,
            threshold=threshold,
            support_threshold=min(0.5, threshold),
            split_regions=SPLIT_REGIONS,
        )
        runtime_ms = scoring_ms + 1000 * (perf_counter() - selection_start)
        _record_result(
            aggregates[(scenario_name, method, str(threshold))],
            simulation,
            metric,
            regions,
            runtime_ms,
            threshold,
        )


def _evaluate_ttest(simulation, scenario_name, aggregates) -> None:
    """Score one trace once, then reuse it across fixed and automatic cutoffs."""
    start = perf_counter()
    _, pvalue, differences = rolling_ttest(
        simulation.trace,
        window_length=WINDOW_LENGTH,
        equal_var=True,
    )
    scoring_ms = 1000 * (perf_counter() - start)
    with np.errstate(divide="ignore", invalid="ignore"):
        metric = -np.log10(pvalue)

    for threshold_label in TTEST_THRESHOLDS:
        threshold = (
            max(float(otsu_threshold(metric)), OTSU_MIN_THRESHOLD)
            if threshold_label == "guarded_otsu"
            else threshold_label
        )
        selection_start = perf_counter()
        regions = select_ttest_regions(
            metric,
            differences,
            window_length=WINDOW_LENGTH,
            threshold=threshold,
            split_regions=SPLIT_REGIONS,
        )
        runtime_ms = scoring_ms + 1000 * (perf_counter() - selection_start)
        _record_result(
            aggregates[(scenario_name, "ttest", str(threshold_label))],
            simulation,
            metric,
            regions,
            runtime_ms,
            threshold,
        )


def _record_result(
    aggregate,
    simulation,
    metric,
    regions,
    runtime_ms,
    threshold,
) -> None:
    """Match candidate maxima to truth and retain only compact counters."""
    changepoints = _region_changepoints(metric, regions)
    detected_times = simulation.time[changepoints]
    errors = _match_events(
        simulation.step_times,
        detected_times,
        MATCH_TOLERANCE_S,
    )
    aggregate.matched.append(len(errors))
    aggregate.detected.append(detected_times.size)
    aggregate.truth.append(simulation.step_times.size)
    aggregate.errors.extend(errors)
    aggregate.runtimes_ms.append(runtime_ms)
    aggregate.thresholds.append(float(threshold))


def _region_changepoints(metric, regions) -> np.ndarray:
    """Return the maximum-metric index in each candidate region."""
    return np.asarray(
        [start + int(np.argmax(metric[start:stop])) for start, stop in regions],
        dtype=int,
    )


def _match_events(true_times, detected_times, tolerance) -> list[float]:
    """Greedily match nearest detections to truth within a time tolerance."""
    available = list(np.asarray(detected_times, dtype=float))
    errors = []
    for true_time in np.asarray(true_times, dtype=float):
        if not available:
            break
        distances = np.abs(np.asarray(available) - true_time)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= tolerance:
            errors.append(float(distances[nearest]))
            available.pop(nearest)
    return errors


def _summarize(aggregates, replicates) -> list[dict]:
    """Calculate aggregate metrics and trace-clustered bootstrap intervals."""
    rows = []
    for row_index, (key, aggregate) in enumerate(aggregates.items()):
        scenario, method, threshold_label = key
        matched = np.asarray(aggregate.matched)
        detected = np.asarray(aggregate.detected)
        truth = np.asarray(aggregate.truth)
        false_positives = detected - matched
        random = np.random.default_rng(BASE_SEED + 10_000_000 + row_index)

        precision, precision_low, precision_high = _bootstrap_ratio(
            matched,
            detected,
            random,
        )
        recall, recall_low, recall_high = _bootstrap_ratio(
            matched,
            truth,
            random,
        )
        fp_mean, fp_low, fp_high = _bootstrap_mean(false_positives, random)
        rows.append(
            {
                "scenario": scenario,
                "method": method,
                "threshold": threshold_label,
                "mean_applied_threshold": np.mean(aggregate.thresholds),
                "valley_splitting_enabled": int(SPLIT_REGIONS),
                "replicates": replicates,
                "precision": precision,
                "precision_ci_low": precision_low,
                "precision_ci_high": precision_high,
                "recall": recall,
                "recall_ci_low": recall_low,
                "recall_ci_high": recall_high,
                "false_positives_per_trace": fp_mean,
                "false_positives_ci_low": fp_low,
                "false_positives_ci_high": fp_high,
                "mean_absolute_error_s": (
                    np.mean(aggregate.errors) if aggregate.errors else ""
                ),
                "mean_runtime_ms": np.mean(aggregate.runtimes_ms),
            }
        )
    return rows


def _bootstrap_ratio(numerator, denominator, random):
    """Return a ratio and a trace-clustered percentile bootstrap interval."""
    total_denominator = denominator.sum()
    if total_denominator == 0:
        return "", "", ""
    estimate = numerator.sum() / total_denominator
    indexes = random.integers(
        0,
        denominator.size,
        size=(BOOTSTRAP_SAMPLES, denominator.size),
    )
    sampled_denominator = denominator[indexes].sum(axis=1)
    sampled_numerator = numerator[indexes].sum(axis=1)
    valid = sampled_denominator > 0
    ratios = sampled_numerator[valid] / sampled_denominator[valid]
    low, high = np.quantile(ratios, (0.025, 0.975))
    return estimate, low, high


def _bootstrap_mean(values, random):
    """Return a mean and trace-clustered percentile bootstrap interval."""
    estimate = np.mean(values)
    indexes = random.integers(
        0,
        values.size,
        size=(BOOTSTRAP_SAMPLES, values.size),
    )
    means = values[indexes].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return estimate, low, high


def _write_summary(rows: list[dict]) -> None:
    """Write the compact aggregate threshold table."""
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _read_summary() -> list[dict]:
    """Read the existing aggregate table for plot-only regeneration."""
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark summary not found: {SUMMARY_PATH}. Run the benchmark first."
        )
    text_fields = {"scenario", "method", "threshold"}
    with SUMMARY_PATH.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field_name, value in row.items():
            if field_name not in text_fields:
                row[field_name] = float(value) if value else np.nan
    return rows


def _plot_sweeps(rows: list[dict]) -> None:
    """Write separate, explicitly ordered effect and t-test heatmaps."""
    _plot_effect_sweeps(rows)
    _plot_ttest_sweeps(rows)
    if OLD_SWEEP_PLOT.exists():
        OLD_SWEEP_PLOT.unlink()


def _plot_effect_sweeps(rows: list[dict]) -> None:
    """Plot comparable mean and median thresholds increasing left to right."""
    thresholds = [str(value) for value in EFFECT_THRESHOLDS]
    methods = ("mean_effect", "median_effect")
    recall_matrices = [
        _metric_matrix(rows, method, thresholds, "recall") for method in methods
    ]
    false_positive_matrices = [
        _metric_matrix(
            rows,
            method,
            thresholds,
            "false_positives_per_trace",
        )
        for method in methods
    ]
    maximum_false_positives = max(
        np.nanmax(matrix) for matrix in false_positive_matrices
    )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8),
        constrained_layout=True,
    )
    recall_images = []
    false_positive_images = []
    for column, method in enumerate(methods):
        recall_images.append(
            _draw_heatmap(
                axes[0, column],
                recall_matrices[column],
                thresholds,
                title=f"{method}: recall",
                color_map="Blues",
                minimum=0,
                maximum=1,
            )
        )
        false_positive_images.append(
            _draw_heatmap(
                axes[1, column],
                false_positive_matrices[column],
                thresholds,
                title=f"{method}: false positives per trace",
                color_map="Reds",
                minimum=0,
                maximum=maximum_false_positives,
            )
        )
        axes[1, column].set_xlabel("Effect threshold (increasing →)")

    figure.colorbar(recall_images[0], ax=axes[0, :], shrink=0.8, label="Recall")
    figure.colorbar(
        false_positive_images[0],
        ax=axes[1, :],
        shrink=0.8,
        label="False positives per trace",
    )
    figure.suptitle(
        "Comparable mean/SD and median/MAD effect thresholds\n"
        "Valley splitting enabled; 95% confidence intervals are in the CSV",
        fontsize=11,
    )
    figure.savefig(EFFECT_SWEEP_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _plot_ttest_sweeps(rows: list[dict]) -> None:
    """Plot fixed t-test thresholds separately from guarded Otsu results."""
    fixed_thresholds = [
        str(value) for value in TTEST_THRESHOLDS if value != "guarded_otsu"
    ]
    fixed_recall = _metric_matrix(rows, "ttest", fixed_thresholds, "recall")
    fixed_false_positives = _metric_matrix(
        rows,
        "ttest",
        fixed_thresholds,
        "false_positives_per_trace",
    )
    auto_recall = _metric_matrix(rows, "ttest", ["guarded_otsu"], "recall")
    auto_false_positives = _metric_matrix(
        rows,
        "ttest",
        ["guarded_otsu"],
        "false_positives_per_trace",
    )
    maximum_false_positives = np.nanmax(
        np.concatenate((fixed_false_positives.ravel(), auto_false_positives.ravel()))
    )

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [6, 1]},
    )
    fixed_recall_image = _draw_heatmap(
        axes[0, 0],
        fixed_recall,
        fixed_thresholds,
        title="Fixed t-test thresholds: recall",
        color_map="Blues",
        minimum=0,
        maximum=1,
    )
    _draw_heatmap(
        axes[0, 1],
        auto_recall,
        ["Guarded\nOtsu"],
        title="Automatic + floor",
        color_map="Blues",
        minimum=0,
        maximum=1,
        show_y_labels=False,
    )
    fixed_false_positive_image = _draw_heatmap(
        axes[1, 0],
        fixed_false_positives,
        fixed_thresholds,
        title="Fixed t-test thresholds: false positives per trace",
        color_map="Reds",
        minimum=0,
        maximum=maximum_false_positives,
    )
    _draw_heatmap(
        axes[1, 1],
        auto_false_positives,
        ["Guarded\nOtsu"],
        title="Automatic + floor",
        color_map="Reds",
        minimum=0,
        maximum=maximum_false_positives,
        show_y_labels=False,
    )
    axes[1, 0].set_xlabel(r"$-\log_{10}(p)$ threshold (increasing →)")
    figure.colorbar(
        fixed_recall_image,
        ax=axes[0, :],
        shrink=0.8,
        label="Recall",
    )
    figure.colorbar(
        fixed_false_positive_image,
        ax=axes[1, :],
        shrink=0.8,
        label="False positives per trace",
    )
    figure.suptitle(
        "T-test thresholds with guarded Otsu shown separately\n"
        "Valley splitting enabled; 95% confidence intervals are in the CSV",
        fontsize=11,
    )
    figure.savefig(TTEST_SWEEP_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _metric_matrix(rows, method, thresholds, metric_name) -> np.ndarray:
    """Arrange one metric by scenario row and threshold column."""
    matrix = np.full((len(SCENARIOS), len(thresholds)), np.nan)
    for scenario_index, scenario in enumerate(SCENARIOS):
        for threshold_index, threshold in enumerate(thresholds):
            match = next(
                row
                for row in rows
                if row["scenario"] == scenario.name
                and row["method"] == method
                and row["threshold"] == threshold
            )
            value = match[metric_name]
            if value != "" and not np.isnan(value):
                matrix[scenario_index, threshold_index] = float(value)
    return matrix


def _draw_heatmap(
    axis,
    matrix,
    xlabels,
    *,
    title,
    color_map,
    minimum,
    maximum,
    show_y_labels=True,
):
    """Draw an annotated scenario-by-threshold heatmap."""
    color_map = plt.get_cmap(color_map).copy()
    color_map.set_bad("#E5E5E5")
    image = axis.imshow(
        matrix,
        aspect="auto",
        cmap=color_map,
        vmin=minimum,
        vmax=maximum,
    )
    axis.set_title(title, loc="left", fontsize=9)
    axis.set_xticks(np.arange(len(xlabels)), xlabels)
    axis.set_yticks(np.arange(len(SCENARIOS)))
    if show_y_labels:
        axis.set_yticklabels([scenario.name for scenario in SCENARIOS], fontsize=8)
    else:
        axis.set_yticklabels([])
    axis.tick_params(direction="out", length=0)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if np.isfinite(value):
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                )
    return image


if __name__ == "__main__":
    main()
