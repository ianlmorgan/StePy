"""Determine whether valley splitting should be enabled by default.

The benchmark separates detector scoring from candidate-region segmentation.
For every trace, each rolling metric is calculated once and the same qualified
broad regions are evaluated both without and with valley splitting. This makes
any difference attributable to segmentation rather than a changed detector
score, noise realization, or threshold.

The close-step scenarios measure the benefit of resolving individual events.
Single, gradual, separated, low-SNR, outlier, and noise-only scenarios measure
the cost of extra regions and imperfect one-region-per-event segmentation.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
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
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "results" / "valley_splitting"
SUMMARY_PATH = OUTPUT_DIRECTORY / "valley_splitting_summary.csv"
EXAMPLE_PLOT = OUTPUT_DIRECTORY / "valley_splitting_examples.png"
CLOSE_PLOT = OUTPUT_DIRECTORY / "valley_splitting_close_steps.png"
COST_PLOT = OUTPUT_DIRECTORY / "valley_splitting_side_effects.png"

DEFAULT_REPLICATES = 400
BOOTSTRAP_SAMPLES = 1_000
BASE_SEED = 161_803
WINDOW_LENGTH = 100
DT = 0.01
DURATION = 10.0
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
SPLIT_STYLES = {
    False: {"label": "No valley splitting", "color": "#6B6B6B", "marker": "o"},
    True: {"label": "Valley splitting", "color": "#0072B2", "marker": "s"},
}


@dataclass(frozen=True)
class Scenario:
    """One reproducible trace class used to assess splitting behavior."""

    name: str
    description: str
    step_times: tuple[float, ...]
    step_sizes: tuple[float, ...]
    step_widths: tuple[float, ...] | float = 0.0
    noise_std: float = 1.0
    outlier_count: int = 0
    outlier_size: float = 0.0
    close_ratio: float | None = None


@dataclass(frozen=True)
class DetectionView:
    """Minimal detector output required for segmentation evaluation."""

    metric: np.ndarray
    regions: np.ndarray
    threshold: float


@dataclass(frozen=True)
class TraceMetrics:
    """Event coverage and segmentation quality for one trace."""

    truth_events: int
    covered_events: int
    individually_resolved_events: int
    merged_events: int
    extra_regions: int
    region_count: int
    perfect_segmentation: bool
    oversplit: bool
    timing_mae_s: float = np.nan


@dataclass
class Aggregate:
    """Trace-level measurements retained for confidence intervals."""

    traces: list[TraceMetrics] = field(default_factory=list)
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
        description="Three separated mixed-direction steps",
        step_times=(2.0, 5.0, 8.0),
        step_sizes=(2.0, -1.5, 2.0),
    ),
    Scenario(
        name="multiple_gradual",
        description="Mixed-direction transitions with different widths",
        step_times=(2.0, 5.0, 8.0),
        step_sizes=(2.0, -1.5, 2.0),
        step_widths=(0.25, 1.0, 0.5),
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
    Scenario(
        name="close_ratio_0_5",
        description="Two upward steps separated by half a window",
        step_times=(4.75, 5.25),
        step_sizes=(2.0, 2.0),
        close_ratio=0.5,
    ),
    Scenario(
        name="close_ratio_1_0",
        description="Two upward steps separated by one window",
        step_times=(4.5, 5.5),
        step_sizes=(2.0, 2.0),
        close_ratio=1.0,
    ),
    Scenario(
        name="close_ratio_1_5",
        description="Two upward steps separated by 1.5 windows",
        step_times=(4.25, 5.75),
        step_sizes=(2.0, 2.0),
        close_ratio=1.5,
    ),
    Scenario(
        name="close_ratio_2_0",
        description="Two upward steps separated by two windows",
        step_times=(4.0, 6.0),
        step_sizes=(2.0, 2.0),
        close_ratio=2.0,
    ),
)


def main() -> None:
    """Run the focused benchmark or redraw figures from its CSV."""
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
        help="redraw figures from the existing summary CSV",
    )
    arguments = parser.parse_args()
    if arguments.replicates < 1:
        parser.error("--replicates must be positive")

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    _plot_examples()
    if arguments.plot_only:
        rows = _read_summary()
        _plot_results(rows)
        _print_outputs()
        return

    started = perf_counter()
    aggregates = _empty_aggregates()
    _run_benchmark(aggregates, arguments.replicates)
    rows = _summarize(aggregates, arguments.replicates)
    _write_summary(rows)
    _plot_results(rows)
    _print_outputs()
    print(f"Completed in {perf_counter() - started:.1f} seconds")


def _empty_aggregates() -> dict[tuple[str, str, bool], Aggregate]:
    """Create one aggregate for each scenario, detector, and split choice."""
    return {
        (scenario.name, method, split_regions): Aggregate()
        for scenario in SCENARIOS
        for method in METHODS
        for split_regions in (False, True)
    }


def _run_benchmark(aggregates, replicates: int) -> None:
    """Generate each trace once and evaluate both segmentation choices."""
    for scenario_index, scenario in enumerate(SCENARIOS):
        print(
            f"Scenario {scenario_index + 1}/{len(SCENARIOS)}: {scenario.name}",
            flush=True,
        )
        truth_indexes = np.rint(
            np.asarray(scenario.step_times, dtype=float) / DT
        ).astype(int)
        for replicate in range(replicates):
            simulation = _simulate(scenario, scenario_index, replicate)
            views = _detect_all(simulation.trace)
            for (method, split_regions), view in views.items():
                trace_metrics = _classify_trace(
                    view,
                    truth_indexes,
                    simulation.time,
                )
                aggregate = aggregates[(scenario.name, method, split_regions)]
                aggregate.traces.append(trace_metrics)
                aggregate.thresholds.append(view.threshold)


def _simulate(scenario: Scenario, scenario_index: int, replicate: int):
    """Generate one deterministic trace, including optional sparse outliers."""
    seed = BASE_SEED + scenario_index * 10_000 + replicate
    simulation = simulate_trace(
        duration=DURATION,
        dt=DT,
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
    return type(simulation)(
        time=simulation.time,
        trace=trace,
        clean_trace=simulation.clean_trace,
        step_times=simulation.step_times,
        step_sizes=simulation.step_sizes,
        step_widths=simulation.step_widths,
    )


def _plot_examples() -> None:
    """Plot seeded close-step traces and representative control scenarios."""
    close_scenarios = [
        scenario for scenario in SCENARIOS if scenario.close_ratio is not None
    ]
    control_names = (
        "null_noise",
        "single_gradual",
        "low_snr",
        "outlier_contamination",
    )
    scenarios_by_name = {scenario.name: scenario for scenario in SCENARIOS}
    control_scenarios = [scenarios_by_name[name] for name in control_names]

    figure, axes = plt.subplots(
        2,
        4,
        figsize=(14, 6),
        constrained_layout=True,
    )
    for column, scenario in enumerate(close_scenarios):
        title = (
            f"Separation = {scenario.close_ratio:g} W "
            f"({scenario.close_ratio * WINDOW_LENGTH * DT:g} s)"
        )
        _draw_example_trace(
            axes[0, column],
            scenario,
            title,
            x_limits=(3.5, 6.5),
        )

    for column, scenario in enumerate(control_scenarios):
        _draw_example_trace(
            axes[1, column],
            scenario,
            scenario.description,
        )

    axes[0, 0].set_ylabel("Close pairs\nSignal")
    axes[1, 0].set_ylabel("Controls\nSignal")
    figure.supxlabel("Time (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=3,
        frameon=False,
    )
    figure.savefig(EXAMPLE_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _draw_example_trace(axis, scenario: Scenario, title: str, x_limits=None) -> None:
    """Draw one seeded noisy trace with its known underlying trajectory."""
    scenario_index = SCENARIOS.index(scenario)
    simulation = _simulate(scenario, scenario_index, replicate=0)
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
            linewidth=0.8,
            alpha=0.9,
            label="True transition" if index == 0 else None,
        )
    axis.set_title(title, loc="left", fontsize=9)
    if x_limits is not None:
        axis.set_xlim(x_limits)
    axis.minorticks_off()
    axis.tick_params(direction="in", top=True, right=True)
    axis.grid(axis="y", color="0.9", linewidth=0.5)


def _detect_all(trace: np.ndarray) -> dict[tuple[str, bool], DetectionView]:
    """Calculate detector metrics once, then toggle only valley splitting."""
    mean_score, mean_difference, _ = rolling_mean_effect(
        trace,
        window_length=WINDOW_LENGTH,
    )
    median_score, median_difference, _ = rolling_median_effect(
        trace,
        window_length=WINDOW_LENGTH,
    )
    _, pvalue, ttest_difference = rolling_ttest(
        trace,
        window_length=WINDOW_LENGTH,
    )
    mean_metric = np.abs(mean_score)
    median_metric = np.abs(median_score)
    with np.errstate(divide="ignore", invalid="ignore"):
        ttest_metric = -np.log10(pvalue)
    guarded_otsu = max(
        float(otsu_threshold(ttest_metric)),
        OTSU_MIN_THRESHOLD,
    )

    views = {}
    for split_regions in (False, True):
        views[("mean_effect", split_regions)] = DetectionView(
            metric=mean_metric,
            regions=select_effect_regions(
                mean_metric,
                mean_difference,
                window_length=WINDOW_LENGTH,
                threshold=EFFECT_THRESHOLD,
                support_threshold=EFFECT_SUPPORT_THRESHOLD,
                split_regions=split_regions,
            ),
            threshold=EFFECT_THRESHOLD,
        )
        views[("median_effect", split_regions)] = DetectionView(
            metric=median_metric,
            regions=select_effect_regions(
                median_metric,
                median_difference,
                window_length=WINDOW_LENGTH,
                threshold=EFFECT_THRESHOLD,
                support_threshold=EFFECT_SUPPORT_THRESHOLD,
                split_regions=split_regions,
            ),
            threshold=EFFECT_THRESHOLD,
        )
        views[("ttest_fixed", split_regions)] = DetectionView(
            metric=ttest_metric,
            regions=select_ttest_regions(
                ttest_metric,
                ttest_difference,
                window_length=WINDOW_LENGTH,
                threshold=TTEST_THRESHOLD,
                split_regions=split_regions,
            ),
            threshold=TTEST_THRESHOLD,
        )
        views[("ttest_otsu", split_regions)] = DetectionView(
            metric=ttest_metric,
            regions=select_ttest_regions(
                ttest_metric,
                ttest_difference,
                window_length=WINDOW_LENGTH,
                threshold=guarded_otsu,
                split_regions=split_regions,
            ),
            threshold=guarded_otsu,
        )
    return views


def _classify_trace(
    view: DetectionView,
    truth_indexes: np.ndarray,
    time: np.ndarray,
) -> TraceMetrics:
    """Measure coverage, individual resolution, and extra candidate regions."""
    containing_regions = []
    for truth_index in truth_indexes:
        matches = np.flatnonzero(
            (view.regions[:, 0] <= truth_index) & (truth_index < view.regions[:, 1])
        )
        containing_regions.append(int(matches[0]) if matches.size else None)

    event_counts_by_region = {}
    for region_index in containing_regions:
        if region_index is not None:
            event_counts_by_region[region_index] = (
                event_counts_by_region.get(region_index, 0) + 1
            )

    covered = sum(index is not None for index in containing_regions)
    resolved = sum(
        index is not None and event_counts_by_region[index] == 1
        for index in containing_regions
    )
    merged = covered - resolved
    associated_regions = set(event_counts_by_region)
    extra_regions = len(view.regions) - len(associated_regions)

    timing_errors = []
    for truth_index, region_index in zip(truth_indexes, containing_regions):
        if region_index is not None and event_counts_by_region[region_index] == 1:
            changepoint = _region_changepoint(
                view.metric,
                view.regions[region_index],
            )
            timing_errors.append(abs(time[changepoint] - time[truth_index]))

    truth_count = len(truth_indexes)
    perfect = covered == truth_count and resolved == truth_count and extra_regions == 0
    return TraceMetrics(
        truth_events=truth_count,
        covered_events=covered,
        individually_resolved_events=resolved,
        merged_events=merged,
        extra_regions=extra_regions,
        region_count=len(view.regions),
        perfect_segmentation=perfect,
        oversplit=extra_regions > 0,
        timing_mae_s=(float(np.mean(timing_errors)) if timing_errors else np.nan),
    )


def _region_changepoint(metric: np.ndarray, region: np.ndarray) -> int:
    """Return the maximum-metric index within a half-open region."""
    start, stop = (int(region[0]), int(region[1]))
    return start + int(np.argmax(metric[start:stop]))


def _summarize(aggregates, replicates: int) -> list[dict]:
    """Calculate trace-clustered estimates and 95% confidence intervals."""
    rows = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for method_index, method in enumerate(METHODS):
            for split_regions in (False, True):
                aggregate = aggregates[(scenario.name, method, split_regions)]
                seed = (
                    BASE_SEED
                    + 90_000_000
                    + scenario_index * 10_000
                    + method_index * 100
                    + int(split_regions)
                )
                row = {
                    "scenario": scenario.name,
                    "description": scenario.description,
                    "close_ratio": (
                        "" if scenario.close_ratio is None else scenario.close_ratio
                    ),
                    "method": method,
                    "split_regions": split_regions,
                    "replicates": replicates,
                    "mean_applied_threshold": float(np.mean(aggregate.thresholds)),
                }
                _add_ratio_interval(
                    row,
                    "event_coverage_rate",
                    aggregate.traces,
                    "covered_events",
                    "truth_events",
                    seed,
                )
                _add_ratio_interval(
                    row,
                    "individual_resolution_rate",
                    aggregate.traces,
                    "individually_resolved_events",
                    "truth_events",
                    seed + 1,
                )
                _add_ratio_interval(
                    row,
                    "merged_event_rate",
                    aggregate.traces,
                    "merged_events",
                    "truth_events",
                    seed + 2,
                )
                _add_mean_interval(
                    row,
                    "extra_regions_per_trace",
                    [trace.extra_regions for trace in aggregate.traces],
                    seed + 3,
                )
                _add_mean_interval(
                    row,
                    "regions_per_trace",
                    [trace.region_count for trace in aggregate.traces],
                    seed + 4,
                )
                _add_mean_interval(
                    row,
                    "timing_mae_s",
                    [
                        trace.timing_mae_s
                        for trace in aggregate.traces
                        if np.isfinite(trace.timing_mae_s)
                    ],
                    seed + 5,
                )
                _add_proportion_interval(
                    row,
                    "perfect_segmentation_rate",
                    sum(trace.perfect_segmentation for trace in aggregate.traces),
                    replicates,
                )
                _add_proportion_interval(
                    row,
                    "oversplit_trace_rate",
                    sum(trace.oversplit for trace in aggregate.traces),
                    replicates,
                )
                rows.append(row)
    return rows


def _add_ratio_interval(
    row: dict,
    name: str,
    traces: list[TraceMetrics],
    numerator_name: str,
    denominator_name: str,
    seed: int,
) -> None:
    """Add a clustered ratio and percentile bootstrap interval."""
    numerators = np.asarray(
        [getattr(trace, numerator_name) for trace in traces],
        dtype=float,
    )
    denominators = np.asarray(
        [getattr(trace, denominator_name) for trace in traces],
        dtype=float,
    )
    if denominators.sum() == 0:
        row[name] = np.nan
        row[f"{name}_ci_low"] = np.nan
        row[f"{name}_ci_high"] = np.nan
        return

    generator = np.random.default_rng(seed)
    indexes = generator.integers(
        0,
        len(traces),
        size=(BOOTSTRAP_SAMPLES, len(traces)),
    )
    bootstrap_denominators = denominators[indexes].sum(axis=1)
    bootstrap_ratios = numerators[indexes].sum(axis=1) / bootstrap_denominators
    row[name] = float(numerators.sum() / denominators.sum())
    row[f"{name}_ci_low"] = float(np.percentile(bootstrap_ratios, 2.5))
    row[f"{name}_ci_high"] = float(np.percentile(bootstrap_ratios, 97.5))


def _add_mean_interval(row: dict, name: str, values, seed: int) -> None:
    """Add a mean and trace-level percentile bootstrap interval."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        row[name] = np.nan
        row[f"{name}_ci_low"] = np.nan
        row[f"{name}_ci_high"] = np.nan
        return

    generator = np.random.default_rng(seed)
    indexes = generator.integers(
        0,
        values.size,
        size=(BOOTSTRAP_SAMPLES, values.size),
    )
    bootstrap_means = values[indexes].mean(axis=1)
    row[name] = float(values.mean())
    row[f"{name}_ci_low"] = float(np.percentile(bootstrap_means, 2.5))
    row[f"{name}_ci_high"] = float(np.percentile(bootstrap_means, 97.5))


def _add_proportion_interval(
    row: dict,
    name: str,
    successes: int,
    total: int,
) -> None:
    """Add a proportion and its 95% Wilson confidence interval."""
    proportion = successes / total
    z = 1.959963984540054
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    row[name] = proportion
    row[f"{name}_ci_low"] = center - half_width
    row[f"{name}_ci_high"] = center + half_width


def _write_summary(rows: list[dict]) -> None:
    """Write the complete aggregate table."""
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _read_summary() -> list[dict]:
    """Read the existing summary for plot-only regeneration."""
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Run the benchmark before using --plot-only: {SUMMARY_PATH}"
        )
    with SUMMARY_PATH.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _plot_results(rows: list[dict]) -> None:
    """Write close-step benefit and non-close side-effect figures."""
    _plot_close_steps(rows)
    _plot_side_effects(rows)


def _plot_close_steps(rows: list[dict]) -> None:
    """Plot coverage, individual resolution, and extra regions for pairs."""
    metrics = (
        ("event_coverage_rate", "True events covered"),
        ("individual_resolution_rate", "Individually resolved"),
        ("extra_regions_per_trace", "Extra regions / trace"),
    )
    figure, axes = plt.subplots(
        len(metrics),
        len(METHODS),
        figsize=(14, 8.5),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    for column_index, method in enumerate(METHODS):
        for row_index, (metric, label) in enumerate(metrics):
            axis = axes[row_index, column_index]
            for split_regions in (False, True):
                selected = _close_rows(rows, method, split_regions)
                ratios = [float(row["close_ratio"]) for row in selected]
                values = [float(row[metric]) for row in selected]
                style = SPLIT_STYLES[split_regions]
                axis.plot(
                    ratios,
                    values,
                    marker=style["marker"],
                    color=style["color"],
                    label=style["label"],
                )
            if row_index == 0:
                axis.set_title(METHOD_LABELS[method])
                axis.set_ylim(-0.02, 1.02)
            if column_index == 0:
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
        bbox_to_anchor=(0.5, 1.06),
        ncol=2,
        frameon=False,
    )
    figure.savefig(CLOSE_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _plot_side_effects(rows: list[dict]) -> None:
    """Plot segmentation quality on scenarios not designed as close pairs."""
    scenarios = [scenario for scenario in SCENARIOS if scenario.close_ratio is None]
    labels = [scenario.name.replace("_", "\n") for scenario in scenarios]
    metrics = (
        ("event_coverage_rate", "True events covered"),
        ("perfect_segmentation_rate", "Perfect traces"),
        ("extra_regions_per_trace", "Extra regions / trace"),
    )
    figure, axes = plt.subplots(
        len(metrics),
        len(METHODS),
        figsize=(15, 9),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    positions = np.arange(len(scenarios))
    for column_index, method in enumerate(METHODS):
        for row_index, (metric, label) in enumerate(metrics):
            axis = axes[row_index, column_index]
            for split_regions in (False, True):
                selected = _scenario_rows(
                    rows,
                    method,
                    split_regions,
                    scenarios,
                )
                values = [float(row[metric]) for row in selected]
                style = SPLIT_STYLES[split_regions]
                axis.plot(
                    positions,
                    values,
                    marker=style["marker"],
                    color=style["color"],
                    label=style["label"],
                )
            if row_index == 0:
                axis.set_title(METHOD_LABELS[method])
                axis.set_ylim(-0.02, 1.02)
            if column_index == 0:
                axis.set_ylabel(label)
            axis.tick_params(direction="in", top=True, right=True)
            axis.grid(alpha=0.2, linewidth=0.6)

    for axis in axes[-1, :]:
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=2,
        frameon=False,
    )
    figure.savefig(COST_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _close_rows(rows, method: str, split_regions: bool) -> list[dict]:
    """Return close-pair rows in increasing ratio order."""
    selected = [
        row
        for row in rows
        if row["method"] == method
        and _row_bool(row["split_regions"]) is split_regions
        and row["close_ratio"] not in ("", None)
    ]
    return sorted(selected, key=lambda row: float(row["close_ratio"]))


def _scenario_rows(rows, method, split_regions, scenarios) -> list[dict]:
    """Return non-close rows in configured scenario order."""
    by_name = {
        row["scenario"]: row
        for row in rows
        if row["method"] == method and _row_bool(row["split_regions"]) is split_regions
    }
    return [by_name[scenario.name] for scenario in scenarios]


def _row_bool(value) -> bool:
    """Normalize bool values from in-memory rows or CSV strings."""
    if isinstance(value, bool):
        return value
    return value == "True"


def _print_outputs() -> None:
    """Report generated file locations."""
    print(f"Wrote summary to {SUMMARY_PATH}")
    print(f"Wrote simulation examples to {EXAMPLE_PLOT}")
    print(f"Wrote close-step figure to {CLOSE_PLOT}")
    print(f"Wrote side-effect figure to {COST_PLOT}")


if __name__ == "__main__":
    main()
