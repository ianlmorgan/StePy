"""Measure detector behavior for steps near trajectory boundaries.

The benchmark places one abrupt step progressively closer to the beginning or
end of a fixed-length trajectory. It measures event recall, timing error, and
unmatched detections for the supported detector families. Rolling metrics are
calculated once per trace and reused by the fixed and automatic t-test
configurations.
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
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "results" / "boundary_events"
SUMMARY_PATH = OUTPUT_DIRECTORY / "boundary_event_summary.csv"
EXAMPLE_PLOT = OUTPUT_DIRECTORY / "boundary_event_examples.png"
RESULT_PLOT = OUTPUT_DIRECTORY / "boundary_event_results.png"

DEFAULT_REPLICATES = 400
BOOTSTRAP_SAMPLES = 1_000
BASE_SEED = 271_828
WINDOW_LENGTH = 100
DT = 0.01
DURATION = 10.0
NOISE_STD = 1.0
STEP_SIZE = 2.0
MATCH_TOLERANCE_S = 0.5
EFFECT_THRESHOLD = 1.0
EFFECT_SUPPORT_THRESHOLD = 0.5
TTEST_THRESHOLD = 5.0
OTSU_MIN_THRESHOLD = 5.0
EDGE_DISTANCES = (0.25, 0.5, 1.0, 1.5, 2.0)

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
SIDE_STYLES = {
    "start": {"label": "Near start", "color": "#0072B2", "marker": "o"},
    "end": {"label": "Near end", "color": "#D55E00", "marker": "s"},
}


@dataclass(frozen=True)
class Scenario:
    """One step position measured in detector-window lengths from an edge."""

    name: str
    side: str
    edge_distance_windows: float
    step_time: float


@dataclass(frozen=True)
class DetectionView:
    """Minimal detector output needed to score one simulated trace."""

    metric: np.ndarray
    regions: np.ndarray


@dataclass
class Aggregate:
    """Trace-level outcomes retained for confidence intervals."""

    matched: list[int] = field(default_factory=list)
    false_positives: list[int] = field(default_factory=list)
    signed_errors_s: list[float] = field(default_factory=list)


SCENARIOS = (
    *(
        Scenario(
            name=f"start_{distance:g}_windows",
            side="start",
            edge_distance_windows=distance,
            step_time=distance * WINDOW_LENGTH * DT,
        )
        for distance in EDGE_DISTANCES
    ),
    Scenario(
        name="center",
        side="center",
        edge_distance_windows=(DURATION / 2) / (WINDOW_LENGTH * DT),
        step_time=DURATION / 2,
    ),
    *(
        Scenario(
            name=f"end_{distance:g}_windows",
            side="end",
            edge_distance_windows=distance,
            step_time=DURATION - distance * WINDOW_LENGTH * DT,
        )
        for distance in EDGE_DISTANCES
    ),
)


def main() -> None:
    """Run the seeded benchmark or redraw figures from its summary CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates",
        type=int,
        default=DEFAULT_REPLICATES,
        help="independent traces per position (default: 400)",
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


def _run_benchmark(replicates: int) -> dict[tuple[str, str], Aggregate]:
    """Generate each trace once and evaluate all detector configurations."""
    aggregates = {
        (scenario.name, method): Aggregate()
        for scenario in SCENARIOS
        for method in METHODS
    }
    for scenario_index, scenario in enumerate(SCENARIOS):
        print(
            f"Position {scenario_index + 1}/{len(SCENARIOS)}: {scenario.name}",
            flush=True,
        )
        for replicate in range(replicates):
            simulation = _simulate(scenario, scenario_index, replicate)
            views = _detect_all(simulation.trace)
            for method, view in views.items():
                _record_trace(
                    aggregates[(scenario.name, method)],
                    view,
                    simulation.time,
                    scenario.step_time,
                )
    return aggregates


def _simulate(scenario: Scenario, scenario_index: int, replicate: int):
    """Generate one deterministic Gaussian-noise trace for a step position."""
    return simulate_trace(
        duration=DURATION,
        dt=DT,
        step_times=(scenario.step_time,),
        step_sizes=(STEP_SIZE,),
        noise_std=NOISE_STD,
        noise_seed=BASE_SEED + scenario_index * 10_000 + replicate,
    )


def _detect_all(trace: np.ndarray) -> dict[str, DetectionView]:
    """Calculate each rolling score once and select its candidate regions."""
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
                window_length=WINDOW_LENGTH,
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
                window_length=WINDOW_LENGTH,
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
                window_length=WINDOW_LENGTH,
                threshold=TTEST_THRESHOLD,
                split_regions=True,
            ),
        ),
        "ttest_otsu": DetectionView(
            metric=ttest_metric,
            regions=select_ttest_regions(
                ttest_metric,
                ttest_difference,
                window_length=WINDOW_LENGTH,
                threshold=guarded_otsu,
                split_regions=True,
            ),
        ),
    }


def _record_trace(
    aggregate: Aggregate,
    view: DetectionView,
    time: np.ndarray,
    true_time: float,
) -> None:
    """Match the closest candidate and retain compact per-trace outcomes."""
    changepoints = _region_changepoints(view.metric, view.regions)
    detected_times = time[changepoints]
    if detected_times.size == 0:
        aggregate.matched.append(0)
        aggregate.false_positives.append(0)
        return

    signed_errors = detected_times - true_time
    nearest = int(np.argmin(np.abs(signed_errors)))
    matched = int(abs(signed_errors[nearest]) <= MATCH_TOLERANCE_S)
    aggregate.matched.append(matched)
    aggregate.false_positives.append(int(detected_times.size - matched))
    if matched:
        aggregate.signed_errors_s.append(float(signed_errors[nearest]))


def _region_changepoints(metric: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Return the maximum-metric index within each half-open region."""
    return np.asarray(
        [start + int(np.argmax(metric[start:stop])) for start, stop in regions],
        dtype=int,
    )


def _summarize(aggregates, replicates: int) -> list[dict]:
    """Calculate estimates and 95% confidence intervals for every position."""
    rows = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for method_index, method in enumerate(METHODS):
            aggregate = aggregates[(scenario.name, method)]
            matched = np.asarray(aggregate.matched, dtype=float)
            false_positives = np.asarray(aggregate.false_positives, dtype=float)
            errors = np.asarray(aggregate.signed_errors_s, dtype=float)
            seed = BASE_SEED + 50_000_000 + scenario_index * 100 + method_index
            recall, recall_low, recall_high = _wilson_interval(
                int(matched.sum()),
                replicates,
            )
            fp_mean, fp_low, fp_high = _bootstrap_mean(false_positives, seed)
            error_summary = _timing_summary(errors, seed + 1)
            rows.append(
                {
                    "scenario": scenario.name,
                    "side": scenario.side,
                    "edge_distance_windows": scenario.edge_distance_windows,
                    "step_time_s": scenario.step_time,
                    "method": method,
                    "replicates": replicates,
                    "recall": recall,
                    "recall_ci_low": recall_low,
                    "recall_ci_high": recall_high,
                    "false_positives_per_trace": fp_mean,
                    "false_positives_ci_low": fp_low,
                    "false_positives_ci_high": fp_high,
                    **error_summary,
                }
            )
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
    """Return a mean and trace-level percentile bootstrap interval."""
    random = np.random.default_rng(seed)
    indexes = random.integers(
        0,
        values.size,
        size=(BOOTSTRAP_SAMPLES, values.size),
    )
    means = values[indexes].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


def _timing_summary(errors: np.ndarray, seed: int) -> dict:
    """Summarize signed and absolute timing errors for matched events."""
    if errors.size == 0:
        return {
            "mean_signed_error_s": "",
            "mean_absolute_error_s": "",
            "mean_absolute_error_ci_low": "",
            "mean_absolute_error_ci_high": "",
        }
    absolute_errors = np.abs(errors)
    mean_absolute, low, high = _bootstrap_mean(absolute_errors, seed)
    return {
        "mean_signed_error_s": float(errors.mean()),
        "mean_absolute_error_s": mean_absolute,
        "mean_absolute_error_ci_low": low,
        "mean_absolute_error_ci_high": high,
    }


def _write_summary(rows: list[dict]) -> None:
    """Write the complete boundary-event summary table."""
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
    """Plot steps near the start, center, and end using fixed seeds."""
    example_scenarios = (
        next(
            scenario for scenario in SCENARIOS if scenario.name == "start_0.25_windows"
        ),
        next(scenario for scenario in SCENARIOS if scenario.name == "center"),
        next(scenario for scenario in SCENARIOS if scenario.name == "end_0.25_windows"),
    )
    x_limits = ((0.0, 2.25), (3.5, 6.5), (7.75, DURATION))
    titles = (
        "Step 0.25 W from start",
        "Centered step",
        "Step 0.25 W from end",
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for axis, scenario, limits, title in zip(
        axes,
        example_scenarios,
        x_limits,
        titles,
    ):
        scenario_index = SCENARIOS.index(scenario)
        simulation = _simulate(scenario, scenario_index, replicate=0)
        axis.plot(
            simulation.time,
            simulation.trace,
            color="#A7A9AC",
            linewidth=0.6,
            alpha=0.8,
            label="Noisy trace",
        )
        axis.plot(
            simulation.time,
            simulation.clean_trace,
            color="#0072B2",
            linewidth=1.5,
            label="Ground truth",
        )
        axis.axvline(
            scenario.step_time,
            color="#D55E00",
            linewidth=0.9,
            label="True transition",
        )
        axis.set_xlim(limits)
        axis.set_title(title, loc="left", fontsize=9)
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
    """Plot recall, timing error, and unmatched regions versus edge distance."""
    metrics = (
        ("recall", "Recall"),
        ("mean_absolute_error_s", "Timing MAE (s)"),
        ("false_positives_per_trace", "Unmatched regions / trace"),
    )
    figure, axes = plt.subplots(
        len(metrics),
        len(METHODS),
        figsize=(14, 8.5),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    for column, method in enumerate(METHODS):
        center = next(
            row for row in rows if row["method"] == method and row["side"] == "center"
        )
        for row_index, (metric, label) in enumerate(metrics):
            axis = axes[row_index, column]
            for side in ("start", "end"):
                selected = sorted(
                    (
                        row
                        for row in rows
                        if row["method"] == method and row["side"] == side
                    ),
                    key=lambda row: float(row["edge_distance_windows"]),
                )
                x_values = [float(row["edge_distance_windows"]) for row in selected]
                y_values = [_row_float(row[metric]) for row in selected]
                x_values.append(float(center["edge_distance_windows"]))
                y_values.append(_row_float(center[metric]))
                style = SIDE_STYLES[side]
                axis.plot(
                    x_values,
                    y_values,
                    color=style["color"],
                    marker=style["marker"],
                    label=style["label"],
                )
            if row_index == 0:
                axis.set_title(METHOD_LABELS[method])
                axis.set_ylim(-0.02, 1.02)
            if column == 0:
                axis.set_ylabel(label)
            axis.tick_params(direction="in", top=True, right=True)
            axis.grid(alpha=0.2, linewidth=0.6)
    for axis in axes[-1, :]:
        axis.set_xlabel("Distance from boundary / window length")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
    )
    figure.savefig(RESULT_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _row_float(value) -> float:
    """Convert CSV or in-memory metric values to plotting floats."""
    if value in ("", None):
        return np.nan
    return float(value)


def _print_outputs() -> None:
    """Report generated result locations."""
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Simulation examples: {EXAMPLE_PLOT}")
    print(f"Boundary results: {RESULT_PLOT}")


if __name__ == "__main__":
    main()
