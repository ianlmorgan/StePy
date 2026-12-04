"""Compare fixed thresholds with guarded Otsu for every detector family.

Raw Otsu estimates are recorded as diagnostics but are not used as a separate
detection policy. Each detector metric is calculated once per trace and reused
for fixed and guarded threshold selection with valley splitting enabled.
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
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "results" / "adaptive_thresholds"
SUMMARY_PATH = OUTPUT_DIRECTORY / "adaptive_threshold_summary.csv"
EXAMPLE_PLOT = OUTPUT_DIRECTORY / "adaptive_threshold_examples.png"
CORE_COMPARISON_PLOT = OUTPUT_DIRECTORY / "adaptive_threshold_core_differences.png"
WINDOW_COMPARISON_PLOT = OUTPUT_DIRECTORY / "adaptive_threshold_window_differences.png"
DIAGNOSTIC_PLOT = OUTPUT_DIRECTORY / "adaptive_threshold_diagnostics.png"

DEFAULT_REPLICATES = 400
BOOTSTRAP_SAMPLES = 1_000
BASE_SEED = 1_618_033
DT = 0.01
DURATION = 10.0
MATCH_TOLERANCE_WINDOWS = 0.5
EFFECT_SUPPORT_THRESHOLD = 0.5

METHODS = ("mean_effect", "median_effect", "ttest")
POLICIES = ("fixed", "guarded_otsu")
DEFAULT_THRESHOLDS = {
    "mean_effect": 1.0,
    "median_effect": 1.0,
    "ttest": 5.0,
}
METHOD_LABELS = {
    "mean_effect": "Mean effect",
    "median_effect": "Median effect",
    "ttest": "T-test",
}


@dataclass(frozen=True)
class Case:
    """One reproducible scenario and detector-window configuration."""

    name: str
    label: str
    scenario_kind: str
    window_length: int
    step_times: tuple[float, ...]
    step_sizes: tuple[float, ...]
    step_widths: tuple[float, ...] | float = 0.0
    noise_std: float = 1.0
    outlier_count: int = 0
    outlier_size: float = 0.0
    close_pair: bool = False


@dataclass(frozen=True)
class DetectionView:
    """Selected regions and threshold diagnostics for one policy."""

    metric: np.ndarray
    regions: np.ndarray
    raw_otsu_threshold: float
    applied_threshold: float
    floor_activated: bool


@dataclass(frozen=True)
class TraceMetrics:
    """Compact per-trace detection outcomes used for paired summaries."""

    matched: int
    detected: int
    truth: int
    timing_errors_s: tuple[float, ...]
    close_outcome: str | None


@dataclass
class Aggregate:
    """Trace outcomes and threshold diagnostics for one configuration."""

    traces: list[TraceMetrics] = field(default_factory=list)
    raw_thresholds: list[float] = field(default_factory=list)
    applied_thresholds: list[float] = field(default_factory=list)
    floor_activated: list[int] = field(default_factory=list)


def _close_times(window_length: int) -> tuple[float, float]:
    """Return a centered close pair separated by one detector window."""
    separation = window_length * DT
    return (DURATION / 2 - separation / 2, DURATION / 2 + separation / 2)


CASES = (
    Case("null_noise", "null noise", "null", 100, (), ()),
    Case("single_abrupt", "single abrupt", "abrupt", 100, (5.0,), (2.0,)),
    Case(
        "single_gradual",
        "single gradual",
        "gradual",
        100,
        (5.0,),
        (2.0,),
        step_widths=(1.0,),
    ),
    Case(
        "multiple_up",
        "multiple up",
        "multiple_up",
        100,
        (2.0, 5.0, 8.0),
        (2.0, 1.5, 2.0),
    ),
    Case(
        "multiple_up_down",
        "multiple up/down",
        "multiple_up_down",
        100,
        (2.0, 5.0, 8.0),
        (2.0, -1.5, 2.0),
    ),
    Case(
        "multiple_gradual_up",
        "gradual up",
        "multiple_gradual_up",
        100,
        (2.0, 5.0, 8.0),
        (2.0, 1.5, 2.0),
        step_widths=(0.25, 1.0, 0.5),
    ),
    Case(
        "multiple_gradual_up_down",
        "gradual up/down",
        "multiple_gradual_up_down",
        100,
        (2.0, 5.0, 8.0),
        (2.0, -1.5, 2.0),
        step_widths=(0.25, 1.0, 0.5),
    ),
    Case(
        "close_up_steps",
        "close pair",
        "close",
        100,
        _close_times(100),
        (2.0, 2.0),
        close_pair=True,
    ),
    Case("low_snr", "low SNR", "low_snr", 100, (5.0,), (1.0,)),
    Case(
        "outlier_contamination",
        "outliers",
        "outlier",
        100,
        (5.0,),
        (2.0,),
        noise_std=0.7,
        outlier_count=4,
        outlier_size=8.0,
    ),
    *(
        Case(
            f"w{window_length}_null_noise",
            f"W{window_length} null",
            "null",
            window_length,
            (),
            (),
        )
        for window_length in (25, 200)
    ),
    *(
        Case(
            f"w{window_length}_low_snr",
            f"W{window_length} low SNR",
            "low_snr",
            window_length,
            (5.0,),
            (1.0,),
        )
        for window_length in (25, 200)
    ),
    *(
        Case(
            f"w{window_length}_close_pair",
            f"W{window_length} close",
            "close",
            window_length,
            _close_times(window_length),
            (2.0, 2.0),
            close_pair=True,
        )
        for window_length in (25, 200)
    ),
    *(
        Case(
            f"w{window_length}_outliers",
            f"W{window_length} outliers",
            "outlier",
            window_length,
            (5.0,),
            (2.0,),
            noise_std=0.7,
            outlier_count=4,
            outlier_size=8.0,
        )
        for window_length in (25, 200)
    ),
)


def main() -> None:
    """Run the benchmark or redraw figures from its existing summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates",
        type=int,
        default=DEFAULT_REPLICATES,
        help="independent traces per case (default: 400)",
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
) -> dict[tuple[str, str, str], Aggregate]:
    """Stream every trace through fixed and guarded threshold policies."""
    aggregates = {
        (case.name, method, policy): Aggregate()
        for case in CASES
        for method in METHODS
        for policy in POLICIES
    }
    for case_index, case in enumerate(CASES):
        print(
            f"Case {case_index + 1}/{len(CASES)}: {case.name}",
            flush=True,
        )
        for replicate in range(replicates):
            simulation = _simulate(case, case_index, replicate)
            views = _detect_all(simulation.trace, case.window_length)
            for (method, policy), view in views.items():
                aggregate = aggregates[(case.name, method, policy)]
                aggregate.traces.append(_evaluate_trace(view, simulation, case))
                aggregate.raw_thresholds.append(view.raw_otsu_threshold)
                aggregate.applied_thresholds.append(view.applied_threshold)
                aggregate.floor_activated.append(int(view.floor_activated))
    return aggregates


def _simulate(case: Case, case_index: int, replicate: int):
    """Generate one deterministic case, including optional sparse outliers."""
    seed = BASE_SEED + case_index * 10_000 + replicate
    simulation = simulate_trace(
        duration=DURATION,
        dt=DT,
        step_times=case.step_times,
        step_sizes=case.step_sizes,
        step_widths=case.step_widths,
        noise_std=case.noise_std,
        noise_seed=seed,
    )
    if case.outlier_count == 0:
        return simulation

    random = np.random.default_rng(seed + 5_000_000)
    indexes = random.choice(
        simulation.trace.size,
        size=case.outlier_count,
        replace=False,
    )
    signs = random.choice((-1.0, 1.0), size=case.outlier_count)
    trace = simulation.trace.copy()
    trace[indexes] += signs * case.outlier_size
    return type(simulation)(
        time=simulation.time,
        trace=trace,
        clean_trace=simulation.clean_trace,
        step_times=simulation.step_times,
        step_sizes=simulation.step_sizes,
        step_widths=simulation.step_widths,
    )


def _detect_all(
    trace: np.ndarray,
    window_length: int,
) -> dict[tuple[str, str], DetectionView]:
    """Calculate three metrics once and apply both threshold policies."""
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
    with np.errstate(divide="ignore", invalid="ignore"):
        ttest_metric = -np.log10(pvalue)
    metric_inputs = {
        "mean_effect": (np.abs(mean_score), mean_difference),
        "median_effect": (np.abs(median_score), median_difference),
        "ttest": (ttest_metric, ttest_difference),
    }

    views = {}
    for method, (metric, differences) in metric_inputs.items():
        raw_otsu = float(otsu_threshold(metric))
        floor = DEFAULT_THRESHOLDS[method]
        for policy in POLICIES:
            threshold = floor if policy == "fixed" else max(raw_otsu, floor)
            if method == "ttest":
                regions = select_ttest_regions(
                    metric,
                    differences,
                    window_length=window_length,
                    threshold=threshold,
                    split_regions=True,
                )
            else:
                regions = select_effect_regions(
                    metric,
                    differences,
                    window_length=window_length,
                    threshold=threshold,
                    support_threshold=EFFECT_SUPPORT_THRESHOLD,
                    split_regions=True,
                )
            views[(method, policy)] = DetectionView(
                metric=metric,
                regions=regions,
                raw_otsu_threshold=raw_otsu,
                applied_threshold=threshold,
                floor_activated=(policy == "guarded_otsu" and raw_otsu < floor),
            )
    return views


def _evaluate_trace(view: DetectionView, simulation, case: Case) -> TraceMetrics:
    """Match candidate maxima and classify close-pair segmentation."""
    changepoints = _region_changepoints(view.metric, view.regions)
    detected_times = simulation.time[changepoints]
    timing_errors = _match_events(
        simulation.step_times,
        detected_times,
        MATCH_TOLERANCE_WINDOWS * case.window_length * DT,
    )
    close_outcome = None
    if case.close_pair:
        truth_indexes = np.rint(simulation.step_times / DT).astype(int)
        containing_regions = []
        for truth_index in truth_indexes:
            matches = np.flatnonzero(
                (view.regions[:, 0] <= truth_index) & (truth_index < view.regions[:, 1])
            )
            containing_regions.append(int(matches[0]) if matches.size else None)
        covered = sum(region is not None for region in containing_regions)
        if covered == 2:
            close_outcome = (
                "merged"
                if containing_regions[0] == containing_regions[1]
                else "both_resolved"
            )
        elif covered == 1:
            close_outcome = "one_caught"
        else:
            close_outcome = "both_missed"
    return TraceMetrics(
        matched=len(timing_errors),
        detected=detected_times.size,
        truth=simulation.step_times.size,
        timing_errors_s=tuple(timing_errors),
        close_outcome=close_outcome,
    )


def _region_changepoints(metric: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Return the maximum-metric index within each half-open region."""
    return np.asarray(
        [start + int(np.argmax(metric[start:stop])) for start, stop in regions],
        dtype=int,
    )


def _match_events(true_times, detected_times, tolerance: float) -> list[float]:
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


def _summarize(aggregates, replicates: int) -> list[dict]:
    """Calculate estimates, intervals, and paired guarded-minus-fixed effects."""
    rows = []
    for case_index, case in enumerate(CASES):
        for method_index, method in enumerate(METHODS):
            fixed = aggregates[(case.name, method, "fixed")]
            guarded = aggregates[(case.name, method, "guarded_otsu")]
            for policy_index, policy in enumerate(POLICIES):
                aggregate = aggregates[(case.name, method, policy)]
                seed = (
                    BASE_SEED
                    + 90_000_000
                    + case_index * 100
                    + method_index * 10
                    + policy_index
                )
                row = _summary_row(case, method, policy, aggregate, seed)
                if policy == "guarded_otsu":
                    row.update(_paired_differences(fixed, guarded, seed + 1))
                else:
                    row.update(_empty_paired_differences())
                row["replicates"] = replicates
                rows.append(row)
    return rows


def _summary_row(
    case: Case,
    method: str,
    policy: str,
    aggregate: Aggregate,
    seed: int,
) -> dict:
    """Summarize one case, method, and threshold policy."""
    matched = np.asarray([trace.matched for trace in aggregate.traces], dtype=float)
    detected = np.asarray(
        [trace.detected for trace in aggregate.traces],
        dtype=float,
    )
    truth = np.asarray([trace.truth for trace in aggregate.traces], dtype=float)
    false_positives = detected - matched
    recall = _bootstrap_ratio(matched, truth, seed)
    precision = _bootstrap_ratio(matched, detected, seed + 1)
    fp_summary = _bootstrap_mean(false_positives, seed + 2)
    errors = np.asarray(
        [error for trace in aggregate.traces for error in trace.timing_errors_s]
    )
    close_resolved = [
        trace.close_outcome == "both_resolved"
        for trace in aggregate.traces
        if trace.close_outcome is not None
    ]
    close_merged = [
        trace.close_outcome == "merged"
        for trace in aggregate.traces
        if trace.close_outcome is not None
    ]
    raw = np.asarray(aggregate.raw_thresholds)
    applied = np.asarray(aggregate.applied_thresholds)
    return {
        "case": case.name,
        "label": case.label,
        "scenario_kind": case.scenario_kind,
        "window_length": case.window_length,
        "method": method,
        "policy": policy,
        "recall": recall[0],
        "recall_ci_low": recall[1],
        "recall_ci_high": recall[2],
        "precision": precision[0],
        "precision_ci_low": precision[1],
        "precision_ci_high": precision[2],
        "false_positives_per_trace": fp_summary[0],
        "false_positives_ci_low": fp_summary[1],
        "false_positives_ci_high": fp_summary[2],
        "timing_mae_s": float(errors.mean()) if errors.size else "",
        "timing_mae_windows": (
            float(errors.mean() / (case.window_length * DT)) if errors.size else ""
        ),
        "both_resolved_rate": (
            float(np.mean(close_resolved)) if close_resolved else ""
        ),
        "merged_rate": float(np.mean(close_merged)) if close_merged else "",
        "raw_otsu_median": float(np.median(raw)),
        "raw_otsu_ci_low": float(np.quantile(raw, 0.025)),
        "raw_otsu_ci_high": float(np.quantile(raw, 0.975)),
        "applied_threshold_median": float(np.median(applied)),
        "floor_activation_rate": float(np.mean(aggregate.floor_activated)),
    }


def _paired_differences(
    fixed: Aggregate,
    guarded: Aggregate,
    seed: int,
) -> dict:
    """Bootstrap paired guarded-minus-fixed recall and false-positive changes."""
    truth = np.asarray([trace.truth for trace in fixed.traces], dtype=float)
    fixed_matched = np.asarray([trace.matched for trace in fixed.traces], dtype=float)
    guarded_matched = np.asarray(
        [trace.matched for trace in guarded.traces],
        dtype=float,
    )
    fixed_fp = np.asarray(
        [trace.detected - trace.matched for trace in fixed.traces],
        dtype=float,
    )
    guarded_fp = np.asarray(
        [trace.detected - trace.matched for trace in guarded.traces],
        dtype=float,
    )
    recall_delta = _bootstrap_ratio_difference(
        guarded_matched,
        fixed_matched,
        truth,
        seed,
    )
    fp_delta = _bootstrap_mean(guarded_fp - fixed_fp, seed + 1)
    return {
        "delta_recall_vs_fixed": recall_delta[0],
        "delta_recall_ci_low": recall_delta[1],
        "delta_recall_ci_high": recall_delta[2],
        "delta_false_positives_vs_fixed": fp_delta[0],
        "delta_false_positives_ci_low": fp_delta[1],
        "delta_false_positives_ci_high": fp_delta[2],
    }


def _empty_paired_differences() -> dict:
    """Return blank paired-comparison fields for fixed-policy rows."""
    return {
        "delta_recall_vs_fixed": "",
        "delta_recall_ci_low": "",
        "delta_recall_ci_high": "",
        "delta_false_positives_vs_fixed": "",
        "delta_false_positives_ci_low": "",
        "delta_false_positives_ci_high": "",
    }


def _bootstrap_ratio(numerator, denominator, seed: int):
    """Return a trace-clustered ratio and 95% bootstrap interval."""
    if denominator.sum() == 0:
        return "", "", ""
    random = np.random.default_rng(seed)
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
    return float(numerator.sum() / denominator.sum()), float(low), float(high)


def _bootstrap_ratio_difference(guarded, fixed, denominator, seed: int):
    """Return a paired difference between two ratios with a bootstrap CI."""
    if denominator.sum() == 0:
        return "", "", ""
    estimate = (guarded.sum() - fixed.sum()) / denominator.sum()
    random = np.random.default_rng(seed)
    indexes = random.integers(
        0,
        denominator.size,
        size=(BOOTSTRAP_SAMPLES, denominator.size),
    )
    sampled_denominator = denominator[indexes].sum(axis=1)
    differences = (
        guarded[indexes].sum(axis=1) - fixed[indexes].sum(axis=1)
    ) / sampled_denominator
    low, high = np.quantile(differences, (0.025, 0.975))
    return float(estimate), float(low), float(high)


def _bootstrap_mean(values, seed: int):
    """Return a trace-level mean and 95% bootstrap interval."""
    random = np.random.default_rng(seed)
    indexes = random.integers(
        0,
        values.size,
        size=(BOOTSTRAP_SAMPLES, values.size),
    )
    means = values[indexes].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


def _write_summary(rows: list[dict]) -> None:
    """Write the complete fixed-versus-guarded comparison table."""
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
    """Plot representative inputs from the 100-sample-window cases."""
    example_kinds = ("null", "low_snr", "gradual", "close", "outlier")
    cases = [
        next(
            case
            for case in CASES
            if case.window_length == 100 and case.scenario_kind == kind
        )
        for kind in example_kinds
    ]
    figure, axes = plt.subplots(
        1, len(cases), figsize=(15, 3.5), constrained_layout=True
    )
    for axis, case in zip(axes, cases):
        case_index = CASES.index(case)
        simulation = _simulate(case, case_index, replicate=0)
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
                label="True transition" if index == 0 else None,
            )
        axis.set_title(case.label, loc="left", fontsize=9)
        axis.set_xlabel("Time (s)")
        axis.tick_params(direction="in", top=True, right=True)
        axis.minorticks_off()
        axis.grid(axis="y", color="0.9", linewidth=0.5)
    axes[0].set_ylabel("Signal")
    handles, labels = axes[-1].get_legend_handles_labels()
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
    """Write paired policy comparisons and threshold diagnostics."""
    core_cases = [case for case in CASES if case.window_length == 100]
    stress_cases = [case for case in CASES if case.window_length != 100]
    _plot_paired_differences(
        rows,
        core_cases,
        CORE_COMPARISON_PLOT,
        "Full scenario set (W=100)",
    )
    _plot_paired_differences(
        rows,
        stress_cases,
        WINDOW_COMPARISON_PLOT,
        "Short- and long-window stress cases",
    )
    _plot_diagnostics(rows)


def _plot_paired_differences(rows, cases, output_path, subtitle) -> None:
    """Plot guarded-minus-fixed paired effects with confidence intervals."""
    metrics = (
        (
            "delta_recall_vs_fixed",
            "delta_recall_ci_low",
            "delta_recall_ci_high",
            "Recall change (percentage points)",
            100.0,
        ),
        (
            "delta_false_positives_vs_fixed",
            "delta_false_positives_ci_low",
            "delta_false_positives_ci_high",
            "Change in unmatched regions / trace",
            1.0,
        ),
    )
    figure, axes = plt.subplots(
        len(metrics),
        len(METHODS),
        figsize=(12, max(6.5, 0.45 * len(cases) + 3)),
        sharey="row",
        sharex="row",
        constrained_layout=True,
    )
    guarded_rows = [row for row in rows if row["policy"] == "guarded_otsu"]
    for row_index, (metric, low_name, high_name, axis_label, scale) in enumerate(
        metrics
    ):
        for column, method in enumerate(METHODS):
            axis = axes[row_index, column]
            positions = np.arange(len(cases))
            selected = [
                next(
                    row
                    for row in guarded_rows
                    if row["case"] == case.name and row["method"] == method
                )
                for case in cases
            ]
            values = np.asarray([_row_float(row[metric]) for row in selected]) * scale
            lows = np.asarray([_row_float(row[low_name]) for row in selected]) * scale
            highs = np.asarray([_row_float(row[high_name]) for row in selected]) * scale
            valid = np.isfinite(values) & np.isfinite(lows) & np.isfinite(highs)
            axis.errorbar(
                values[valid],
                positions[valid],
                xerr=np.vstack(
                    (
                        values[valid] - lows[valid],
                        highs[valid] - values[valid],
                    )
                ),
                fmt="o",
                color="#0072B2",
                ecolor="#6B6B6B",
                capsize=2,
                markersize=4,
            )
            axis.axvline(0, color="black", linewidth=0.8, alpha=0.7)
            axis.set_yticks(positions)
            axis.set_yticklabels(
                [case.label for case in cases],
                fontsize=8,
            )
            axis.tick_params(labelleft=column == 0)
            axis.grid(axis="x", alpha=0.2, linewidth=0.6)
            axis.tick_params(direction="in", top=True, right=True)
            if row_index == 0:
                axis.set_title(METHOD_LABELS[method])
            axis.set_xlabel(axis_label)
        bounds = [
            abs(_row_float(row[field]) * scale)
            for row in guarded_rows
            if row["case"] in {case.name for case in cases}
            for field in (low_name, high_name)
            if np.isfinite(_row_float(row[field]))
        ]
        limit = max(bounds, default=0.0)
        if limit < np.finfo(float).eps:
            limit = 1.0 if scale == 100.0 else 0.01
        for axis in axes[row_index, :]:
            axis.set_xlim(-1.1 * limit, 1.1 * limit)
        axes[row_index, 0].invert_yaxis()
    figure.suptitle(
        f"Guarded Otsu minus fixed threshold: {subtitle}\n"
        "Points are paired estimates; bars are 95% confidence intervals",
        fontsize=11,
    )
    figure.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _plot_diagnostics(rows: list[dict]) -> None:
    """Plot raw Otsu intervals relative to each method's evidence floor."""
    figure, axes = plt.subplots(
        1, len(METHODS), figsize=(12, 9), constrained_layout=True
    )
    guarded_rows = [row for row in rows if row["policy"] == "guarded_otsu"]
    for column, method in enumerate(METHODS):
        axis = axes[column]
        selected = [
            next(
                row
                for row in guarded_rows
                if row["case"] == case.name and row["method"] == method
            )
            for case in CASES
        ]
        medians = np.asarray([float(row["raw_otsu_median"]) for row in selected])
        lows = np.asarray([float(row["raw_otsu_ci_low"]) for row in selected])
        highs = np.asarray([float(row["raw_otsu_ci_high"]) for row in selected])
        activation = np.asarray(
            [float(row["floor_activation_rate"]) for row in selected]
        )
        positions = np.arange(len(CASES))
        axis.hlines(positions, lows, highs, color="#7F7F7F", linewidth=1.2)
        scatter = axis.scatter(
            medians,
            positions,
            c=activation,
            cmap="viridis",
            vmin=0,
            vmax=1,
            s=28,
            zorder=3,
        )
        axis.axvline(
            DEFAULT_THRESHOLDS[method],
            color="#D55E00",
            linestyle="--",
            linewidth=1.2,
            label="Evidence floor",
        )
        axis.set_title(METHOD_LABELS[method])
        axis.set_xlabel("Raw Otsu threshold")
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [case.label for case in CASES] if column == 0 else [],
            fontsize=8,
        )
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2, linewidth=0.6)
        axis.tick_params(direction="in", top=True, right=True)
        axis.legend(frameon=False, fontsize=8)
    figure.colorbar(
        scatter,
        ax=axes,
        shrink=0.7,
        label="Fraction where evidence floor was active",
    )
    figure.suptitle("Raw Otsu thresholds and 95% trace intervals", fontsize=11)
    figure.savefig(DIAGNOSTIC_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _row_float(value) -> float:
    """Convert CSV or in-memory values to plotting floats."""
    if value in ("", None):
        return np.nan
    return float(value)


def _print_outputs() -> None:
    """Report generated result locations."""
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Simulation examples: {EXAMPLE_PLOT}")
    print(f"Core policy differences: {CORE_COMPARISON_PLOT}")
    print(f"Window policy differences: {WINDOW_COMPARISON_PLOT}")
    print(f"Threshold diagnostics: {DIAGNOSTIC_PLOT}")


if __name__ == "__main__":
    main()
