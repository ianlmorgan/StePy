"""Measure rolling-detector runtime and memory scaling with trace length.

Each method and trajectory length runs in a fresh subprocess. This isolates
peak allocations, releases memory between cases, and allows a failed or timed
out case to be recorded without losing the rest of the benchmark. Memory is
the incremental peak reported by Python's ``tracemalloc`` and includes NumPy
allocations visible to that allocator; it is not total process RSS.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import subprocess
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stepy import rolling_mean_effect, rolling_median_effect, rolling_ttest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "results" / "detector_scaling"
SUMMARY_PATH = OUTPUT_DIRECTORY / "detector_scaling_summary.csv"
EXAMPLE_PLOT = OUTPUT_DIRECTORY / "detector_scaling_examples.png"
RESULT_PLOT = OUTPUT_DIRECTORY / "detector_scaling.png"

BASE_SEED = 314_159
WINDOW_LENGTH = 100
DEFAULT_LENGTHS = (1_000, 3_000, 10_000, 30_000, 100_000)
DEFAULT_REPEATS = 3
DEFAULT_TIMEOUT_S = 180
METHODS = ("mean_effect", "median_effect", "ttest")
METHOD_LABELS = {
    "mean_effect": "Mean effect",
    "median_effect": "Median effect",
    "ttest": "T-test",
}
METHOD_COLORS = {
    "mean_effect": "#0072B2",
    "median_effect": "#009E73",
    "ttest": "#D55E00",
}


def main() -> None:
    """Run the scaling benchmark, a worker case, or plot existing results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=DEFAULT_LENGTHS,
        help="trajectory lengths to benchmark",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="timed calls per isolated case (default: 3)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help="maximum seconds for one isolated case (default: 180)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="redraw the figure from the existing summary CSV",
    )
    parser.add_argument(
        "--worker-method",
        choices=METHODS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-length",
        type=int,
        help=argparse.SUPPRESS,
    )
    arguments = parser.parse_args()

    if arguments.worker_method is not None:
        if arguments.worker_length is None:
            parser.error("--worker-length is required for a worker")
        _run_worker(
            arguments.worker_method,
            arguments.worker_length,
            arguments.repeats,
        )
        return

    if arguments.repeats < 1:
        parser.error("--repeats must be positive")
    if arguments.timeout < 1:
        parser.error("--timeout must be positive")
    if any(length <= WINDOW_LENGTH for length in arguments.lengths):
        parser.error(f"all lengths must be greater than {WINDOW_LENGTH}")

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    if arguments.plot_only:
        rows = _read_summary()
        lengths = sorted({int(row["sample_count"]) for row in rows})
        _plot_examples(lengths)
        _plot_results(rows)
        _print_outputs()
        return

    _plot_examples(arguments.lengths)
    rows = _run_parent(arguments.lengths, arguments.repeats, arguments.timeout)
    _write_summary(rows)
    _plot_results(rows)
    _print_outputs()


def _run_parent(lengths: list[int], repeats: int, timeout_s: int) -> list[dict]:
    """Run every method-length case in an isolated child process."""
    rows = []
    total = len(METHODS) * len(lengths)
    case_index = 0
    for method in METHODS:
        for length in lengths:
            case_index += 1
            print(
                f"Case {case_index}/{total}: {method}, {length:,} samples",
                flush=True,
            )
            row = _run_isolated_case(method, length, repeats, timeout_s)
            row.update(_environment_metadata())
            rows.append(row)
    return rows


def _run_isolated_case(
    method: str,
    length: int,
    repeats: int,
    timeout_s: int,
) -> dict:
    """Run one worker subprocess and normalize failures into a result row."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-method",
        method,
        "--worker-length",
        str(length),
        "--repeats",
        str(repeats),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _failure_row(method, length, repeats, "timeout")

    if completed.returncode != 0:
        message = completed.stderr.strip() or f"exit code {completed.returncode}"
        return _failure_row(method, length, repeats, message)
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return _failure_row(method, length, repeats, "invalid worker output")
    return payload


def _failure_row(method: str, length: int, repeats: int, message: str) -> dict:
    """Create a serializable row for a failed isolated case."""
    return {
        "method": method,
        "sample_count": length,
        "window_length": WINDOW_LENGTH,
        "repeats": repeats,
        "status": "error",
        "median_runtime_s": "",
        "minimum_runtime_s": "",
        "median_peak_traced_mib": "",
        "maximum_peak_traced_mib": "",
        "error": message,
    }


def _run_worker(method: str, length: int, repeats: int) -> None:
    """Measure one method-length combination and print one JSON result."""
    if repeats < 1 or length <= WINDOW_LENGTH:
        raise ValueError("invalid worker length or repeat count")
    trace = _make_trace(length)
    warmup_length = min(length, 1_000)
    _score(method, trace[:warmup_length])
    gc.collect()

    runtimes = []
    peaks_mib = []
    try:
        for _ in range(repeats):
            gc.collect()
            tracemalloc.start()
            started = perf_counter()
            result = _score(method, trace)
            runtimes.append(perf_counter() - started)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peaks_mib.append(peak_bytes / 1024**2)
            del result
    except Exception as error:  # pragma: no cover - exercised by system limits
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        payload = _failure_row(method, length, repeats, repr(error))
    else:
        payload = {
            "method": method,
            "sample_count": length,
            "window_length": WINDOW_LENGTH,
            "repeats": repeats,
            "status": "ok",
            "median_runtime_s": float(np.median(runtimes)),
            "minimum_runtime_s": float(np.min(runtimes)),
            "median_peak_traced_mib": float(np.median(peaks_mib)),
            "maximum_peak_traced_mib": float(np.max(peaks_mib)),
            "error": "",
        }
    print(json.dumps(payload, sort_keys=True))


def _make_trace(length: int) -> np.ndarray:
    """Generate one deterministic noisy trace with a centered abrupt step."""
    random = np.random.default_rng(BASE_SEED + length)
    trace = random.normal(0.0, 1.0, length)
    trace[length // 2 :] += 2.0
    return trace


def _score(method: str, trace: np.ndarray):
    """Calculate one rolling detector score without region selection."""
    if method == "mean_effect":
        return rolling_mean_effect(trace, window_length=WINDOW_LENGTH)
    if method == "median_effect":
        return rolling_median_effect(trace, window_length=WINDOW_LENGTH)
    if method == "ttest":
        return rolling_ttest(
            trace,
            window_length=WINDOW_LENGTH,
            equal_var=True,
        )
    raise ValueError(f"unknown method: {method}")


def _environment_metadata() -> dict:
    """Return software and platform fields attached to every result row."""
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
    }


def _write_summary(rows: list[dict]) -> None:
    """Write scaling measurements and environment metadata."""
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _read_summary() -> list[dict]:
    """Read an existing scaling summary for plot-only regeneration."""
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Run the benchmark before using --plot-only: {SUMMARY_PATH}"
        )
    with SUMMARY_PATH.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _plot_examples(lengths: list[int]) -> None:
    """Plot the deterministic input trace at the shortest and longest sizes."""
    example_lengths = (min(lengths), max(lengths))
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for axis, length in zip(axes, example_lengths):
        trace = _make_trace(length)
        clean_trace = np.zeros(length)
        clean_trace[length // 2 :] = 2.0
        stride = max(1, length // 2_000)
        indexes = np.arange(0, length, stride)
        axis.plot(
            indexes,
            trace[indexes],
            color="#A7A9AC",
            linewidth=0.5,
            alpha=0.75,
            label="Noisy trace",
        )
        axis.plot(
            indexes,
            clean_trace[indexes],
            color="#0072B2",
            linewidth=1.5,
            label="Ground truth",
        )
        axis.axvline(
            length // 2,
            color="#D55E00",
            linewidth=0.9,
            label="True transition",
        )
        axis.set_title(f"{length:,} samples", loc="left", fontsize=9)
        axis.set_xlabel("Sample index")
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
    """Plot runtime and incremental peak traced memory on logarithmic axes."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    metrics = (
        ("median_runtime_s", "Median runtime (s)"),
        ("median_peak_traced_mib", "Peak traced memory (MiB)"),
    )
    for axis, (metric, label) in zip(axes, metrics):
        for method in METHODS:
            selected = sorted(
                (
                    row
                    for row in rows
                    if row["method"] == method and row["status"] == "ok"
                ),
                key=lambda row: int(row["sample_count"]),
            )
            axis.plot(
                [int(row["sample_count"]) for row in selected],
                [float(row[metric]) for row in selected],
                marker="o",
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("Trajectory length (samples)")
        axis.set_ylabel(label)
        axis.tick_params(direction="in", top=True, right=True)
        axis.grid(alpha=0.2, linewidth=0.6, which="both")
    axes[0].legend(frameon=False)
    figure.suptitle(
        f"Rolling detector scaling with a fixed {WINDOW_LENGTH}-sample window",
        fontsize=11,
    )
    figure.savefig(RESULT_PLOT, dpi=140, bbox_inches="tight")
    plt.close(figure)


def _print_outputs() -> None:
    """Report generated result locations."""
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Simulation examples: {EXAMPLE_PLOT}")
    print(f"Scaling figure: {RESULT_PLOT}")


if __name__ == "__main__":
    main()
