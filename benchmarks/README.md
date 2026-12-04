# Detector benchmarks

These scripts test StePy's detectors on reproducible simulated trajectories.
They are development and documentation analyses, not part of the installed
package. Generated CSV and PNG files are written below `benchmarks/results/`
and ignored by Git. Reviewed figures for the documentation site are copied to
`docs/_static/benchmarks/`.

## Threshold and detector comparison

`benchmark_effect_detectors.py` compares mean/SD effect, median/MAD effect,
and t-test scores across increasing thresholds. It measures recall, unmatched
detections, timing error, and runtime on abrupt, gradual, mixed-direction,
close-step, low-SNR, outlier-contaminated, and no-step trajectories. Valley
splitting is enabled consistently for all methods. Output is written to
`benchmarks/results/detector_thresholds/`.

## Valley splitting

`benchmark_valley_splitting.py` isolates candidate-region segmentation from
detector scoring. Each detector metric is calculated once and the same broad
regions are evaluated with valley splitting disabled and enabled. It tests
whether splitting resolves nearby steps and whether it creates extra regions
on control traces. Output is written to
`benchmarks/results/valley_splitting/`.

## Window length and step separation

`benchmark_step_separation.py` tests whether close-step behavior depends only
on step separation divided by detector window length or also on the absolute
window size. With valley splitting enabled throughout, it compares 25-, 50-,
100-, and 200-sample windows and classifies pairs as both resolved, merged,
partially detected, or missed. It also records extra regions and timing error.
Output is written to `benchmarks/results/step_separation/`.

## Adaptive thresholds

`benchmark_adaptive_thresholds.py` compares each detector's fixed default
threshold with guarded Otsu on identical traces. Raw Otsu estimates are stored
only as diagnostics; they are not evaluated as an unguarded detection policy.
The study covers the full 100-sample scenario set plus short- and long-window
null, low-SNR, close-pair, and outlier stress cases. Output is written to
`benchmarks/results/adaptive_thresholds/`.

## Boundary events

`benchmark_boundary_events.py` tests abrupt steps placed progressively closer
to the start and end of a trajectory. It measures event recall, timing error,
and unmatched detections to reveal reflected-padding or edge-indexing effects.
Output is written to `benchmarks/results/boundary_events/`.

## Runtime and memory scaling

`benchmark_detector_scaling.py` measures rolling-score runtime and peak traced
memory as trajectory length increases with a fixed detector window. Each
method and length runs in a fresh subprocess so one memory-heavy case cannot
invalidate the remaining measurements. Output is written to
`benchmarks/results/detector_scaling/`.

## Reproducibility

Run a benchmark from the repository root using the project environment, for
example:

```console
.venv\Scripts\python.exe benchmarks\benchmark_boundary_events.py
```

Benchmark scripts use fixed random seeds and stream independent simulations
where practical. Runtime values remain hardware- and environment-dependent;
the scaling benchmark records its software and platform metadata alongside
the measurements.
