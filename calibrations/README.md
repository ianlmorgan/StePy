# Calibration analyses

This directory contains reproducible analyses used to evaluate StePy on
experimental trajectories and controlled simulations. It is intentionally
separate from `src/stepy`, so calibration inputs, scripts, and results are not
included in the installed package.

## Local experimental inputs

Experimental inputs belong in `data/experimental/`. The data files are
ignored by Git so that local or unpublished measurements are not committed
accidentally. The current analyses expect:

- `test_data.csv` for detector window, effect-score, and smoothing comparisons
- `two_turn_staircase.csv` for the staircase fitting calibration
- `quick_rise_to_12_deltaLk.csv` for the rapid-rise fitting calibration
- `example_relaxation.png` as a plotting-style reference

The local input files are ignored by Git so unpublished measurements are not
committed accidentally. Reviewed analysis scripts, documentation, and selected
results may be tracked in the repository without becoming package data.

## Two-turn staircase

Run the analysis from the repository root with:

```console
.venv\Scripts\python.exe calibrations\analyze_two_turn_staircase.py
```

Results are written to `calibrations/two_turn_staircase/`.

## Window-length comparison for test data

Run the fixed 25, 50, 100, and 200-sample comparison with:

```console
.venv\Scripts\python.exe calibrations\compare_test_data_windows.py
```

The comparison figure and CSV are written to `calibrations/test_data/`.

## Publication-style plotting prototypes

Generate diagnostic, fit-only, and multiple-dataset comparison figures with:

```console
.venv\Scripts\python.exe calibrations\plot_style_examples.py
```

Reviewed plotting examples are stored in
`calibrations/plot_style_examples/`.

## Detector comparisons

The `compare_test_data_*.py` scripts compare detector metrics, window sizes,
thresholds, and optional smoothing on `test_data.csv`. Run them from the
repository environment after installing StePy and its plotting dependencies.

The broader seeded simulation benchmark is implemented in
`benchmarks/benchmark_effect_detectors.py`. Its generated results are written
to `calibrations/detector_benchmarks/`, while the reviewed documentation plots
are stored separately under `docs/_static/benchmarks/`.
