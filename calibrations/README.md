# Calibration analyses

This directory contains reproducible analyses of experimental or calibration
trajectories. It is intentionally separate from `src/stepy`, so calibration
inputs and generated results are not installed as part of the Python package.

Each analysis should record its input, detector settings, fitted parameters,
and diagnostic figures. The source trajectory for the current analysis remains
in the repository-level `data/` directory.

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

Both PNG and editable SVG examples are written to
`calibrations/plot_style_examples/`.

