# StePy

StePy detects and fits state changes in noisy single-molecule trajectories. It
was developed for topoisomerase-mediated DNA relaxation experiments, where
individual enzymatic events can produce step-like changes in a measured signal.
The same workflow can be useful for other trajectories with approximately
stable states separated by resolvable transitions, including myosin stepping
and related molecular-motor experiments.

StePy supports both transitions that are effectively instantaneous at the
experimental sampling rate and transitions that occur over a measurable time
interval. Positive and negative signal changes can be fitted.

## Analysis workflow

StePy separates detection from fitting so each stage can be inspected:

1. Adjacent rolling windows are compared with a standardized effect score to
   identify candidate transition regions.
2. Regional fitting estimates the baseline, amplitude, center, and width of
   each candidate transition independently.
3. Optional global refinement uses the regional estimates to fit one
   continuous additive-step model to the complete trajectory.

A detection region is a window in which a change may occur; its size is not an
estimate of the physical transition duration. The transition width comes from
the fitted step model.

Current features include:

- Rolling mean/SD effect detection using Cohen's d
- Robust rolling median/MAD effect detection
- Optional rolling t-test detection with automatic thresholding
- Linear, arctangent, error-function, and logistic step shapes through lmfit
- Independent regional fits and optional global refinement
- Instantaneous steps represented by a fixed width of zero
- Reproducible NumPy-based trajectory simulation
- Packaged example trajectories with known simulation ground truth

## Installation

StePy requires Python 3.10 or newer. From a clone of the repository, install
the core package with:

```console
python -m pip install .
```

Matplotlib-based plotting is optional:

```console
python -m pip install ".[plot]"
```

For an editable development installation with the test, formatting, plotting,
and notebook dependencies:

```console
python -m pip install --editable ".[dev]"
```

## Documentation

The [StePy documentation](https://ianlmorgan.github.io/StePy/) includes the
analysis workflow, detector-selection guidance, visual simulation benchmarks,
and the public API reference.

## Quick start

The main `FitSignal` interface detects candidate changes during construction.
Fitting is then performed explicitly so regional results can be reviewed before
global refinement:

```python
from stepy import FitSignal, load_example_data

time, trace = load_example_data("linear")

analysis = FitSignal(time, trace, window_length=50)
analysis.fit_regional()
analysis.refine_global()

print(analysis.results["step_sizes"])
print(analysis.results["step_starts"])
print(analysis.results["step_widths"])
```

The `results` dictionary provides fitted step sizes, transition centers,
transition widths, and center-to-center dwell times. The underlying lmfit
results remain available for inspecting parameter bounds, uncertainties,
correlations, and residual statistics.

The original lowercase `fit_signal` name remains available as a compatibility
alias, but new code should use `FitSignal`.

### Detection methods

The default `mean_effect` detector reports the difference between adjacent
window means in units of their pooled standard deviation (Cohen's d). An effect
threshold of 1 therefore represents a mean change of approximately one local
noise standard deviation:

```python
analysis = FitSignal(
    time,
    trace,
    method="mean_effect",
    window_length=100,
    threshold=1.0,
)
```

For trajectories containing spikes or heavy-tailed noise, `median_effect`
uses window medians and pooled scaled MAD instead:

```python
robust_analysis = FitSignal(
    time,
    trace,
    method="median_effect",
    window_length=100,
    threshold=1.0,
    noise_floor=0.1,
)
```

Both effect detectors use a lower support threshold to define the full extent
of a candidate region and the main threshold to decide whether it is retained.
Qualified broad regions are split at sufficiently prominent metric valleys by
default so nearby transitions can be represented individually. Set
`split_regions=False` to preserve merged regions instead.

Every detector uses a fixed threshold by default. Pass `threshold="otsu"` to
request a conservative per-trace threshold that can raise, but never lower,
the method's evidence floor: 1 for the effect scores and 5 for the t-test.
The benchmarks found little change for effect detectors except in selected
short-window, outlier-contaminated cases. Guarded Otsu can suppress false
regions, but it may also miss gradual or closely spaced steps.

The historical significance-based detector remains available explicitly with
`method="ttest"`. It uses a fixed `-log10(p)` threshold of 5 by default.
Set `otsu_min_threshold=None` together with `threshold="otsu"` only when
unguarded Otsu behavior is specifically required. See the
[detector guide](https://morganil.github.io/StePy/detection_methods.html) for
benchmark-based guidance.

Detection metrics are not smoothed by default, preserving their direct effect
size or p-value interpretation and temporal resolution. Optional Gaussian
smoothing can be requested in sample units when a trajectory requires it:

```python
smoothed = FitSignal(
    time,
    trace,
    method="mean_effect",
    smooth_sigma=2.0,
)
```

### Plotting

Diagnostic and fit-only figures use the same publication-oriented style. The
figure width and height are specified in inches, and linking-number tick
spacing is opt-in so other single-molecule signals retain automatic scaling:

```python
fig, axes = analysis.plot(
    figsize=(7.2, 4.5),
    xlabel="Time (s)",
    ylabel=r"Linking-number change, $\Delta Lk$",
    y_tick_interval=2,
)

fig, axis = analysis.plot(
    kind="fit",
    figsize=(7.2, 3.2),
    xlabel="Time (s)",
    ylabel=r"Linking-number change, $\Delta Lk$",
    y_tick_interval=2,
)
```

Fitted datasets can also be drawn on one axis. Baseline subtraction is
optional and is disabled unless an initial duration is supplied:

```python
from stepy.plotting import plot_fit_comparison

fig, axis = plot_fit_comparison(
    [analysis_a, analysis_b],
    labels=["Condition A", "Condition B"],
    figsize=(7.2, 3.4),
    baseline_duration=0.5,
    y_tick_interval=2,
)
```

## Regional and global fitting

Regional fitting treats each candidate transition independently. It is useful
for inspecting individual events, isolating unsuccessful fits, and generating
initial parameter estimates.

Global refinement co-fits all accepted transitions against the finite samples
in the complete trajectory. The current global model contains one initial
baseline plus additive positive or negative steps. It is most appropriate when
baseline drift is small or has been removed during preprocessing.

## Tutorials and example data

- [State-change detection and fitting tutorial](examples/tutorial.ipynb)
- [Trajectory simulation tutorial](examples/simulation_tutorial.ipynb)

The packaged examples can be loaded with `load_example_data`. Simulated
examples also expose their noise-free trajectory and ground-truth step times,
sizes, and widths through `load_simulation_example`.

## Scope and interpretation

StePy is intended for approximately stepwise trajectories. Its rolling
detectors assume that adjacent windows provide meaningful local comparisons,
so the method, window length, threshold, and optional noise floor should be
selected in the context of the sampling interval, expected event duration,
signal-to-noise ratio, and desired false-positive tolerance. Effect thresholds
describe change magnitude but do not represent a fixed false-positive
probability.

Automatic detection and fit statistics should be reviewed alongside the raw
trajectory, residuals, and an experiment-appropriate noise model. StePy does
not replace instrument-specific preprocessing or biological validation.

## Development

Contributions, bug reports, and new detection methods are welcome.
