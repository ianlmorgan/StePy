"""Detect, fit, and simulate changes in single-molecule trajectories.

The package namespace contains the stable, user-facing StePy API. Lower-level
algorithm helpers remain available from their focused modules.
"""

from importlib.metadata import (
    PackageNotFoundError as _PackageNotFoundError,
    version as _distribution_version,
)

from .datasets import (
    available_example_data,
    available_simulation_examples,
    load_example_data,
    load_simulation_example,
)
from .detection import (
    DetectionResult,
    detect_mean_effect_steps,
    detect_median_effect_steps,
    detect_steps,
    detect_ttest_steps,
    rolling_mean_effect,
    rolling_median_effect,
    rolling_ttest,
)
from .fitting import (
    RegionalFitResult,
    fit_regions,
    global_step_model,
    refine_global_fit,
    step_model,
    summarize_global_fit,
    summarize_regional_fit,
)
from .methods import FitSignal, fit_signal
from .simulation import (
    SimulationResult,
    simulate_exponential_steps,
    simulate_trace,
)


try:
    __version__ = _distribution_version("stepy")
except _PackageNotFoundError:
    # Source trees that have not been installed do not have distribution
    # metadata. Avoid duplicating the version declared in pyproject.toml.
    __version__ = "unknown"

__all__ = [
    "DetectionResult",
    "FitSignal",
    "RegionalFitResult",
    "SimulationResult",
    "__version__",
    "available_example_data",
    "available_simulation_examples",
    "detect_mean_effect_steps",
    "detect_median_effect_steps",
    "detect_steps",
    "detect_ttest_steps",
    "fit_regions",
    "fit_signal",
    "global_step_model",
    "load_example_data",
    "load_simulation_example",
    "refine_global_fit",
    "rolling_mean_effect",
    "rolling_median_effect",
    "rolling_ttest",
    "simulate_exponential_steps",
    "simulate_trace",
    "step_model",
    "summarize_global_fit",
    "summarize_regional_fit",
]
