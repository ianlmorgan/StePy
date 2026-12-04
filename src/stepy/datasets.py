"""Packaged example trajectories used by StePy tutorials and documentation."""

from importlib.resources import as_file, files

import numpy as np


_EXAMPLE_FILES = {
    "linear": "linear_step.txt",
    "instantaneous": "instantaneous_step.txt",
    "single_instantaneous": "single_instantaneous.npz",
    "single_linear": "single_linear.npz",
    "multiple_instantaneous": "multiple_instantaneous.npz",
    "multiple_linear": "multiple_linear.npz",
}

_SIMULATION_EXAMPLES = (
    "single_instantaneous",
    "single_linear",
    "multiple_instantaneous",
    "multiple_linear",
)


def available_example_data():
    """Return the names accepted by :func:`load_example_data`.

    Returns
    -------
    tuple of str
        Available example trajectory names in alphabetical order.
    """
    return tuple(sorted(_EXAMPLE_FILES))


def available_simulation_examples():
    """Return the names of examples that include simulation ground truth."""
    return _SIMULATION_EXAMPLES


def load_example_data(name):
    """Load a packaged example single-molecule trajectory.

    Parameters
    ----------
    name : str
        Example returned by :func:`available_example_data`. Simulation examples
        return their noisy ``time`` and ``trace`` arrays through this function;
        use :func:`load_simulation_example` to also access ground truth.

    Returns
    -------
    time : numpy.ndarray
        One-dimensional time coordinates.
    trace : numpy.ndarray
        One-dimensional simulated signal values.

    Raises
    ------
    ValueError
        If ``name`` does not identify a packaged example.
    RuntimeError
        If the packaged resource does not contain the expected two rows.
    """
    try:
        filename = _EXAMPLE_FILES[name]
    except (KeyError, TypeError):
        choices = ", ".join(repr(value) for value in available_example_data())
        raise ValueError(
            f"Unknown example data {name!r}. Available examples: {choices}"
        ) from None

    resource = files("stepy.data").joinpath(filename)
    if filename.endswith(".npz"):
        values = _load_simulation_arrays(resource)
        return values["time"], values["trace"]

    with resource.open("r", encoding="utf-8") as stream:
        values = np.loadtxt(stream)

    if values.ndim != 2 or values.shape[0] != 2:
        raise RuntimeError(
            f"Example data {name!r} must contain two rows: time and trace"
        )
    time, trace = values
    return time.copy(), trace.copy()


def load_simulation_example(name):
    """Load a packaged simulation together with its ground-truth parameters.

    Parameters
    ----------
    name : str
        Name returned by :func:`available_simulation_examples`.

    Returns
    -------
    stepy.simulation.SimulationResult
        Noisy and clean traces plus the exact step times, sizes, and widths.

    Raises
    ------
    ValueError
        If ``name`` is not a packaged simulation example.
    """
    if name not in _SIMULATION_EXAMPLES:
        choices = ", ".join(repr(value) for value in _SIMULATION_EXAMPLES)
        raise ValueError(
            f"Unknown simulation example {name!r}. Available examples: {choices}"
        )

    # Import locally so this focused loader module remains independently usable.
    from .simulation import SimulationResult

    resource = files("stepy.data").joinpath(_EXAMPLE_FILES[name])
    return SimulationResult(**_load_simulation_arrays(resource))


def _load_simulation_arrays(resource):
    """Copy arrays from a packaged NumPy archive before closing it."""
    with as_file(resource) as path:
        with np.load(path) as archive:
            keys = (
                "time",
                "trace",
                "clean_trace",
                "step_times",
                "step_sizes",
                "step_widths",
            )
            return {key: archive[key].copy() for key in keys}
