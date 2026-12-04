"""Optional utilities for simulating noisy stepwise trajectories.

This module depends only on NumPy and remains independent of fitting and
plotting. Its public helpers are also available from the :mod:`stepy` package
namespace for convenient tutorial and application imports.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationResult:
    """Arrays describing a simulated stepwise trajectory.

    Attributes
    ----------
    time : numpy.ndarray
        Simulation time coordinates.
    trace : numpy.ndarray
        Noisy simulated signal.
    clean_trace : numpy.ndarray
        Noise-free signal used to generate ``trace``.
    step_times : numpy.ndarray
        Center time of each transition.
    step_sizes : numpy.ndarray
        Additive signal change at each transition.
    step_widths : numpy.ndarray
        Full duration of each linear transition. A value of zero represents an
        instantaneous jump.
    """

    time: np.ndarray
    trace: np.ndarray
    clean_trace: np.ndarray
    step_times: np.ndarray
    step_sizes: np.ndarray
    step_widths: np.ndarray


def simulate_trace(
    duration=10.0,
    dt=0.01,
    step_times=5.0,
    step_sizes=1.0,
    step_widths=0.0,
    baseline=0.0,
    noise_std=1.0,
    noise_seed=None,
):
    """Simulate a noisy trajectory with specified additive steps.

    Each step is centered at its corresponding ``step_times`` value. A width
    of zero creates an instantaneous jump. A positive width creates a linear
    increase or decrease from ``center - width / 2`` through
    ``center + width / 2``.

    Parameters
    ----------
    duration : float, optional
        Total simulated time. The endpoint is excluded.
    dt : float, optional
        Time between samples.
    step_times : float or array_like, optional
        Center time for each transition.
    step_sizes : float or array_like, optional
        Additive signal changes. A scalar is applied to every step.
    step_widths : float or array_like, optional
        Transition durations. A scalar is applied to every step.
    baseline : float, optional
        Initial signal level.
    noise_std : float, optional
        Standard deviation of additive zero-mean Gaussian noise.
    noise_seed : int or numpy.random.SeedSequence, optional
        Seed used by NumPy's random number generator.

    Returns
    -------
    SimulationResult
        Noisy and noise-free signals together with the ground-truth step
        parameters.
    """
    duration = _positive_float(duration, "duration")
    dt = _positive_float(dt, "dt")
    baseline = _finite_float(baseline, "baseline")
    noise_std = _finite_float(noise_std, "noise_std")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")

    times = _step_times(step_times, duration)
    sizes = _broadcast_parameter(step_sizes, times.size, "step_sizes")
    widths = _broadcast_parameter(step_widths, times.size, "step_widths")
    if np.any(widths < 0):
        raise ValueError("step_widths must be non-negative")

    order = np.argsort(times)
    times = times[order]
    sizes = sizes[order]
    widths = widths[order]

    time = np.arange(0.0, duration, dt)
    clean_trace = np.full(time.shape, baseline, dtype=float)
    for center, amplitude, width in zip(times, sizes, widths):
        if width == 0:
            fraction = time >= center
        else:
            start = center - width / 2
            fraction = np.clip((time - start) / width, 0.0, 1.0)
        clean_trace += amplitude * fraction

    generator = np.random.default_rng(noise_seed)
    noise = generator.normal(loc=0.0, scale=noise_std, size=time.size)
    trace = clean_trace + noise
    return SimulationResult(
        time=time,
        trace=trace,
        clean_trace=clean_trace,
        step_times=times,
        step_sizes=sizes,
        step_widths=widths,
    )


def simulate_exponential_steps(
    duration=20.0,
    dt=0.01,
    num_steps=10,
    mean_dwell_time=1.0,
    start_time=0.0,
    step_size=1.0,
    step_width=0.0,
    baseline=0.0,
    noise_std=1.0,
    dwell_seed=None,
    noise_seed=None,
):
    """Simulate steps separated by exponentially distributed dwell times.

    Step times are cumulative exponential waiting times after ``start_time``.
    Steps falling at or beyond ``duration`` are omitted from the returned
    trajectory and ground truth.

    Parameters
    ----------
    duration, dt : float, optional
        Total time and sample interval.
    num_steps : int, optional
        Maximum number of step times to draw.
    mean_dwell_time : float, optional
        Mean of the exponential dwell-time distribution.
    start_time : float, optional
        Time before accumulation of the first sampled dwell time.
    step_size : float, optional
        Additive change applied at every observable step.
    step_width : float, optional
        Width applied to every step; zero creates instantaneous jumps.
    baseline, noise_std : float, optional
        Initial signal level and Gaussian noise standard deviation.
    dwell_seed, noise_seed : int or numpy.random.SeedSequence, optional
        Independent random seeds for dwell times and measurement noise.

    Returns
    -------
    SimulationResult
        Simulated signal and observable ground-truth steps.
    """
    duration = _positive_float(duration, "duration")
    mean_dwell_time = _positive_float(mean_dwell_time, "mean_dwell_time")
    start_time = _finite_float(start_time, "start_time")
    if start_time < 0 or start_time >= duration:
        raise ValueError("start_time must satisfy 0 <= start_time < duration")
    if not isinstance(num_steps, (int, np.integer)) or num_steps < 0:
        raise ValueError("num_steps must be a non-negative integer")

    dwell_generator = np.random.default_rng(dwell_seed)
    dwell_times = dwell_generator.exponential(mean_dwell_time, num_steps)
    step_times = start_time + np.cumsum(dwell_times)
    step_times = step_times[step_times < duration]
    return simulate_trace(
        duration=duration,
        dt=dt,
        step_times=step_times,
        step_sizes=step_size,
        step_widths=step_width,
        baseline=baseline,
        noise_std=noise_std,
        noise_seed=noise_seed,
    )


def _step_times(values, duration):
    """Validate and return one-dimensional transition times."""
    times = np.asarray(values, dtype=float)
    if times.ndim == 0:
        times = times.reshape(1)
    if times.ndim != 1:
        raise ValueError("step_times must be a scalar or one-dimensional")
    if not np.all(np.isfinite(times)):
        raise ValueError("step_times must contain only finite values")
    if np.any(times < 0) or np.any(times >= duration):
        raise ValueError("step_times must satisfy 0 <= time < duration")
    return times


def _broadcast_parameter(values, size, name):
    """Broadcast a scalar or validate one value for each step."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = np.full(size, array.item(), dtype=float)
    elif array.ndim != 1 or array.size != size:
        raise ValueError(f"{name} must be a scalar or have one value per step")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _positive_float(value, name):
    """Return a finite positive float."""
    value = _finite_float(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _finite_float(value, name):
    """Return a scalar finite float."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite scalar") from None
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    return value
