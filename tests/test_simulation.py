"""Tests for deterministic step-trace simulation."""

import numpy as np
import pytest

from stepy.simulation import simulate_exponential_steps, simulate_trace


def test_simulate_trace_generates_an_instantaneous_step():
    result = simulate_trace(
        duration=5.0,
        dt=1.0,
        step_times=2.0,
        step_sizes=3.0,
        baseline=1.0,
        noise_std=0.0,
    )

    np.testing.assert_array_equal(result.time, [0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(result.clean_trace, [1.0, 1.0, 4.0, 4.0, 4.0])
    np.testing.assert_array_equal(result.trace, result.clean_trace)


def test_simulate_trace_generates_a_centered_linear_transition():
    result = simulate_trace(
        duration=5.0,
        dt=1.0,
        step_times=2.0,
        step_sizes=2.0,
        step_widths=2.0,
        noise_std=0.0,
    )

    np.testing.assert_array_equal(result.clean_trace, [0.0, 0.0, 1.0, 2.0, 2.0])


def test_simulate_trace_sorts_steps_and_reproduces_seeded_noise():
    arguments = {
        "duration": 4.0,
        "dt": 0.5,
        "step_times": [3.0, 1.0],
        "step_sizes": [2.0, 1.0],
        "noise_std": 0.2,
        "noise_seed": 12,
    }

    first = simulate_trace(**arguments)
    second = simulate_trace(**arguments)

    np.testing.assert_array_equal(first.step_times, [1.0, 3.0])
    np.testing.assert_array_equal(first.step_sizes, [1.0, 2.0])
    np.testing.assert_array_equal(first.trace, second.trace)


@pytest.mark.parametrize(
    "arguments",
    [
        {"duration": 0},
        {"dt": 0},
        {"noise_std": -1},
        {"step_times": -1},
        {"step_widths": -1},
        {"step_times": [1, 2], "step_sizes": [1, 2, 3]},
    ],
)
def test_simulate_trace_rejects_invalid_parameters(arguments):
    with pytest.raises(ValueError):
        simulate_trace(**arguments)


def test_exponential_simulation_returns_only_observable_steps():
    result = simulate_exponential_steps(
        duration=3.0,
        dt=0.1,
        num_steps=20,
        mean_dwell_time=0.5,
        dwell_seed=2,
        noise_seed=3,
    )

    assert result.step_times.size <= 20
    assert np.all(result.step_times < 3.0)
    assert result.time.shape == result.trace.shape == result.clean_trace.shape

