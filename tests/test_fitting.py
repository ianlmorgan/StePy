"""Tests for regional models and continuous global refinement."""

from types import SimpleNamespace

import numpy as np
import pytest
from lmfit import Parameters

from stepy.fitting import (
    RegionalFitResult,
    fit_regions,
    global_objective,
    global_step_model,
    refine_global_fit,
    regional_objective,
    step_model,
    summarize_global_fit,
    summarize_regional_fit,
)


def _regional_parameters(baseline=2.0, amplitude=3.0, center=5.0, sigma=1.0):
    """Create a minimal lmfit parameter collection for one transition."""
    params = Parameters()
    params.add("baseline", value=baseline)
    params.add("amplitude", value=amplitude)
    params.add("center", value=center)
    params.add("sigma", value=sigma)
    return params


def test_regional_objective_is_zero_for_the_generating_model():
    xdata = np.linspace(0.0, 10.0, 101)
    params = _regional_parameters()
    ydata = step_model(xdata, 2.0, 3.0, 5.0, 1.0, form="linear")

    residual = regional_objective(params, xdata, ydata, form="linear")

    np.testing.assert_allclose(residual, 0.0)


def test_global_model_adds_each_step_to_one_baseline():
    xdata = np.linspace(0.0, 10.0, 101)
    params = Parameters()
    params.add("baseline", value=1.0)
    params.add("s0_amplitude", value=2.0)
    params.add("s0_center", value=3.0)
    params.add("s0_sigma", value=0.5)
    params.add("s1_amplitude", value=-1.0)
    params.add("s1_center", value=7.0)
    params.add("s1_sigma", value=1.0)

    expected = np.full_like(xdata, 1.0)
    expected += step_model(xdata, 0.0, 2.0, 3.0, 0.5, form="linear")
    expected += step_model(xdata, 0.0, -1.0, 7.0, 1.0, form="linear")
    fitted = global_step_model(xdata, params, nsteps=2, form="linear")

    np.testing.assert_allclose(fitted, expected)
    np.testing.assert_allclose(
        global_objective(params, xdata, expected, 2, form="linear"),
        0.0,
    )


def test_regional_and_global_fits_recover_a_clean_linear_step():
    time = np.linspace(0.0, 10.0, 201)
    trace = step_model(time, 2.0, 3.0, 5.0, 1.0, form="linear")
    metric = np.zeros_like(time)
    metric[np.argmin(np.abs(time - 5.0))] = 10.0

    regional = fit_regions(
        time,
        trace,
        metric,
        regions=[[60, 141]],
        form="linear",
        fixed_step_width=1.0,
    )
    global_output = refine_global_fit(time, trace, regional)

    assert regional.nsteps == 1
    assert regional.outputs[0].params["amplitude"].value == pytest.approx(
        3.0, abs=0.05
    )
    assert regional.outputs[0].params["center"].value == pytest.approx(5.0, abs=0.05)
    assert global_output.params["s0_amplitude"].value == pytest.approx(3.0, abs=0.05)
    assert global_output.params["s0_center"].value == pytest.approx(5.0, abs=0.05)


def test_fit_regions_omits_regions_with_too_few_finite_samples():
    time = np.arange(6.0)
    trace = np.array([0.0, np.nan, np.nan, 1.0, np.nan, 1.0])
    metric = np.ones(6)

    result = fit_regions(time, trace, metric, regions=[[0, 6]])

    assert result.nsteps == 0
    assert result.regions.shape == (0, 2)


@pytest.mark.parametrize(
    "arguments",
    [
        {"min_step_size": 2.0, "max_step_size": 1.0},
        {"fixed_step_width": -1.0},
        {"max_step_width": 0.0},
    ],
)
def test_fit_regions_validates_parameter_bounds(arguments):
    with pytest.raises(ValueError):
        fit_regions(
            time=np.arange(5.0),
            trace=np.arange(5.0),
            metric=np.ones(5),
            regions=[],
            **arguments,
        )


def test_refine_global_fit_requires_a_regional_step():
    empty = RegionalFitResult(
        outputs=[],
        regions=np.empty((0, 2), dtype=int),
        xdata=[],
        ydata=[],
        form="linear",
    )

    with pytest.raises(ValueError, match="at least one regional fit"):
        refine_global_fit(np.arange(5.0), np.zeros(5), empty)


def test_fit_summaries_have_consistent_arrays_and_final_unknown_dwell():
    first = SimpleNamespace(params=_regional_parameters(amplitude=2.0, center=3.0))
    second = SimpleNamespace(params=_regional_parameters(amplitude=4.0, center=8.0))
    regional = RegionalFitResult(
        outputs=[first, second],
        regions=np.array([[1, 5], [6, 10]]),
        xdata=[],
        ydata=[],
        form="linear",
    )

    regional_summary = summarize_regional_fit(regional)

    np.testing.assert_array_equal(regional_summary["step_sizes"], [2.0, 4.0])
    np.testing.assert_allclose(regional_summary["dwell_times"][:-1], [5.0])
    assert np.isnan(regional_summary["dwell_times"][-1])

    global_params = Parameters()
    global_params.add("s0_amplitude", value=2.0)
    global_params.add("s0_center", value=3.0)
    global_params.add("s0_sigma", value=1.0)
    global_params.add("s1_amplitude", value=4.0)
    global_params.add("s1_center", value=8.0)
    global_params.add("s1_sigma", value=1.0)
    global_summary = summarize_global_fit(
        SimpleNamespace(params=global_params), nsteps=2
    )

    for key in regional_summary:
        np.testing.assert_allclose(
            regional_summary[key], global_summary[key], equal_nan=True
        )

