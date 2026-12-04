"""Tests for example data included in installed StePy distributions."""

import numpy as np
import pytest

from stepy.datasets import (
    available_example_data,
    available_simulation_examples,
    load_example_data,
    load_simulation_example,
)


def test_all_named_examples_load_as_matching_one_dimensional_arrays():
    for name in available_example_data():
        time, trace = load_example_data(name)

        assert time.ndim == trace.ndim == 1
        assert time.shape == trace.shape
        assert time.size > 0


def test_simulation_example_loader_preserves_ground_truth():
    for name in available_simulation_examples():
        result = load_simulation_example(name)
        time, trace = load_example_data(name)

        np.testing.assert_array_equal(result.time, time)
        np.testing.assert_array_equal(result.trace, trace)
        assert result.step_times.shape == result.step_sizes.shape
        assert result.step_times.shape == result.step_widths.shape


def test_dataset_loaders_report_unknown_names():
    with pytest.raises(ValueError, match="Unknown example data"):
        load_example_data("missing")
    with pytest.raises(ValueError, match="Unknown simulation example"):
        load_simulation_example("linear")

