"""Tests for shared array-validation and region helpers."""

import numpy as np
import pytest

from stepy.utils import contiguous_true_regions, finite_pairs, validate_trajectory


def test_validate_trajectory_returns_matching_one_dimensional_arrays():
    time, trace = validate_trajectory([0, 1, 2], [3, 4, 5])

    np.testing.assert_array_equal(time, [0, 1, 2])
    np.testing.assert_array_equal(trace, [3, 4, 5])


@pytest.mark.parametrize(
    ("time", "trace"),
    [
        ([[0, 1]], [2, 3]),
        ([0, 1], [[2, 3]]),
        ([0, 1], [2]),
    ],
)
def test_validate_trajectory_rejects_incompatible_inputs(time, trace):
    with pytest.raises(ValueError):
        validate_trajectory(time, trace)


def test_finite_pairs_removes_samples_when_either_value_is_nonfinite():
    x = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
    y = np.array([5.0, np.inf, 7.0, 8.0, 9.0])

    finite_x, finite_y, mask = finite_pairs(x, y)

    np.testing.assert_array_equal(mask, [True, False, False, True, True])
    np.testing.assert_array_equal(finite_x, [0.0, 3.0, 4.0])
    np.testing.assert_array_equal(finite_y, [5.0, 8.0, 9.0])


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ([], np.empty((0, 2), dtype=int)),
        ([False, False], np.empty((0, 2), dtype=int)),
        ([True, True], np.array([[0, 2]])),
        (
            [True, False, True, True, False, True],
            np.array([[0, 1], [2, 4], [5, 6]]),
        ),
    ],
)
def test_contiguous_true_regions_returns_half_open_ranges(condition, expected):
    regions = contiguous_true_regions(condition)

    np.testing.assert_array_equal(regions, expected)
    assert regions.shape == expected.shape

