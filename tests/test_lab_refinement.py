import numpy as np
from numpy.testing import assert_array_equal

from evaluation.lab_refinement import otsu_mask, symmetric_local_distance


def test_isolated_addition_and_removal_are_symmetric_even_at_border():
    a = np.zeros((3, 3, 3), np.float32)
    b = a.copy()
    b[0, 0, 1] = 12
    expected = np.zeros((3, 3), np.float32)
    expected[0, 0] = 12
    assert_array_equal(symmetric_local_distance(a, b), expected)
    assert_array_equal(symmetric_local_distance(b, a), expected)


def test_existing_nearby_color_can_hide_a_small_edit():
    a = np.zeros((1, 5, 3), np.float32)
    a[0, 1, 2] = 12
    b = a.copy()
    b[0, 2, 2] = 12
    assert np.linalg.norm(a - b, axis=2)[0, 2] == 12
    assert_array_equal(symmetric_local_distance(a, b), np.zeros((1, 5), np.float32))


def test_minimum_threshold_abstains_on_low_evidence():
    values = np.array([[0, 1, 2]], np.float32)
    assert otsu_mask(values, 0)[1].any()
    cutoff, mask = otsu_mask(values, 2.3)
    assert cutoff == 2.3
    assert not mask.any()

