import numpy as np
from numpy.testing import assert_array_equal

from evaluation.lab_threshold_sensitivity import matched_distance


def test_radius_two_matches_direct_bidirectional_search_at_borders():
    a = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
    b = a[:, ::-1].copy()
    expected = np.empty(a.shape[:2], dtype=np.float32)
    for y, x in np.ndindex(expected.shape):
        region = np.s_[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        forward = np.linalg.norm(a[y, x] - b[region], axis=2).min()
        reverse = np.linalg.norm(b[y, x] - a[region], axis=2).min()
        expected[y, x] = max(forward, reverse)
    assert_array_equal(matched_distance(a, b, 2), expected)
    assert_array_equal(matched_distance(b, a, 2), expected)


def test_radius_two_can_hide_a_small_two_pixel_displacement():
    a = np.zeros((1, 6, 3), np.float32)
    b = a.copy()
    a[0, 1, 1] = 12
    b[0, 3, 1] = 12
    assert np.count_nonzero(matched_distance(a, b, 1)) == 2
    assert not matched_distance(a, b, 2).any()

