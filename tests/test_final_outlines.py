"""Drafts and publication must validate the simultaneous replacement of object masks."""
from itertools import permutations
import unittest

import numpy as np

from vesicle_outline import apply_outlines, extract_outline


class FinalOutlineTests(unittest.TestCase):
    def setUp(self):
        self.original = np.zeros((20, 26), np.int32)
        for ident, x in enumerate((2, 8, 14, 20), 1):
            self.original[5:9, x:x+4] = ident
        self.points = {i: extract_outline(self.original == i) for i in range(1, 5)}

    def test_three_way_exchange_in_all_orders(self):
        # No single one of these moves could be applied first to the original maps.
        target = {1: 2, 2: 3, 3: 1}
        expected = self.original.copy()
        for i, j in target.items():
            expected[self.original == j] = i
        for order in permutations(target):
            a, b = self.original.copy(), self.original.copy()
            placements = {i: {'status': 'old'} for i in range(1, 5)}
            apply_outlines(a, b, placements, {str(i): self.points[target[i]] for i in order}, np.eye(3))
            for result in (a, b):
                np.testing.assert_array_equal(result, expected)
            for i, j in target.items():
                np.testing.assert_array_equal(placements[i]['contour'], self.points[j])
            self.assertEqual(placements[4], {'status': 'old'})

    def test_one_pixel_between_final_edits_rejected_in_either_order_without_partial_update(self):
        # Edge-to-edge contact is legal; a single shared interior pixel is not.
        first = self.points[1]
        for shift, shared in (([3, 4], 0), ([3, 3], 1)):
            for order in ((1, 2), (2, 1)):
                edits = {str(i): first if i == 1 else first + shift for i in order}
                a, b = self.original.copy(), self.original.copy()
                placements = {1: {'status': 'old'}, 2: {'status': 'old'}}
                if shared:
                    with self.assertRaisesRegex(ValueError, r'Object 2 overlaps object 1 by 1 pixel\.'):
                        apply_outlines(a, b, placements, edits, np.eye(3))
                    np.testing.assert_array_equal(a, self.original)
                    np.testing.assert_array_equal(b, self.original)
                    self.assertEqual(placements, {1: {'status': 'old'}, 2: {'status': 'old'}})
                else:
                    apply_outlines(a, b, placements, edits, np.eye(3))
                    self.assertEqual(np.count_nonzero(b == 2), 16)

    def test_unedited_neighbor_protected_in_either_or_both_maps(self):
        for structural, measurement in ((True, False), (False, True), (True, True)):
            a, b = self.original.copy(), self.original.copy()
            if structural:
                a[8, 6] = 4
            if measurement:
                b[8, 6] = 4
            with self.assertRaisesRegex(ValueError, r'Object 1 overlaps object 4 by 1 pixel\.'):
                apply_outlines(a, b, {}, {'1': self.points[1] + [0, 1]}, np.eye(3))
