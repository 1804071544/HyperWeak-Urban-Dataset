import unittest

import numpy as np

from data.weak_label_gen.Inexact import (
    ensure_min_points_per_class,
    generate_point_level_labels,
    point_labels_from_annotated,
    scribble_labels_from_annotated,
)


def _scene() -> np.ndarray:
    label = np.zeros((40, 60), dtype=np.int32)
    label[5:35, 5:45] = 1  # one large field: one object, one centre point
    for x in range(48, 58, 3):
        label[5:8, x:x + 2] = 2  # four small objects: four points
    label[38, 58] = 3  # a single labelled pixel
    return label


class InexactPointTopUpTest(unittest.TestCase):
    def test_single_object_class_gets_a_second_interior_point(self) -> None:
        label = _scene()
        points = generate_point_level_labels(label, show_progress=False)
        coords = np.argwhere(points == 1)
        self.assertEqual(len(coords), 2)
        self.assertTrue(np.all(label[coords[:, 0], coords[:, 1]] == 1))
        # Far from the centre point and away from the field's edge.
        self.assertGreater(float(np.linalg.norm(coords[0] - coords[1])), 8.0)
        for y, x in coords:
            self.assertTrue(5 + 3 <= y < 35 - 3 and 5 + 3 <= x < 45 - 3)
        # Classes with enough objects keep one point per object; one pixel stays one point.
        self.assertEqual(int(np.sum(points == 2)), 4)
        self.assertEqual(int(np.sum(points == 3)), 1)

    def test_top_up_is_deterministic_and_can_be_disabled(self) -> None:
        label = _scene()
        first = generate_point_level_labels(label, show_progress=False)
        second = generate_point_level_labels(label, show_progress=False)
        self.assertTrue(np.array_equal(first, second))
        plain = generate_point_level_labels(label, show_progress=False, min_points_per_class=0)
        self.assertEqual(int(np.sum(plain == 1)), 1)

    def test_points_from_a_skip_small_regions_and_top_up_sparse_classes(self) -> None:
        label = _scene()
        annotated = label != 0
        annotated[:, 25:45] = False  # only the left part of the field is in A
        points = point_labels_from_annotated(label, annotated)
        self.assertFalse(np.any((points != 0) & ~annotated))
        # The field's A region (>= 9 px) gets its centre point plus one top-up point.
        self.assertEqual(int(np.sum(points == 1)), 2)
        # Class 2: four 6-px objects (< 9 px): no region points, two top-up points.
        self.assertEqual(int(np.sum(points == 2)), 2)
        # Class 3: a single labelled pixel keeps it.
        self.assertEqual(int(np.sum(points == 3)), 1)
        np.testing.assert_array_equal(points, point_labels_from_annotated(label, annotated))

    def test_scribbles_from_a_are_one_jittered_stroke_per_region(self) -> None:
        label = np.zeros((60, 80), dtype=np.int32)
        label[10:16, 5:75] = 1  # a long road: one stroke along it
        label[30:50, 10:30] = 2
        label[30:50, 50:70] = 2  # two class-2 regions: two strokes
        label[55, 5:7] = 3  # a 2-px class: topped up to two pixels
        annotated = label != 0
        test = np.zeros(label.shape, dtype=bool)
        test[:, 76:] = True
        annotated &= ~test
        strokes = [scribble_labels_from_annotated(label, annotated, seed, test_mask=test) for seed in range(6)]
        np.testing.assert_array_equal(strokes[0], scribble_labels_from_annotated(label, annotated, 0, test_mask=test))
        lengths = set()
        for scribble in strokes:
            self.assertFalse(np.any(scribble[test]))
            self.assertEqual(int(np.sum(scribble == 3)), 2)
            road = scribble == 1
            self.assertLessEqual(int(road.sum(axis=0).max()), 1)  # one path along the road, no branches
            lengths.add(int(road.sum()))
            for x0 in (10, 50):  # one connected stroke inside each class-2 region
                part = scribble[28:52, x0 - 2:x0 + 22] == 2
                self.assertGreater(int(part.sum()), 0)
        self.assertGreater(len(lengths), 1)  # end jitter trims and extends the strokes
        plain = scribble_labels_from_annotated(label, annotated, 0, end_jitter=0.0, test_mask=test)
        self.assertTrue(np.all(label[plain != 0] == plain[plain != 0]))  # no jitter: no extension errors

    def test_existing_points_are_kept(self) -> None:
        label = _scene()
        points = np.zeros_like(label)
        points[20, 25] = 1
        ensure_min_points_per_class(points, label, min_points=3)
        self.assertEqual(points[20, 25], 1)
        self.assertEqual(int(np.sum(points == 1)), 3)


if __name__ == "__main__":
    unittest.main()
