import hashlib
import unittest

import numpy as np

from data.weak_label_gen.Inaccurate import (
    boundary_noise_labels,
    generate_inaccurate_labels,
    stacked_mixed_noise,
)
from data.weak_label_gen.legacy_class_noise import legacy_class_noise


def _scene(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four classes of blocks, a test strip on the right and A = the dev blocks."""
    labels = np.zeros((72, 96), dtype=np.uint8)
    labels[4:34, 4:34] = 1
    labels[4:34, 38:68] = 2
    labels[38:68, 4:34] = 3
    labels[38:68, 38:68] = 4
    labels[10:60, 72:92] = 2  # test object
    labels[20:24, 8:30] = 3  # 4-px strip of class 3 inside class 1
    test = np.zeros(labels.shape, dtype=bool)
    test[:, 70:] = True
    annotated = (labels != 0) & ~test
    rng = np.random.default_rng(seed)
    hsi = (rng.random((*labels.shape, 4)) + labels[..., None]).astype(np.float32)
    return labels, annotated, test, hsi


def _generate(labels, annotated, test, hsi, seed=5, **kwargs):
    return generate_inaccurate_labels(
        hsi, labels, annotated, class_noise_seed=seed, boundary_seed=seed + 1, test_mask=test,
        show_progress=False, **kwargs,
    )


class InaccurateGenerationTests(unittest.TestCase):
    def test_every_setting_uses_the_40_percent_budget_of_a(self) -> None:
        labels, annotated, test, hsi = _scene()
        maps, stats = _generate(labels, annotated, test, hsi)
        a_map = np.where(annotated, labels, 0)
        n_a = int(annotated.sum())
        for name in ("symmetric_noise_labels", "asymmetric_noise_labels"):
            flipped = maps[name] != a_map
            self.assertEqual(int(flipped.sum()), int(n_a * 0.40), name)
            self.assertFalse(np.any(flipped & ~annotated), name)  # class noise changes A pixels only
        boundary = maps["boundary_noise_labels"]
        # Added, removed and relabelled pixels all count towards the boundary budget.
        self.assertAlmostEqual(np.count_nonzero(boundary != a_map) / n_a, stats["boundary"]["changed"])
        self.assertAlmostEqual(stats["boundary"]["changed"], 0.40, delta=0.01)
        self.assertAlmostEqual(stats["mixed"]["class_flipped"], 0.40, delta=0.01)
        self.assertGreater(stats["mixed"]["changed"], stats["boundary"]["changed"])
        for name, raster in maps.items():
            if name != "noise_type_mask":
                self.assertFalse(np.any(raster[test] != 0), name)  # no label on test pixels

    def test_mixed_noise_is_class_noise_stacked_on_the_boundary_noise(self) -> None:
        labels, annotated, test, hsi = _scene()
        maps, _ = _generate(labels, annotated, test, hsi)
        a_map = np.where(annotated, labels, 0)
        boundary, mixed, kind = maps["boundary_noise_labels"], maps["inaccurate_labels"], maps["noise_type_mask"]
        np.testing.assert_array_equal(mixed != 0, boundary != 0)  # flips relabel, never erase
        self.assertTrue(np.all(mixed[kind == 0] == a_map[kind == 0]))
        self.assertTrue(np.all(mixed[kind == 3] == boundary[kind == 3]))
        self.assertTrue(np.all(boundary[kind == 3] != a_map[kind == 3]))
        flipped = (kind == 1) | (kind == 2)
        self.assertTrue(np.all(mixed[flipped] != boundary[flipped]))
        n_sym, n_asym = int(np.sum(kind == 1)), int(np.sum(kind == 2))
        self.assertLessEqual(abs(n_sym - n_asym), 1)

    def test_generation_is_deterministic_and_rejects_bad_input(self) -> None:
        labels, annotated, test, hsi = _scene()
        first, _ = _generate(labels, annotated, test, hsi)
        second, _ = _generate(labels, annotated, test, hsi)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name], name)
        other, _ = _generate(labels, annotated, test, hsi, seed=9)
        self.assertFalse(np.array_equal(first["boundary_noise_labels"], other["boundary_noise_labels"]))
        with self.assertRaisesRegex(ValueError, "overlaps the test"):
            _generate(labels, annotated | test, test, hsi)
        with self.assertRaises(ValueError):
            _generate(labels, annotated, test, hsi, noise_ratio=1.1)

    def test_asymmetric_centroids_use_clean_a_only(self) -> None:
        labels, annotated, test, hsi = _scene()
        changed = hsi.copy()
        changed[~annotated] = 999.0  # spectra outside A must not matter
        a, _ = _generate(labels, annotated, test, hsi)
        b, _ = _generate(labels, annotated, test, changed)
        np.testing.assert_array_equal(a["asymmetric_noise_labels"], b["asymmetric_noise_labels"])

    def test_legacy_class_noise_is_frozen(self) -> None:
        # The 2026-10 generator draws the sym / asym labels of the official-test datasets:
        # any change to its random stream changes those labels.
        labels, annotated, _, hsi = _scene()
        sym, asym = legacy_class_noise(hsi, np.where(annotated, labels, 0), 1234, show_progress=False)
        digest = hashlib.sha256(np.ascontiguousarray(sym, np.int64).tobytes()
                                + np.ascontiguousarray(asym, np.int64).tobytes()).hexdigest()
        self.assertEqual(digest, LEGACY_DIGEST)

    def test_boundary_moves_both_ways_along_the_normal_and_keeps_centre_lines(self) -> None:
        labels, annotated, test, _ = _scene()
        valid = np.ones(labels.shape, dtype=bool)
        valid[:, 0:2] = False
        a_map = np.where(annotated, labels, 0)
        out, stats = boundary_noise_labels(labels, annotated, test, valid, seed=3)
        moved = out != a_map
        self.assertAlmostEqual(stats["changed"], 0.40, delta=0.01)
        self.assertTrue(np.any(moved & (a_map == 0)))  # parts grow into the background
        self.assertTrue(np.any(moved & (a_map != 0) & (out == 0)))  # and recede
        self.assertFalse(np.any(moved & ~valid))  # moves only reach valid pixels
        self.assertFalse(np.any(out[test]))
        # move = 0.5: the 4-px strip keeps its centre line wherever it changes.
        strip = out[20:24, 10:28] == 3
        self.assertTrue(np.all(strip.any(axis=0)))
        # 1-2 px wide parts never change.
        thin = np.zeros((40, 40), dtype=np.uint8)
        thin[5:35, 10:12] = 1
        thin[5:35, 20:30] = 2
        thin_a = thin != 0
        thin_out, _ = boundary_noise_labels(thin, thin_a, np.zeros_like(thin_a), np.ones_like(thin_a), seed=1)
        np.testing.assert_array_equal(thin_out == 1, thin == 1)

    def test_stacked_mixed_noise_flips_its_share_of_every_boundary_label(self) -> None:
        labels, annotated, test, hsi = _scene()
        boundary, _ = boundary_noise_labels(labels, annotated, test, np.ones_like(test), seed=2)
        mixed, kind, stats = stacked_mixed_noise(labels, annotated, boundary, hsi.reshape(-1, hsi.shape[2]), seed=2)
        n_labels = int(np.count_nonzero(boundary))
        self.assertEqual(int(np.sum((kind == 1) | (kind == 2))), int(round(0.40 * n_labels)))
        self.assertAlmostEqual(stats["class_flipped"], round(0.40 * n_labels) / n_labels)

    def test_local_halfwidth_follows_the_local_part(self) -> None:
        from data.weak_label_gen.Inaccurate import _estimate_local_halfwidth

        tiny = np.zeros((32, 32), dtype=np.uint8)
        tiny[4:6, 4:6] = 1
        tiny[16:20, 16:20] = 2
        _, hw_tiny = _estimate_local_halfwidth(tiny, bg_value=0, max_hw=64.0)
        self.assertTrue(np.allclose(hw_tiny[4:6, 4:6], 1.0))
        self.assertTrue(np.allclose(hw_tiny[16:20, 16:20], 2.0))

        # A 6-px road attached to a wide plaza has the road's width.
        road_plaza = np.zeros((160, 100), dtype=np.uint8)
        road_plaza[10:70, 10:90] = 1
        road_plaza[70:150, 47:53] = 1
        _, hw_rp = _estimate_local_halfwidth(road_plaza, bg_value=0, max_hw=96.0)
        self.assertLessEqual(float(hw_rp[90:145, 47:53].max()), 3.5)
        self.assertGreaterEqual(float(hw_rp[25:55, 30:70].max()), 20.0)

        # Staircase jags of a slanted edge keep the interior width.
        tri = np.zeros((100, 100), dtype=np.uint8)
        yy, xx = np.ogrid[:100, :100]
        tri[(yy >= 15) & (xx >= 15) & (yy + xx <= 115)] = 1
        dist_t, hw_t = _estimate_local_halfwidth(tri, bg_value=0, max_hw=96.0)
        diag_bd = (tri == 1) & (dist_t <= 1.5) & (yy >= 30) & (yy <= 85) & (xx >= 30) & (xx <= 85)
        self.assertGreaterEqual(float(np.median(hw_t[diag_bd])), 10.0)

    def test_wobble_scale_uses_the_interior_width_at_corners(self) -> None:
        from data.weak_label_gen.Inaccurate import _prepare_boundary_geometry

        labels = np.zeros((120, 120), dtype=np.uint8)
        labels[20:100, 20:100] = 1   # 80x80 building
        labels[20:100, 104:108] = 2  # 4-px strip
        geometry = _prepare_boundary_geometry(labels)
        # The corner has a small local width but the building's wobble scale.
        self.assertLess(float(geometry["hw_own"][20, 20]), 10.0)
        self.assertEqual(float(geometry["wobble_width"][20, 20]), float(geometry["wobble_width"][20, 60]))
        # A separate narrow strip keeps its own (short) scale.
        self.assertLessEqual(float(geometry["wobble_width"][60, 104]), 2.0)



LEGACY_DIGEST = "135d8b41dbed14e20b4565815da465ad0dd2151ca4e922f34e8b201cf627e5aa"


if __name__ == "__main__":
    unittest.main()
