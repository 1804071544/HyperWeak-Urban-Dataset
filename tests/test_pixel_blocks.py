"""Source-pixel blocks (Houston2018: 1 m CASI upsampled x2 to the 0.5 m labels)."""

import unittest

import numpy as np

from data.config import SplitConfig
from data.split.common import cached_master_split_masks, guard_sparse_class_pools
from data.split.houston2018 import make_fixed_eval_pixel_split
from data.weak_label_gen.Incomplete import generate_nested_incomplete_labels

BLOCK = 2


def _scene() -> np.ndarray:
    rng = np.random.default_rng(0)
    label = np.zeros((60, 80), dtype=np.int32)
    label[2:30, 2:40] = 1
    label[2:30, 40:78] = 2
    label[32:58, 2:50] = 3
    label[32:58, 51:53] = 4  # a thin class: its blocks also hold background
    label[rng.random(label.shape) < 0.05] = 0
    return label


def _cells(mask: np.ndarray) -> set:
    rows, cols = np.nonzero(mask)
    return set(zip((rows // BLOCK).tolist(), (cols // BLOCK).tolist()))


class PixelBlockTest(unittest.TestCase):
    def setUp(self) -> None:
        self.label = _scene()
        self.config = SplitConfig(seed=3, pixel_block=BLOCK)

    def test_pools_never_split_a_block(self) -> None:
        train, val, _ = cached_master_split_masks(self.label, self.config)
        self.assertFalse(np.any(train & val))
        self.assertTrue(np.all(train | val))  # every pixel, background included, has a pool
        self.assertFalse(_cells(train) & _cells(val))
        # Each class still lands in both pools at roughly the 5:2 share.
        for cls in range(1, 5):
            share = np.sum(train & (self.label == cls)) / np.sum(self.label == cls)
            self.assertGreater(share, 0.4)
            self.assertLess(share, 0.95)

    def test_block_one_keeps_the_per_pixel_pools(self) -> None:
        plain = cached_master_split_masks(self.label, SplitConfig(seed=3))
        explicit = cached_master_split_masks(self.label, SplitConfig(seed=3, pixel_block=1))
        for a, b in zip(plain, explicit):
            self.assertTrue(np.array_equal(a, b))

    def test_block_sampling_is_nested_and_labels_whole_blocks(self) -> None:
        rates = [0.01, 0.1, 0.5, 1.0]
        family = generate_nested_incomplete_labels(
            self.label, rates, seed=1, show_progress=False, pixel_block=BLOCK
        )
        annotated = self.label != 0
        for low, high in zip(rates, rates[1:]):
            self.assertTrue(np.all((family[low] != 0) <= (family[high] != 0)))
        for rate, weak in family.items():
            labelled = weak != 0
            self.assertTrue(np.array_equal(weak[labelled], self.label[labelled]))
            # A sampled block labels every annotated pixel in it.
            rows, cols = np.nonzero(labelled)
            for r, c in zip(rows.tolist(), cols.tolist()):
                r0, c0 = r - r % BLOCK, c - c % BLOCK
                self.assertTrue(np.all(labelled[r0:r0 + BLOCK, c0:c0 + BLOCK][annotated[r0:r0 + BLOCK, c0:c0 + BLOCK]]))
            for cls in range(1, 5):
                self.assertGreaterEqual(int(np.sum(weak == cls)), 2)
        self.assertTrue(np.array_equal(family[1.0], self.label))

    def test_split_keeps_blocks_on_one_side_and_out_of_u_next_to_val(self) -> None:
        rates = [0.01, 0.1, 0.5]
        family = generate_nested_incomplete_labels(
            self.label, rates, seed=1, show_progress=False, pixel_block=BLOCK
        )
        pools = cached_master_split_masks(self.label, self.config)
        guarded = guard_sparse_class_pools(pools, [family[r] for r in rates], self.config)
        self.assertFalse(_cells(guarded[0]) & _cells(guarded[1]))
        test_label = np.ones((5, 5), dtype=np.int32)
        for rate in rates:
            split = make_fixed_eval_pixel_split(
                family[rate], self.label, test_label, self.config, master_pools=guarded, include_unlabeled=True
            )
            masks = {}
            for name in ("train", "val", "unlabeled_train"):
                m = np.zeros(self.label.shape, dtype=bool)
                c = split[name]["coords"]
                m[c[:, 0], c[:, 1]] = True
                masks[name] = m
                if name != "unlabeled_train":
                    self.assertTrue(set(split[name]["labels"].tolist()) >= {1, 2, 3, 4}, (rate, name))
            self.assertFalse(_cells(masks["train"]) & _cells(masks["val"]))
            self.assertFalse(_cells(masks["val"]) & _cells(masks["unlabeled_train"]))
            covered = masks["train"] | masks["val"] | masks["unlabeled_train"]
            self.assertTrue(np.array_equal(covered, self.label != 0))


if __name__ == "__main__":
    unittest.main()
