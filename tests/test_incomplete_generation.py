import unittest

import numpy as np

from data.weak_label_gen.Incomplete import generate_nested_incomplete_labels


class IncompleteGenerationTest(unittest.TestCase):
    def test_min_per_class_and_nested_rates(self) -> None:
        # Class sizes 1, 150 and 1000: 1% gives 0, 1 and 10 pixels before the minimum.
        label = np.zeros(1151, dtype=np.int32)
        label[:1] = 1
        label[1:151] = 2
        label[151:] = 3
        rates = [0.01, 0.02, 1.0]

        weak = generate_nested_incomplete_labels(label, rates, seed=0, show_progress=False)

        def counts(rate):
            return {cls: int(np.sum(weak[rate] == cls)) for cls in (1, 2, 3)}

        self.assertEqual(counts(0.01), {1: 1, 2: 2, 3: 10})
        self.assertEqual(counts(0.02), {1: 1, 2: 3, 3: 20})
        self.assertTrue(np.array_equal(weak[1.0], label))
        for low, high in zip(rates, rates[1:]):
            low_mask = weak[low] != 0
            self.assertTrue(np.array_equal(weak[high][low_mask], weak[low][low_mask]))

    def test_min_per_class_keeps_larger_class_samples_unchanged(self) -> None:
        label = np.repeat(np.arange(1, 4, dtype=np.int32), 500)
        old = generate_nested_incomplete_labels(label, [0.01], seed=7, show_progress=False, min_per_class=1)
        new = generate_nested_incomplete_labels(label, [0.01], seed=7, show_progress=False)
        self.assertTrue(np.array_equal(old[0.01], new[0.01]))

    def test_sampling_mask_restricts_candidates_and_keeps_nesting(self) -> None:
        label = np.repeat(np.arange(1, 4, dtype=np.int32)[:, None], 100, axis=1)
        mask = np.zeros_like(label, dtype=bool)
        mask[:, :40] = True
        rates = [0.02, 0.25, 1.0]

        weak = generate_nested_incomplete_labels(
            label, rates, seed=5, show_progress=False, min_per_class=2, sampling_mask=mask
        )
        for rate in rates:
            self.assertTrue(np.all(weak[rate][~mask] == 0))
            for cls in (1, 2, 3):
                self.assertEqual(
                    int(np.sum(weak[rate] == cls)),
                    min(40, max(2, int(40 * rate))),
                )
        for low, high in zip(rates, rates[1:]):
            low_mask = weak[low] != 0
            self.assertTrue(np.array_equal(weak[high][low_mask], weak[low][low_mask]))


if __name__ == "__main__":
    unittest.main()
