"""Per-repeat annotation and weak labels: generation layout and the splits built from it."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data.config import ANNOTATED_SET_STEM, ANNOTATION_DIR, SPLIT_REGION_STEM, SplitConfig, repeat_dir_name
from data.generate_splits import create_splits_for_dataset
from data.generate_weak_labels import generate_dataset_labels
from data.split.annotation import DEV, TEST
from data.split.common import _read_tif_label
from data.utils.format_saver import save_dataset_base, save_test_labels
from data.utils.path_config import set_data_roots

PARAMS = dict(
    incomplete_params={"sampling_rates": [0.05, 0.5, 1.0], "show_progress": False},
    inaccurate_params={"n_jobs": 1, "show_progress": False},
    inexact_params={"show_progress": False},
)


def _demo_dataset(name: str = "Demo") -> dict:
    rng = np.random.default_rng(0)
    labels = np.zeros((64, 64), dtype=np.uint8)
    for idx, cls in enumerate(range(1, 5)):
        y0, x0 = (idx // 2) * 32, (idx % 2) * 32
        labels[y0 + 2 : y0 + 14, x0 + 2 : x0 + 14] = cls
        labels[y0 + 18 : y0 + 30, x0 + 18 : x0 + 30] = cls
    image = rng.random((64, 64, 6)).astype(np.float32) + labels[..., None]
    return {"image": image, "labels": labels, "meta": {"dataset_name": name}}


def _coords(path: Path) -> set:
    with np.load(path) as index:
        return set(map(tuple, index["coords"].tolist()))


class WeakLabelLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        set_data_roots(dataset_root=self.root)
        self.repeats = list(enumerate(SplitConfig().repeat_seeds()))
        self.valid = np.ones((64, 64), dtype=bool)

    def tearDown(self) -> None:
        set_data_roots()
        self._temp.cleanup()

    def _repeat_dir(self, dataset: str, weak_type: str, name: str, repeat_index: int, seed: int) -> Path:
        return self.root / dataset / weak_type / f"{name}_splits" / repeat_dir_name(repeat_index, seed)

    def _annotation(self, dataset: str, repeat_index: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
        folder = self.root / dataset / ANNOTATION_DIR / repeat_dir_name(repeat_index, seed)
        region_path = folder / f"{SPLIT_REGION_STEM}.tif"
        region = _read_tif_label(region_path) if region_path.is_file() else None
        return _read_tif_label(folder / f"{ANNOTATED_SET_STEM}.tif") != 0, region

    def test_non_official_dataset_annotation_weak_labels_and_splits(self) -> None:
        dataset = _demo_dataset()
        labels = dataset["labels"]
        save_dataset_base(self.root / "Demo", dataset, labels)
        records = generate_dataset_labels("Demo", dataset, dataset["image"], labels, None, self.valid, **PARAMS)
        self.assertEqual(len(records), len(self.repeats))

        draws = []
        for repeat_index, seed in self.repeats:
            annotated, region = self._annotation("Demo", repeat_index, seed)
            self.assertFalse(np.any(annotated & (region != DEV)))
            test = region == TEST
            self.assertGreater(int(np.sum(test & (labels != 0))), 0)
            low = _read_tif_label(self._repeat_dir("Demo", "incomplete_labels", "incomplete_labels_5percent",
                                                   repeat_index, seed) / "incomplete_labels_5percent.tif")
            high = _read_tif_label(self._repeat_dir("Demo", "incomplete_labels", "incomplete_labels_50percent",
                                                    repeat_index, seed) / "incomplete_labels_50percent.tif")
            np.testing.assert_array_equal(high[low != 0], low[low != 0])  # nested within a repeat
            self.assertFalse(np.any((high != 0) & ~annotated))  # incomplete labels sample A
            draws.append(low)
            for weak_type, name in (("inaccurate_labels", "symmetric_noise_labels"),
                                    ("inaccurate_labels", "boundary_noise_labels"),
                                    ("inaccurate_labels", "inaccurate_labels"),
                                    ("inexact_labels", "point_labels"),
                                    ("inexact_labels", "scribble_labels")):
                folder = self._repeat_dir("Demo", weak_type, name, repeat_index, seed)
                weak = _read_tif_label(folder / f"{name}.tif")
                self.assertGreater(int(np.count_nonzero(weak)), 0, name)
                self.assertFalse(np.any(weak[test]), name)  # never a weak label on test pixels
            noisy_dir = self._repeat_dir("Demo", "inaccurate_labels", "inaccurate_labels", repeat_index, seed)
            self.assertTrue((noisy_dir / "noise_type_mask.tif").is_file())
        self.assertFalse(np.array_equal(draws[0], draws[1]))
        for weak_type in ("incomplete_labels", "inaccurate_labels", "inexact_labels"):
            self.assertFalse(any((self.root / "Demo" / weak_type).glob("*.tif")), weak_type)
            metadata = json.loads((self.root / "Demo" / weak_type / "weak_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["parameters"]["repeat_seeds"], [seed for _, seed in self.repeats])
            self.assertIn("annotation", metadata["parameters"])
        annotation = json.loads(
            (self.root / "Demo" / ANNOTATION_DIR / "annotation_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual([r["seed"] for r in annotation["repeats"]], [seed for _, seed in self.repeats])

        create_splits_for_dataset("Demo", dataset_root=self.root, config=SplitConfig(num_workers=1, show_progress=False))
        for repeat_index, seed in self.repeats:
            annotated, region = self._annotation("Demo", repeat_index, seed)
            expected_test = set(map(tuple, np.argwhere((region == TEST) & (labels != 0)).tolist()))
            a_coords = set(map(tuple, np.argwhere(annotated).tolist()))
            for rate in ("5", "50", "100"):
                name = f"incomplete_labels_{rate}percent"
                folder = self._repeat_dir("Demo", "incomplete_labels", name, repeat_index, seed)
                train, val = _coords(folder / "train.npz"), _coords(folder / "val.npz")
                unlabeled = _coords(folder / "unlabeled_train.npz")
                self.assertEqual(_coords(folder / "test.npz"), expected_test)
                # train, val and U partition A at every rate.
                self.assertFalse(train & val or (train | val) & unlabeled)
                self.assertEqual(train | val | unlabeled, a_coords, name)
            folder = self._repeat_dir("Demo", "incomplete_labels", "incomplete_labels_100percent", repeat_index, seed)
            share = len(_coords(folder / "val.npz")) / len(a_coords)
            self.assertGreater(share, 0.2)  # A is split 5 : 2 into train and validation
            self.assertLess(share, 0.4)
            for weak_type, name in (("inaccurate_labels", "boundary_noise_labels"),
                                    ("inexact_labels", "scribble_labels")):
                folder = self._repeat_dir("Demo", weak_type, name, repeat_index, seed)
                weak = _read_tif_label(folder / f"{name}.tif")
                used = _coords(folder / "train.npz") | _coords(folder / "val.npz")
                self.assertEqual(used, set(map(tuple, np.argwhere(weak != 0).tolist())), name)
                self.assertEqual(_coords(folder / "test.npz"), expected_test)

        repeat_index, seed = self.repeats[1]
        repeat_dir = self._repeat_dir("Demo", "incomplete_labels", "incomplete_labels_5percent", repeat_index, seed)
        self.assertEqual(
            {path.name for path in repeat_dir.iterdir()},
            {"incomplete_labels_5percent.tif", "split_metadata.json",
             "train.npz", "val.npz", "test.npz", "unlabeled_train.npz"},
        )
        metadata = json.loads((repeat_dir / "split_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(
            metadata["split_label_paths"]["train"],
            f"Demo/incomplete_labels/incomplete_labels_5percent_splits/{repeat_dir.name}/"
            "incomplete_labels_5percent.tif",
        )

        # Regenerating a repeat's labels clears that repeat's now stale split indexes.
        generate_dataset_labels("Demo", dataset, dataset["image"], labels, None, self.valid,
                                weak_types=("incomplete_labels",), **PARAMS)
        self.assertEqual({path.name for path in repeat_dir.iterdir()}, {"incomplete_labels_5percent.tif"})

    def test_official_dataset_annotates_every_training_label(self) -> None:
        dataset = _demo_dataset("Houston2013")
        train = dataset["labels"].copy()
        test = np.zeros_like(train)
        test[34:, :] = train[34:, :]
        train[34:, :] = 0
        save_dataset_base(self.root / "Houston2013", dataset, train)
        save_test_labels(self.root / "Houston2013", dataset, test)
        generate_dataset_labels("Houston2013", dataset, dataset["image"], train, test, self.valid,
                                weak_types=("inaccurate_labels", "inexact_labels"), **PARAMS)
        for repeat_index, seed in self.repeats:
            annotated, region = self._annotation("Houston2013", repeat_index, seed)
            self.assertIsNone(region)
            np.testing.assert_array_equal(annotated, train != 0)
            for weak_type, name in (("inaccurate_labels", "inaccurate_labels"), ("inexact_labels", "point_labels")):
                weak = _read_tif_label(self._repeat_dir("Houston2013", weak_type, name, repeat_index, seed)
                                       / f"{name}.tif")
                self.assertFalse(np.any(weak[test != 0]), name)
        self.assertFalse(any((self.root / "Houston2013" / "inexact_labels").glob("*.tif")))

        create_splits_for_dataset(
            "Houston2013", dataset_root=self.root,
            config=SplitConfig(num_workers=1, show_progress=False, weak_types=("inaccurate_labels",)),
        )
        repeat_index, seed = self.repeats[0]
        folder = self._repeat_dir("Houston2013", "inaccurate_labels", "symmetric_noise_labels", repeat_index, seed)
        self.assertEqual(_coords(folder / "test.npz"), set(map(tuple, np.argwhere(test != 0).tolist())))
        self.assertEqual(_coords(folder / "train.npz") | _coords(folder / "val.npz"),
                         set(map(tuple, np.argwhere(train != 0).tolist())))


if __name__ == "__main__":
    unittest.main()
