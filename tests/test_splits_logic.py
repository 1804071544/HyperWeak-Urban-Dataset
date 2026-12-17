import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data.generate_splits import (
    DEFAULT_DATASETS,
    SplitConfig,
    _parse_args,
    _repeat_output_dir,
    _split_output_complete,
    create_splits_for_dataset,
    make_clean_eval_split,
    make_incomplete_split,
    make_noisy_train_clean_eval_split,
)
from data.split.common import (
    WeakLabelSource,
    _read_tif_valid_pixel_mask,
    _remove_generated_split_outputs,
    clear_split_outputs,
    iter_weak_label_sources,
    cached_master_split_masks,
    fixed_master_split_masks,
    guard_sparse_class_pools,
)
from data.config import (
    ANNOTATED_SET_STEM,
    ANNOTATION_DIR,
    NON_OFFICIAL_SPLIT_POLICY,
    SPLIT_REGION_STEM,
    SUPERVISION_DIRS,
    repeat_dir_name,
)
from data.split.annotation import (
    DEV,
    DROPPED,
    TEST,
    annotation_masks,
    classwise_block_split,
    geodesic_annotated_set,
)
from data.split.houston2018 import make_fixed_eval_pixel_split


def _write_tif(path: Path, array: np.ndarray, *, nodata=None) -> None:
    import rasterio
    from rasterio.transform import from_origin

    values = array if array.ndim == 3 else array[None, ...]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[1],
        width=values.shape[2],
        count=values.shape[0],
        dtype=values.dtype,
        nodata=nodata,
        transform=from_origin(0, values.shape[1], 1, 1),
    ) as dst:
        dst.write(values)


def _write_annotation(dataset_dir: Path, repeat_index: int, seed: int, annotated: np.ndarray, region: np.ndarray) -> None:
    folder = dataset_dir / ANNOTATION_DIR / repeat_dir_name(repeat_index, seed)
    folder.mkdir(parents=True, exist_ok=True)
    _write_tif(folder / f"{ANNOTATED_SET_STEM}.tif", annotated.astype(np.uint8))
    _write_tif(folder / f"{SPLIT_REGION_STEM}.tif", region.astype(np.uint8))


class SplitLogicTest(unittest.TestCase):
    def test_split_output_complete_requires_only_canonical_pixel_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "split_metadata.json").write_text("{}\n", encoding="utf-8")
            for split_name in ("train", "val", "test"):
                (output_dir / f"{split_name}.npz").touch()

            self.assertTrue(_split_output_complete(output_dir))
            self.assertFalse(_split_output_complete(output_dir, include_unlabeled=True))
            (output_dir / "unlabeled_train.npz").touch()
            self.assertTrue(_split_output_complete(output_dir, include_unlabeled=True))

    def test_overwrite_rebuilds_split_and_filters_invalid_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset_dir = root / "Demo"
            image_dir = dataset_dir / "images"
            clean_dir = dataset_dir / "clean_labels"
            weak_dir = dataset_dir / "incomplete_labels"
            image_dir.mkdir(parents=True)
            clean_dir.mkdir()
            weak_dir.mkdir()

            image = np.ones((2, 4, 5), dtype=np.float32)
            image[:, 0, 0] = 0
            image[:, 0, 4] = 0
            clean = np.ones((4, 5), dtype=np.uint8)
            weak = np.zeros((4, 5), dtype=np.uint8)
            weak[0, 0] = 1
            weak[1, 1] = 1
            weak[2, 2] = 1
            weak[2, 3] = 1
            region = np.full((4, 5), DEV, dtype=np.uint8)
            region[3] = TEST  # the last row is the repeat's test region
            _write_annotation(dataset_dir, 0, 42, region == DEV, region)
            stale_root = weak_dir / "incomplete_labels_1percent_splits"
            stale_repeat = stale_root / "repeat_00_seed_42"
            (stale_repeat / "block_level").mkdir(parents=True)
            (stale_repeat / "pixel_based").mkdir()
            (stale_repeat / "pixel_based" / "train.npz").touch()
            (stale_repeat / "split_metadata.json").write_text("{}", encoding="utf-8")
            _write_tif(image_dir / "image.tif", image)
            _write_tif(clean_dir / "labels.tif", clean)
            # Incomplete labels are drawn per repeat and live in the repeat folder.
            _write_tif(stale_repeat / "incomplete_labels_1percent.tif", weak)

            create_splits_for_dataset(
                "Demo",
                dataset_root=root,
                config=SplitConfig(
                    repeat_count=1,
                    num_workers=1,
                    overwrite=True,
                    show_progress=False,
                    weak_types=("incomplete_labels",),
                ),
            )

            repeat_dir = stale_root / "repeat_00_seed_42"
            metadata = json.loads(
                (repeat_dir / "split_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                metadata["split_label_paths"]["unlabeled_train"],
                "Demo/incomplete_labels/incomplete_labels_1percent_splits/"
                "repeat_00_seed_42/incomplete_labels_1percent.tif",
            )
            manifest = json.loads(
                (stale_root / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["repeats"][0]["metadata_path"],
                "repeat_00_seed_42/split_metadata.json",
            )
            self.assertFalse(Path(manifest["repeats"][0]["metadata_path"]).is_absolute())
            for paths_key in ("split_image_paths", "split_label_paths"):
                self.assertTrue(
                    all(not Path(path).is_absolute() for path in metadata[paths_key].values())
                )
            self.assertEqual(
                set(metadata),
                {
                    "dataset",
                    "split_image_paths",
                    "split_label_paths",
                    "split_policy",
                    "seed",
                    "split_ratios",
                    "bg_value",
                    "split_counts",
                    "coordinate_hashes",
                },
            )
            self.assertEqual(
                {path.name for path in repeat_dir.iterdir()},
                {
                    "incomplete_labels_1percent.tif",
                    "split_metadata.json",
                    "train.npz",
                    "val.npz",
                    "test.npz",
                    "unlabeled_train.npz",
                },
            )
            invalid = {(0, 0), (0, 4)}
            for index_path in repeat_dir.glob("*.npz"):
                with np.load(index_path) as index:
                    coords = set(map(tuple, index["coords"].tolist()))
                self.assertTrue(coords.isdisjoint(invalid), index_path.name)
            self.assertEqual(metadata["split_policy"], NON_OFFICIAL_SPLIT_POLICY)
            with np.load(repeat_dir / "test.npz") as test, np.load(repeat_dir / "unlabeled_train.npz") as unlabeled:
                self.assertEqual(sorted(map(tuple, test["coords"].tolist())), [(3, x) for x in range(5)])
                # U = the rest of A (rows 0-2, valid), never test pixels.
                expected_u = {(y, x) for y in range(3) for x in range(5)} - invalid - {(1, 1), (2, 2), (2, 3)}
                self.assertEqual(set(map(tuple, unlabeled["coords"].tolist())), expected_u)

    def test_non_official_split_needs_the_annotation_rasters(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "Demo"
            repeat_dir = dataset / "inaccurate_labels" / "inaccurate_labels_splits" / "repeat_00_seed_42"
            (dataset / "images").mkdir(parents=True)
            (dataset / "clean_labels").mkdir(parents=True)
            repeat_dir.mkdir(parents=True)
            clean = np.ones((4, 4), dtype=np.uint8)
            _write_tif(dataset / "images" / "image.tif", np.ones((2, 4, 4), dtype=np.float32))
            _write_tif(dataset / "clean_labels" / "labels.tif", clean)
            _write_tif(repeat_dir / "inaccurate_labels.tif", clean)
            config = SplitConfig(repeat_count=1, num_workers=1, show_progress=False, weak_types=("inaccurate_labels",))
            with self.assertRaisesRegex(FileNotFoundError, "generate_weak_labels"):
                create_splits_for_dataset("Demo", dataset_root=root, config=config)
            # Weak labels on the repeat's test region are refused.
            region = np.full((4, 4), DEV, dtype=np.uint8)
            region[3] = TEST
            _write_annotation(dataset, 0, 42, region == DEV, region)
            with self.assertRaisesRegex(ValueError, "test pixels"):
                create_splits_for_dataset("Demo", dataset_root=root, config=config)

    def test_all_supervised_splits_filter_invalid_image_pixels(self) -> None:
        weak = np.ones((4, 5), dtype=np.int32)
        weak[3] = 0
        clean = weak.copy()  # A = rows 0-2
        test_label = np.zeros_like(weak)
        test_label[3] = 1  # test region = row 3
        valid = np.ones_like(weak, dtype=bool)
        valid[0, 0] = False
        valid[3, 4] = False
        split = make_noisy_train_clean_eval_split(
            weak,
            clean,
            SplitConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.3, seed=0),
            valid_image_mask=valid & (test_label == 0),
            fixed_test_label=test_label,
            test_valid_image_mask=valid,
        )

        invalid = {(0, 0), (3, 4)}
        all_coords = set()
        for name in ("train", "val", "test"):
            coords = set(map(tuple, split[name]["coords"].tolist()))
            self.assertTrue(coords.isdisjoint(invalid))
            all_coords.update(coords)
        self.assertEqual(all_coords, set(map(tuple, np.argwhere(valid).tolist())))

    def test_inexact_and_incomplete_share_fixed_test_and_exclude_it_from_train(self) -> None:
        clean = np.ones((10, 10), dtype=np.int32)
        clean[8:] = 0  # A = rows 0-7
        test_label = np.zeros_like(clean)
        test_label[8:] = 1
        weak = np.zeros_like(clean)
        weak.reshape(-1)[:20] = 1
        valid = np.ones_like(clean, dtype=bool)
        valid[0, 0] = False
        config = SplitConfig(
            train_ratio=0.5,
            val_ratio=0.25,
            test_ratio=0.25,
            seed=0,
        )
        common = dict(valid_image_mask=valid & (test_label == 0), fixed_test_label=test_label, test_valid_image_mask=valid)

        inexact = make_clean_eval_split(weak, clean, config, **common)
        incomplete = make_incomplete_split(weak, clean, None, config, **common)

        for split in (inexact, incomplete):
            used = {
                *map(tuple, split["train"]["coords"].tolist()),
                *map(tuple, split["val"]["coords"].tolist()),
            }
            test_coords = set(map(tuple, split["test"]["coords"].tolist()))
            expected_weak = set(map(tuple, np.argwhere(valid & (weak != 0)).tolist()))
            self.assertEqual(used, expected_weak - test_coords)
            self.assertNotIn((0, 0), used)
        self.assertEqual(
            inexact["test"]["coords"].tolist(),
            incomplete["test"]["coords"].tolist(),
        )
        self.assertEqual(len(incomplete["test"]["coords"]), 20)
        unlabeled = set(map(tuple, incomplete["unlabeled_train"]["coords"].tolist()))
        self.assertTrue(
            unlabeled.isdisjoint(map(tuple, incomplete["test"]["coords"].tolist()))
        )
        self.assertTrue(
            unlabeled.isdisjoint(map(tuple, incomplete["val"]["coords"].tolist()))
        )

    def test_all_weak_types_share_test_coordinates(self) -> None:
        clean = np.tile(np.asarray([[1], [2]], dtype=np.int32), (1, 50))
        incomplete = np.zeros_like(clean)
        incomplete[:, ::5] = clean[:, ::5]
        inexact = np.zeros_like(clean)
        inexact[:, ::3] = clean[:, ::3]
        noisy = np.where(clean == 1, 9, 8).astype(np.int32)
        config = SplitConfig(seed=17)
        test_label = np.tile(np.asarray([[2], [1]], dtype=np.int32), (1, 50))
        common = dict(fixed_test_label=test_label)

        splits = (
            make_incomplete_split(incomplete, clean, None, config, **common),
            make_clean_eval_split(inexact, clean, config, **common),
            make_noisy_train_clean_eval_split(noisy, clean, config, **common),
        )
        test_coords = [split["test"]["coords"].tolist() for split in splits]
        self.assertEqual(test_coords[0], test_coords[1])
        self.assertEqual(test_coords[0], test_coords[2])
        self.assertEqual(len(test_coords[0]), test_label.size)

    def test_pools_split_a_5_2_per_class_and_hash_every_other_valid_pixel(self) -> None:
        clean = np.zeros((6, 70), dtype=np.int32)
        clean[0], clean[1] = 1, 2  # A: 70 px of each class
        valid = np.ones_like(clean, dtype=bool)
        valid[5, :10] = False
        train, val, test = fixed_master_split_masks(clean, SplitConfig(seed=23), valid_image_mask=valid)
        for cls in (1, 2):
            self.assertEqual(int(np.sum(train & (clean == cls))), 50)
            self.assertEqual(int(np.sum(val & (clean == cls))), 20)
        self.assertFalse(np.any(train & val))
        self.assertFalse(np.any(test))  # the test split is a fixed raster
        # Every other valid pixel (weak labels outside A) has a pool; invalid pixels none.
        self.assertTrue(np.array_equal(train | val, valid))

    def test_classwise_block_split_keeps_small_objects_whole_and_buffers_test(self) -> None:
        clean = np.zeros((64, 64), dtype=np.int32)
        objects = [
            (2, 8, 2, 8),
            (2, 8, 36, 42),
            (18, 24, 18, 24),
            (36, 42, 4, 10),
            (36, 42, 36, 42),
            (50, 56, 20, 26),
        ]
        for y0, y1, x0, x1 in objects:
            clean[y0:y1, x0:x1] = 1
        clean[10:16, 48:56] = 2
        clean[48:56, 48:56] = 2

        region = classwise_block_split(clean, 0.5, seed=7, block=16)
        self.assertTrue(np.array_equal(region > 0, clean > 0))
        for y0, y1, x0, x1 in objects:  # six small objects: units of their own
            self.assertEqual(len(np.unique(region[y0:y1, x0:x1])), 1)
        self.assertGreater(int(np.sum((region == DEV) & (clean == 1))), 0)
        self.assertGreater(int(np.sum((region == TEST) & (clean == 1))), 0)
        # Two objects of class 2 (< 4 units): each is halved, so dev and test share both.
        for y0, y1, x0, x1 in ((10, 16, 48, 56), (48, 56, 48, 56)):
            sides = set(np.unique(region[y0:y1, x0:x1]).tolist())
            self.assertIn(DEV, sides)
            self.assertTrue(sides & {TEST, DROPPED})
        # No test pixel of a class within chessboard distance 4 of a dev pixel of the class.
        from scipy.ndimage import distance_transform_cdt

        for cls in (1, 2):
            near = distance_transform_cdt(~((region == DEV) & (clean == cls)), metric="chessboard") <= 4
            self.assertFalse(np.any((region == TEST) & (clean == cls) & near))

    def test_classwise_block_split_cuts_a_single_object(self) -> None:
        clean = np.zeros((40, 40), dtype=np.int32)
        clean[8:28, 8:28] = 1
        region = classwise_block_split(clean, 0.5, seed=13, block=32)
        self.assertEqual(int(np.sum(region == DEV)), 200)
        self.assertGreater(int(np.sum(region == TEST)), 0)
        self.assertGreater(int(np.sum(region == DROPPED)), 0)

    def test_geodesic_annotated_set_takes_its_fraction_inside_dev(self) -> None:
        clean = np.zeros((80, 80), dtype=np.int32)
        clean[:40, :] = 1
        clean[50:60, 10:70] = 2
        dev = np.zeros_like(clean, dtype=bool)
        dev[:, :60] = True
        annotated = geodesic_annotated_set(clean, dev, 0.2, seed=3, min_parts=5)
        self.assertFalse(np.any(annotated & ~dev))
        self.assertFalse(np.any(annotated & (clean == 0)))
        for cls in (1, 2):
            share = np.sum(annotated & (clean == cls)) / np.sum(dev & (clean == cls))
            self.assertAlmostEqual(float(share), 0.2, delta=0.06)
        np.testing.assert_array_equal(annotated, geodesic_annotated_set(clean, dev, 0.2, seed=3, min_parts=5))

    def test_annotation_masks_official_uses_every_valid_training_label(self) -> None:
        clean = np.zeros((6, 6), dtype=np.int32)
        clean[:3] = 1
        valid = np.ones_like(clean, dtype=bool)
        valid[0, 0] = False
        region, annotated = annotation_masks("Houston2013", clean, valid, 7, 0.5)
        self.assertIsNone(region)
        np.testing.assert_array_equal(annotated, (clean != 0) & valid)
        region, annotated = annotation_masks("Demo", clean, valid, 7, 0.5)
        self.assertFalse(np.any(annotated & (region != DEV)))
        self.assertFalse(annotated[0, 0])

    def test_default_split_config_matches_official_5_2_train_share(self) -> None:
        cfg = SplitConfig()
        self.assertEqual(cfg.train_ratio / (cfg.train_ratio + cfg.val_ratio), 0.5 / (0.5 + 0.2))
        self.assertEqual(cfg.test_ratio, 0.5)

    def test_guard_sparse_class_pools_assigns_single_pixel_class_to_train(self) -> None:
        clean = np.ones((4, 10), dtype=np.int32)
        config = SplitConfig(seed=3)
        pools = cached_master_split_masks(clean, config)
        val_coord = np.argwhere(pools[1])[0]
        weak = np.zeros_like(clean)
        weak[val_coord[0], val_coord[1]] = 1

        guarded = guard_sparse_class_pools(pools, [weak], config)
        split = make_clean_eval_split(weak, clean, config, master_pools=guarded)
        self.assertEqual(split["train"]["labels"].tolist(), [1])
        self.assertEqual(split["val"]["labels"].tolist(), [])

    def test_non_official_split_rejects_old_policy_without_overwrite(self) -> None:
        config = SplitConfig(
            repeat_count=1, num_workers=1, show_progress=False, weak_types=("inaccurate_labels",)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "Demo"
            clean = np.tile(np.asarray([[1], [2]], dtype=np.uint8), (1, 20))
            repeat_dir = dataset / "inaccurate_labels" / "inaccurate_labels_splits" / "repeat_00_seed_42"
            (dataset / "images").mkdir(parents=True)
            (dataset / "clean_labels").mkdir(parents=True)
            repeat_dir.mkdir(parents=True)
            _write_tif(dataset / "images" / "image.tif", np.ones((2, 2, 20), dtype=np.float32))
            _write_tif(dataset / "clean_labels" / "labels.tif", clean)
            region = np.full(clean.shape, DEV, dtype=np.uint8)
            region[:, 15:] = TEST
            _write_annotation(dataset, 0, 42, region == DEV, region)
            _write_tif(repeat_dir / "inaccurate_labels.tif", np.where(region == DEV, clean, 0).astype(np.uint8))

            create_splits_for_dataset("Demo", dataset_root=root, config=config)
            metadata_path = repeat_dir / "split_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["split_policy"], NON_OFFICIAL_SPLIT_POLICY)
            metadata["split_policy"] = "shared_clean_master_pools_weak_train_val_clean_test"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--overwrite"):
                create_splits_for_dataset("Demo", dataset_root=root, config=config)

    def test_nested_incomplete_labels_keep_nested_train_and_val_coordinates(self) -> None:
        clean = np.ones((20, 20), dtype=np.int32)
        weak_low = np.zeros_like(clean)
        weak_high = np.zeros_like(clean)
        weak_low.reshape(-1)[:40] = 1
        weak_high.reshape(-1)[:120] = 1
        config = SplitConfig(seed=5)

        low = make_incomplete_split(weak_low, clean, None, config)
        high = make_incomplete_split(weak_high, clean, None, config)
        for name in ("train", "val"):
            low_coords = set(map(tuple, low[name]["coords"].tolist()))
            high_coords = set(map(tuple, high[name]["coords"].tolist()))
            self.assertLessEqual(low_coords, high_coords)
        self.assertEqual(low["test"]["coords"].tolist(), high["test"]["coords"].tolist())

    def test_unlabeled_train_holds_only_unlabelled_training_pixels(self) -> None:
        # Two classes on the left, unannotated background on the right half.
        clean = np.zeros((20, 20), dtype=np.int32)
        clean[:, :5], clean[:, 5:10] = 1, 2
        sparse = np.zeros_like(clean)
        sparse[::4, :10] = clean[::4, :10]
        noisy = clean.copy()
        noisy[0, 10:12] = 1  # boundary noise expanding into background
        config = SplitConfig(seed=4)

        split = make_incomplete_split(sparse, clean, None, config)
        unlabeled = split["unlabeled_train"]["coords"]
        self.assertGreater(len(unlabeled), 0)
        self.assertTrue(np.all(clean[unlabeled[:, 0], unlabeled[:, 1]] != 0))
        self.assertTrue(np.all(sparse[unlabeled[:, 0], unlabeled[:, 1]] == 0))
        other = {tuple(c) for key in ("val", "test") for c in split[key]["coords"].tolist()}
        self.assertTrue(other.isdisjoint(map(tuple, unlabeled.tolist())))
        # Only incomplete labels have an unlabeled split.
        self.assertNotIn("unlabeled_train", make_clean_eval_split(sparse, clean, config))
        self.assertNotIn("unlabeled_train", make_noisy_train_clean_eval_split(noisy, clean, config))

    def test_official_split_unlabeled_train_excludes_background(self) -> None:
        # Same rule with a separate official test image (Houston2018).
        clean = np.zeros((6, 8), dtype=np.int32)
        clean[:, :2], clean[:, 2:4] = 1, 2
        weak = np.zeros_like(clean)
        weak[::3, :4] = clean[::3, :4]
        test_label = np.ones((5, 5), dtype=np.int32)
        unlabeled = make_fixed_eval_pixel_split(
            weak, clean, test_label, SplitConfig(seed=3), include_unlabeled=True
        )["unlabeled_train"]["coords"]
        self.assertGreater(len(unlabeled), 0)
        self.assertTrue(np.all(clean[unlabeled[:, 0], unlabeled[:, 1]] != 0))

    def test_sparse_incomplete_and_inexact_classes_get_train_and_val_pixels(self) -> None:
        clean = np.repeat(np.arange(1, 9, dtype=np.int32)[:, None], 50, axis=1)
        config = SplitConfig(seed=3)
        train_pool, val_pool, _ = cached_master_split_masks(clean, config)
        weak = np.zeros_like(clean)
        for cls in range(1, 9):
            # Two weak pixels per class, both in the train pool or both in val.
            pool = train_pool if cls % 2 else val_pool
            coords = np.argwhere(pool & (clean == cls))[:2]
            weak[coords[:, 0], coords[:, 1]] = cls

        split = make_incomplete_split(weak, clean, None, config)
        # Inexact labels (e.g. two points of one class) get the same guard.
        inexact = make_clean_eval_split(weak, clean, config)
        for result in (split, inexact):
            for name in ("train", "val"):
                self.assertEqual(sorted(set(result[name]["labels"].tolist())), list(range(1, 9)), name)
            self.assertEqual(len(result["train"]["labels"]) + len(result["val"]["labels"]), 16)
        # Noisy labels keep the shared master pools untouched.
        noisy = np.where(weak > 0, weak, 0)
        plain = make_noisy_train_clean_eval_split(noisy, clean, config)
        self.assertEqual(len(set(plain["train"]["labels"].tolist())), 4)
        self.assertEqual(split["test"]["coords"].tolist(), plain["test"]["coords"].tolist())
        self.assertEqual(split["test"]["coords"].tolist(), inexact["test"]["coords"].tolist())

    def test_guarded_pools_keep_incomplete_rates_nested(self) -> None:
        rng = np.random.default_rng(0)
        clean = np.repeat(np.arange(1, 7, dtype=np.int32)[:, None], 40, axis=1)
        config = SplitConfig(seed=11)
        pools = cached_master_split_masks(clean, config)
        train_val = (pools[0] | pools[1]).reshape(-1)
        counts = (2, 4, 12, 28)
        family = [np.zeros_like(clean) for _ in counts]
        for cls in range(1, 7):
            order = rng.permutation(np.flatnonzero((clean.reshape(-1) == cls) & train_val))
            for weak, count in zip(family, counts):
                weak.reshape(-1)[order[:count]] = cls
        guarded = guard_sparse_class_pools(pools, family, config)

        splits = [
            make_incomplete_split(weak, clean, None, config, master_pools=guarded)
            for weak in family
        ]
        for split in splits:
            for name in ("train", "val"):
                self.assertEqual(sorted(set(split[name]["labels"].tolist())), list(range(1, 7)))
        for low, high in zip(splits, splits[1:]):
            for name in ("train", "val"):
                self.assertLessEqual(
                    set(map(tuple, low[name]["coords"].tolist())),
                    set(map(tuple, high[name]["coords"].tolist())),
                )
        # The cached pools themselves are never modified in place.
        self.assertIs(cached_master_split_masks(clean, config), pools)
        self.assertTrue(np.array_equal(pools[0], fixed_master_split_masks(clean, config)[0]))

    def test_incomplete_train_val_unlabeled_partition_dev_labels_at_every_rate(self) -> None:
        # L (train + val) u U is every labelled dev pixel at every rate; the rate
        # only sets the share of L. train and val nest upward, U shrinks.
        rng = np.random.default_rng(1)
        clean = np.repeat(np.arange(1, 7, dtype=np.int32)[:, None], 40, axis=1)
        clean[:, 30:] = 0  # unannotated background never enters any split
        test_label = np.ones((5, 5), dtype=np.int32)
        for official in (False, True):
            config = SplitConfig(seed=5)
            pools = cached_master_split_masks(clean, config)
            dev = (pools[0] | pools[1]) & (clean != 0)
            counts = (2, 4, 12, 28)
            family = [np.zeros_like(clean) for _ in counts]
            for cls in range(1, 7):
                order = rng.permutation(np.flatnonzero((clean.reshape(-1) == cls) & dev.reshape(-1)))
                for weak, count in zip(family, counts):
                    weak.reshape(-1)[order[:count]] = cls
            guarded = guard_sparse_class_pools(pools, family, config)
            splits = []
            for weak in family:
                if official:
                    split = make_fixed_eval_pixel_split(
                        weak, clean, test_label, config, master_pools=guarded, include_unlabeled=True
                    )
                else:
                    split = make_incomplete_split(weak, clean, None, config, master_pools=guarded)
                sets = {name: set(map(tuple, split[name]["coords"].tolist()))
                        for name in ("train", "val", "unlabeled_train")}
                self.assertFalse(sets["train"] & sets["val"])
                self.assertFalse((sets["train"] | sets["val"]) & sets["unlabeled_train"])
                self.assertEqual(sets["train"] | sets["val"] | sets["unlabeled_train"],
                                 set(map(tuple, np.argwhere(dev).tolist())), f"official={official}")
                splits.append(sets)
            for low, high in zip(splits, splits[1:]):
                self.assertLessEqual(low["train"], high["train"])
                self.assertLessEqual(low["val"], high["val"])
                self.assertGreaterEqual(low["unlabeled_train"], high["unlabeled_train"])

    def test_noisy_split_uses_weak_labels_for_train_val_and_clean_for_test(self) -> None:
        clean = np.tile(np.asarray([[1], [2]], dtype=np.int32), (1, 10))
        noisy = np.where(clean == 1, 9, 8).astype(np.int32)
        split = make_noisy_train_clean_eval_split(
            noisy,
            clean,
            SplitConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.3, seed=0),
            fixed_test_label=clean[::-1].copy(),
        )
        self.assertEqual(len(split["test"]["labels"]), clean.size)

        self.assertLessEqual(set(split["train"]["labels"].tolist()), {8, 9})
        self.assertLessEqual(set(split["val"]["labels"].tolist()), {8, 9})
        self.assertLessEqual(set(split["test"]["labels"].tolist()), {1, 2})

    def test_houston2018_uses_separate_train_and_test_valid_masks(self) -> None:
        clean_train = np.ones((4, 4), dtype=np.int32)
        weak_train = clean_train + 10
        test_label = np.asarray([[3, 3, 3], [4, 4, 4]], dtype=np.int32)
        train_valid = np.ones_like(clean_train, dtype=bool)
        test_valid = np.ones_like(test_label, dtype=bool)
        train_valid[0, 0] = False
        test_valid[1, 2] = False

        split = make_fixed_eval_pixel_split(
            weak_train,
            clean_train,
            test_label,
            SplitConfig(train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, seed=0),
            train_valid_image_mask=train_valid,
            test_valid_image_mask=test_valid,
        )

        train_val = {
            *map(tuple, split["train"]["coords"].tolist()),
            *map(tuple, split["val"]["coords"].tolist()),
        }
        self.assertNotIn((0, 0), train_val)
        self.assertNotIn((1, 2), set(map(tuple, split["test"]["coords"].tolist())))
        self.assertEqual(len(split["test"]["coords"]), 5)

    @staticmethod
    def _write_official_same_image_dataset(root: Path) -> tuple[np.ndarray, np.ndarray]:
        """Houston2013-style dataset: one image, official train and test rasters."""
        dataset = root / "Houston2013"
        train = np.zeros((8, 8), dtype=np.uint8)
        test = np.zeros((8, 8), dtype=np.uint8)
        train[:4, :4], train[:4, 4:] = 1, 2
        test[4:, :4], test[4:, 4:] = 1, 2
        noisy = train.copy()
        noisy[4:6, :] = 1  # noise reaching official test pixels
        repeat_dir = dataset / "inaccurate_labels" / "inaccurate_labels_splits" / "repeat_00_seed_42"
        for sub in ("images", "clean_labels"):
            (dataset / sub).mkdir(parents=True)
        repeat_dir.mkdir(parents=True)
        _write_tif(dataset / "images" / "image.tif", np.ones((2, 8, 8), dtype=np.float32))
        _write_tif(dataset / "clean_labels" / "labels.tif", train)
        _write_tif(dataset / "clean_labels" / "Test_Labels.tif", test)
        _write_tif(repeat_dir / "inaccurate_labels.tif", noisy)
        return train, test

    def test_official_same_image_split_keeps_test_pixels_out_of_train_val(self) -> None:
        config = SplitConfig(
            repeat_count=1, num_workers=1, show_progress=False, weak_types=("inaccurate_labels",)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, test = self._write_official_same_image_dataset(root)
            create_splits_for_dataset("Houston2013", dataset_root=root, config=config)
            repeat = next((root / "Houston2013" / "inaccurate_labels" / "inaccurate_labels_splits").glob("repeat_*"))
            loaded = {}
            for s in ("train", "val", "test"):
                with np.load(repeat / f"{s}.npz") as npz:
                    loaded[s] = {k: npz[k] for k in npz.files}
            metadata = json.loads((repeat / "split_metadata.json").read_text(encoding="utf-8"))

        for name in ("train", "val"):
            coords = loaded[name]["coords"]
            self.assertTrue(np.all(test[coords[:, 0], coords[:, 1]] == 0), name)
        test_coords = loaded["test"]["coords"]
        self.assertEqual(len(test_coords), int(np.count_nonzero(test)))
        np.testing.assert_array_equal(loaded["test"]["labels"], test[test_coords[:, 0], test_coords[:, 1]])
        self.assertEqual(metadata["split_policy"], "houston2013_shared_train_val_pools_fixed_official_test")
        self.assertTrue(metadata["split_label_paths"]["test"].endswith("Test_Labels.tif"))

    def test_official_split_refuses_repeats_from_another_policy(self) -> None:
        config = SplitConfig(
            repeat_count=1, num_workers=1, show_progress=False, weak_types=("inaccurate_labels",)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_official_same_image_dataset(root)
            create_splits_for_dataset("Houston2013", dataset_root=root, config=config)
            metadata_path = next(
                (root / "Houston2013" / "inaccurate_labels" / "inaccurate_labels_splits").glob("repeat_*")
            ) / "split_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["split_policy"] = "shared_clean_master_pools_weak_train_val_clean_test"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--overwrite"):
                create_splits_for_dataset("Houston2013", dataset_root=root, config=config)

    def test_image_validity_mask_filters_zero_nonfinite_and_nodata(self) -> None:
        image = np.ones((2, 2, 3), dtype=np.float32)
        image[:, 0, 1] = 0
        image[0, 1, 0] = np.nan
        image[:, 1, 1] = -9999
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "image.tif"
            _write_tif(path, image, nodata=-9999)
            valid = _read_tif_valid_pixel_mask(path)
        self.assertEqual(valid.tolist(), [[True, False, True], [False, False, True]])

    def test_remove_generated_split_outputs_keeps_weak_label_rasters(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir)
            base = parent / "inaccurate_labels"
            splits = parent / "inaccurate_labels_splits"
            kept = splits / "repeat_00_seed_1"
            emptied = splits / "repeat_01_seed_2"
            for repeat in (kept, emptied):
                (repeat / "pixel_based").mkdir(parents=True)
                (repeat / "pixel_based" / "train.npz").touch()
                (repeat / "val.npz").touch()
                (repeat / "split_metadata.json").write_text("{}", encoding="utf-8")
            (kept / "inaccurate_labels.tif").touch()
            (kept / "noise_type_mask.tif").touch()
            (splits / "manifest.json").write_text("{}", encoding="utf-8")
            base.mkdir()

            _remove_generated_split_outputs(base)

            self.assertTrue(base.exists())
            self.assertEqual(
                sorted(path.name for path in kept.iterdir()),
                ["inaccurate_labels.tif", "noise_type_mask.tif"],
            )
            self.assertFalse(emptied.exists())
            self.assertFalse((splits / "manifest.json").exists())
            with self.assertRaisesRegex(ValueError, "not a split repeat"):
                clear_split_outputs(base)

    def test_config_repeat_paths_and_cli(self) -> None:
        config = SplitConfig(seed=42, repeat_count=3)
        self.assertFalse(config.overwrite)
        self.assertEqual(config.repeat_seeds(), SplitConfig(seed=42, repeat_count=3).repeat_seeds())
        output = _repeat_output_dir(Path("labels/point_labels"), 1, 99, 3)
        self.assertEqual(output, Path("labels/point_labels_splits/repeat_01_seed_99"))
        with self.assertRaisesRegex(ValueError, "sum to 1.0"):
            SplitConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.2)

        with patch.object(
            sys,
            "argv",
            [
                "generate_splits.py",
                "--overwrite",
                "-num-workers",
                "3",
                "--weak-type",
                "inaccurate_labels",
                "inexact_labels",
            ],
        ):
            args = _parse_args()
            parsed = SplitConfig.from_args(args)
        self.assertTrue(args.overwrite)
        self.assertEqual(args.num_workers, 3)
        self.assertEqual(parsed.weak_types, ("inaccurate_labels", "inexact_labels"))

        with patch.object(sys, "argv", ["generate_splits.py"]):
            default_args = _parse_args()
        self.assertEqual(
            SplitConfig.from_args(default_args).weak_types,
            SplitConfig().weak_types,
        )

        with patch.object(sys, "argv", ["generate_splits.py", "--weak-type", "all"]):
            all_args = _parse_args()
        self.assertEqual(SplitConfig.from_args(all_args).weak_types, SUPERVISION_DIRS)

    def test_weak_label_sources_follow_shared_and_per_repeat_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir)
            repeat = dataset_dir / "inaccurate_labels" / "inaccurate_labels_splits" / "repeat_00_seed_7"
            repeat.mkdir(parents=True)
            (repeat / "inaccurate_labels.tif").touch()
            (repeat / "noise_type_mask.tif").touch()
            # A stale top-level raster of a per-repeat type is ignored.
            (dataset_dir / "inaccurate_labels" / "symmetric_noise_labels.tif").touch()
            (dataset_dir / "inexact_labels").mkdir()
            (dataset_dir / "inexact_labels" / "point_labels.tif").touch()

            inaccurate = list(iter_weak_label_sources(dataset_dir, ("inaccurate_labels",)))
            inexact = list(iter_weak_label_sources(dataset_dir, ("inexact_labels",)))

        self.assertEqual([source.name for source in inaccurate], ["inaccurate_labels"])
        self.assertEqual(inaccurate[0].label_path(0, 7), repeat / "inaccurate_labels.tif")
        self.assertEqual([source.name for source in inexact], ["point_labels"])
        self.assertEqual(
            inexact[0].label_path(3, 99), dataset_dir / "inexact_labels" / "point_labels.tif"
        )
        source = WeakLabelSource("inaccurate_labels", "inaccurate_labels", dataset_dir / "inaccurate_labels")
        with self.assertRaisesRegex(FileNotFoundError, "generate_weak_labels"):
            source.read_label(1, 8)

    def test_default_datasets_include_all_processed_datasets(self) -> None:
        self.assertEqual(
            DEFAULT_DATASETS,
            (
                "AeroRIT",
                "Chikusei",
                "Houston2013",
                "Houston2018",
                "Pavia_Centre",
                "Pavia_University",
                "Washington_DC",
            ),
        )


if __name__ == "__main__":
    unittest.main()
