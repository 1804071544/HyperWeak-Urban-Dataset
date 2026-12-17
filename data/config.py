"""Parameters for building the Hyper_Weak datasets.

One place for everything ``data/generate_weak_labels.py`` and
``data/generate_splits.py`` use:

1. Datasets and file layout (folder and metadata file names).
2. Dev/test split and annotated set A of the non-official datasets.
3. Weak-label generation parameters (incomplete, inaccurate, inexact).
4. Train/val/test split parameters (``SplitConfig``).

Scheme of 2026-12-16: every weak label of a repeat is made from the clean labels of one annotated set A
(Houston2013 / Houston2018: the official training labels; other datasets: a shape-keeping subset of a
class-wise block dev split). Train / validation pools follow the rule of the 2026-10 version of this generator
applied to A, so the incomplete and class-noise labels of Houston2013 and Houston2018 are bit-identical to
the preceding generation (Oct. / Nov. 2026).

The dataset root and the raw-data folder come from ``configs/paths.yaml`` or the
command line (``data/utils/path_config.py``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 1. Datasets and file layout
# ---------------------------------------------------------------------------

DEFAULT_DATASETS = (
    "AeroRIT",
    "Chikusei",
    "Houston2013",
    "Houston2018",
    "Pavia_Centre",
    "Pavia_University",
    "Washington_DC",
)
SUPERVISION_DIRS = ("incomplete_labels", "inaccurate_labels", "inexact_labels")
# Every weak label is drawn again for every repeat with that repeat's seed
# (which pixels are sampled or corrupted, and A itself, are part of the
# randomness a repeat averages over); its rasters live in the repeat folders.
# Types listed here are read from repeat folders only. Inexact labels are not
# listed because data of the 2026-11 scheme held shared inexact rasters for the
# official-test datasets: for them ``iter_weak_label_sources`` follows the files.
PER_REPEAT_WEAK_DIRS = ("incomplete_labels", "inaccurate_labels")
SKIP_LABEL_STEMS = {"noise_type_mask"}
DATASET_METADATA_FILENAME = "metadata.json"
WEAK_METADATA_FILENAME = "weak_metadata.json"
SPLIT_METADATA_FILENAME = "split_metadata.json"
NON_OFFICIAL_SPLIT_POLICY = "classwise_block_dev_test_annotated_set_train_val"
# Per-repeat rasters of the split and the annotated set:
# <dataset>/annotation/repeat_<ii>_seed_<s>/annotated_set.tif (1 = A) and, for
# non-official datasets, split_region.tif (1 dev, 2 test, 3 test pixel dropped
# by the buffer, 0 unlabelled).
ANNOTATION_DIR = "annotation"
ANNOTATED_SET_STEM = "annotated_set"
SPLIT_REGION_STEM = "split_region"
# Datasets with an official clean test split: train/val pools come from the
# official training labels (``clean_labels/labels.tif``) and the test split is
# fixed to these (test image, test labels) paths below the dataset folder.
OFFICIAL_TEST_SPLITS = {
    "Houston2013": ("images/image.tif", "clean_labels/Test_Labels.tif"),
    "Houston2018": ("images/full_image.tif", "clean_labels/Test_Labels.tif"),
}
# Datasets whose image is a nearest-neighbour upsampling of a coarser sensor
# grid: each aligned k x k block of pixels shares one spectrum. Houston2018's
# CASI image is 1 m, its official labels 0.5 m, so the image was upsampled x2.
# Train/val pools and incomplete sampling then work on whole blocks, so a source
# pixel never lies in both train and val (or in U next to a val sample).
SOURCE_PIXEL_BLOCK = {"Houston2018": 2}
# Layout below ``<dataset>/<weak type>/``:
#
#     <weak label>_splits/manifest.json
#     <weak label>_splits/repeat_<ii>_seed_<s>/
#         <weak label>.tif                      per-repeat raster
#         split_metadata.json
#         train.npz, val.npz, test.npz[, unlabeled_train.npz]
#
# (Data of the 2026-10 / 2026-11 scheme also held shared ``<weak label>.tif``
# rasters for official-test inexact labels; ``WeakLabelSource`` still reads them.)


def splits_dir(weak_dir: Path, weak_label_name: str) -> Path:
    """Folder holding the manifest and repeat folders of one weak label."""
    return Path(weak_dir) / f"{weak_label_name}_splits"


def repeat_dir_name(repeat_index: int, seed: int) -> str:
    return f"repeat_{repeat_index:02d}_seed_{seed}"


def split_index_path(repeat_dir: Path, split: str) -> Path:
    """``<repeat>/<split>.npz``; splits written before this layout used ``<repeat>/pixel_based/``."""
    path = Path(repeat_dir) / f"{split}.npz"
    legacy = Path(repeat_dir) / "pixel_based" / f"{split}.npz"
    return legacy if not path.exists() and legacy.exists() else path


# ---------------------------------------------------------------------------
# 2. Dev/test split and annotated set A (data/split/annotation.py)
# ---------------------------------------------------------------------------

# Non-official datasets, per class: objects up to SPLIT_BLOCK**2 px stay whole,
# larger ones are cut into SPLIT_BLOCK-px cells (random grid offset); the units
# go at random to dev until the class holds its dev share (train + val ratio).
# A class of one object is cut along its longer axis, a class of fewer than
# SPLIT_MIN_UNITS units has every object halved. Same-class test pixels within
# SPLIT_BUFFER px (chessboard distance, i.e. inside the 9 x 9 patch of a dev
# pixel) are dropped.
DEFAULT_SPLIT_BLOCK = 32
SPLIT_BLOCK = {"AeroRIT": 128}  # 0.42 m GSD: 128 px = 54 m (PU 32 px = 42 m)
SPLIT_MIN_UNITS = 4
SPLIT_BUFFER = 4
# Annotated set A of the non-official datasets: shape-keeping geodesic parts of
# the dev labels, a fraction ANNOTATED_FRACTION of every class, at least
# ANNOTATED_MIN_PARTS parts per class, parts of at most ANNOTATED_MAX_PART_AREA
# px, true object centres first (p and K chosen per dataset).
ANNOTATED_FRACTION = {
    "AeroRIT": 0.10,
    "Chikusei": 0.10,
    "Pavia_Centre": 0.04,
    "Pavia_University": 0.20,
    "Washington_DC": 0.50,
}
DEFAULT_ANNOTATED_FRACTION = 1.0  # other non-official datasets: every dev label
DEFAULT_ANNOTATED_MIN_PARTS = 20
ANNOTATED_MIN_PARTS = {"Chikusei": 10, "Pavia_Centre": 10}
ANNOTATED_MAX_PART_AREA = 1024
# Random streams derived from a repeat seed (see ``stream_seed``). Incomplete
# (1) and class noise (2) keep the streams of the 2026-10 data.
SEED_STREAMS = {
    "incomplete_labels": 1,
    "inaccurate_labels": 2,
    "split_region": 3,
    "annotated_set": 4,
    "boundary_noise": 5,
    "inexact_labels": 6,
}


def stream_seed(repeat_seed: int, stream: str) -> int:
    """Seed of one random draw of a repeat, independent of the repeat's split seed.

    The train / val pools are drawn from ``default_rng(repeat_seed)`` with per-class
    permutations; drawing incomplete labels the same way with the same seed would put
    every sampled pixel in the train pool. Every draw therefore gets its own stream.
    """
    sequence = np.random.SeedSequence([int(repeat_seed), SEED_STREAMS[stream]])
    return int(sequence.generate_state(1)[0])


# ---------------------------------------------------------------------------
# 3. Weak-label generation (data/generate_weak_labels.py)
# ---------------------------------------------------------------------------

# Every weak label is made from the clean labels of A (0 elsewhere).
DEFAULT_INCOMPLETE_CONFIG = {
    # Nested class-proportional subsets of A; U = the rest of A.
    "sampling_rates": [0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00],
    # At least one train and one validation pixel per class after the split.
    "min_per_class": 2,
    "bg_value": 0,
    "show_progress": True,
}

DEFAULT_INACCURATE_CONFIG = {
    # Symmetric / asymmetric: this share of A flipped (data/weak_label_gen/legacy_class_noise.py).
    # Boundary: this share of A changed. Mixed: the boundary noise, then this share of its labels flipped.
    "noise_ratio": 0.40,
    # Boundary noise: a moved part's boundary goes out or in along the normal by up to this share of the local width.
    "boundary_move": 0.5,
    "smooth_sigma": 3.0,
    "bg_value": 0,
    "asym_chunk_size": 200000,
    "n_jobs": 5,
    "show_progress": True,
}

DEFAULT_INEXACT_CONFIG = {
    "bg_value": 0,
    "show_progress": True,
    # Labelled pixels per class at least (points / stroke pixels topped up inside
    # A), mirroring min_per_class of incomplete labels.
    "min_points_per_class": 2,
    # One point / one stroke per A region (8-connected, per class) of at least this many px.
    "min_region_area": 9,
    # Each stroke end is trimmed or extended (equal odds) by U(a/2, a) half stroke lengths.
    "scribble_end_jitter": 0.5,
}
# Weak labels have no seed of their own: repeat r is drawn from
# SplitConfig().repeat_seeds()[r] (the seed in its repeat folder name) through
# stream_seed.


# ---------------------------------------------------------------------------
# 4. Train/val/test splits (data/generate_splits.py)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 5.0 / 14.0
    val_ratio: float = 2.0 / 14.0
    test_ratio: float = 0.5
    bg_value: int = 0
    seed: int = 42
    repeat_count: int = 5
    num_workers: int = 5
    overwrite: bool = False
    show_progress: bool = True
    weak_types: tuple[str, ...] = SUPERVISION_DIRS
    # Train / val: per class, A's pixels split at random train_ratio : val_ratio
    # (repeat seed); dev share of the non-official split = train_ratio + val_ratio.
    # spatial_*: tile split of the 2026-11 data (data/split/spatial.py), no longer
    # used by the generators; kept for reading that data's dev_region records.
    spatial_tile_size: int = 32
    spatial_min_objects: int = 4
    spatial_buffer: int = 8
    # Side of the source-pixel blocks (see SOURCE_PIXEL_BLOCK); 1 = every pixel.
    pixel_block: int = 1

    def __post_init__(self) -> None:
        ratios = {
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
        }
        for name, value in ratios.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}.")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}.")
        if self.repeat_count <= 0:
            raise ValueError("repeat_count must be positive.")
        if self.num_workers <= 0:
            raise ValueError("num_workers must be positive.")
        if self.spatial_tile_size <= 0:
            raise ValueError("spatial_tile_size must be positive.")
        if self.spatial_min_objects < 1:
            raise ValueError("spatial_min_objects must be >= 1.")
        if self.spatial_buffer < 0:
            raise ValueError("spatial_buffer must be non-negative.")
        if self.pixel_block < 1:
            raise ValueError("pixel_block must be >= 1.")
        if not self.weak_types:
            raise ValueError("weak_types must contain at least one supervision type.")
        unknown_types = tuple(
            weak_type for weak_type in self.weak_types if weak_type not in SUPERVISION_DIRS
        )
        if unknown_types:
            raise ValueError(
                f"Unknown weak supervision type(s): {', '.join(unknown_types)}. "
                f"Available: {', '.join(SUPERVISION_DIRS)}."
            )
        if len(set(self.weak_types)) != len(self.weak_types):
            raise ValueError("weak_types must not contain duplicates.")

    def repeat_seeds(self) -> tuple[int, ...]:
        if self.repeat_count == 1:
            return (int(self.seed),)
        rng = np.random.default_rng(self.seed)
        return tuple(int(seed) for seed in rng.integers(0, np.iinfo(np.int32).max, size=self.repeat_count))

    def for_dataset(self, dataset_name: str) -> "SplitConfig":
        """This config with the dataset's source-pixel block (SOURCE_PIXEL_BLOCK)."""
        return replace(self, pixel_block=SOURCE_PIXEL_BLOCK.get(dataset_name, 1))

    @classmethod
    def add_split_param_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        defaults = cls()
        parser.add_argument("--train-ratio", type=float, default=defaults.train_ratio)
        parser.add_argument("--val-ratio", type=float, default=defaults.val_ratio)
        parser.add_argument("--test-ratio", type=float, default=defaults.test_ratio)
        parser.add_argument("--bg-value", type=int, default=defaults.bg_value)
        parser.add_argument("--seed", type=int, default=defaults.seed)
        parser.add_argument("--repeat-count", type=int, default=defaults.repeat_count)

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        defaults = cls()
        cls.add_split_param_cli_args(parser)
        parser.add_argument("--num-workers", "-num-workers", type=int, default=defaults.num_workers)
        parser.add_argument(
            "--overwrite",
            action="store_true",
            default=defaults.overwrite,
            help=(
                "Delete the weak label's <weak_label>_splits directory before regeneration. "
                "By default, complete repeats are skipped."
            ),
        )
        parser.add_argument("--no-progress", action="store_true", default=not defaults.show_progress)
        parser.add_argument(
            "--weak-type",
            "--supervision-type",
            dest="weak_types",
            nargs="+",
            choices=(*SUPERVISION_DIRS, "all"),
            default=list(defaults.weak_types),
            help=(
                "Weak supervision type(s) to process. Choose one or more of "
                f"{', '.join(SUPERVISION_DIRS)}, or 'all'. The default comes "
                "from SplitConfig.weak_types."
            ),
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "SplitConfig":
        requested_types = tuple(args.weak_types)
        weak_types = SUPERVISION_DIRS if "all" in requested_types else requested_types
        return cls(
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            bg_value=args.bg_value,
            seed=args.seed,
            repeat_count=args.repeat_count,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
            show_progress=not args.no_progress,
            weak_types=weak_types,
        )
