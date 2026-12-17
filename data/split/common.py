from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import shutil
from typing import Iterable

import numpy as np

from data.config import (
    ANNOTATED_SET_STEM,
    ANNOTATION_DIR,
    PER_REPEAT_WEAK_DIRS,
    SPLIT_REGION_STEM,
    SKIP_LABEL_STEMS,
    SUPERVISION_DIRS,
    WEAK_METADATA_FILENAME,
    SplitConfig,
    repeat_dir_name,
    splits_dir,
)


@dataclass(frozen=True)
class WeakLabelSource:
    """One weak label: a shared raster, or one raster per repeat folder.

    See the layout in ``data/config.py``: incomplete, inaccurate, and
    non-official inexact labels are read from
    ``<name>_splits/<repeat>/<name>.tif``; official-test inexact labels are read
    from ``<weak type>/<name>.tif``.
    """

    name: str
    weak_type: str
    weak_dir: Path
    per_repeat_override: bool | None = None

    @property
    def per_repeat(self) -> bool:
        if self.per_repeat_override is not None:
            return self.per_repeat_override
        return self.weak_type in PER_REPEAT_WEAK_DIRS

    @property
    def base_output_dir(self) -> Path:
        """``<weak dir>/<name>``; its ``_splits`` sibling holds the repeats."""
        return self.weak_dir / self.name

    def label_path(self, repeat_index: int, seed: int) -> Path:
        if self.per_repeat:
            return splits_dir(self.weak_dir, self.name) / repeat_dir_name(repeat_index, seed) / f"{self.name}.tif"
        return self.weak_dir / f"{self.name}.tif"

    def read_label(self, repeat_index: int, seed: int) -> np.ndarray:
        path = self.label_path(repeat_index, seed)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing weak label {path}; run data/generate_weak_labels.py for this "
                "dataset with the same repeat seeds first."
            )
        return _read_tif_label(path)


def iter_weak_label_sources(
    dataset_dir: Path,
    weak_types: Iterable[str] = SUPERVISION_DIRS,
) -> Iterable[WeakLabelSource]:
    """Yield the weak labels of the requested supervision types."""
    for weak_type in weak_types:
        if weak_type not in SUPERVISION_DIRS:
            raise ValueError(f"Unknown weak supervision type: {weak_type}")
        weak_dir = dataset_dir / weak_type
        if not weak_dir.exists():
            continue
        per_repeat_names = {
            path.stem
            for path in weak_dir.glob("*_splits/repeat_*/*.tif")
            if path.stem == path.parent.parent.name.removesuffix("_splits")
        }
        if weak_type in PER_REPEAT_WEAK_DIRS:
            for name in sorted(per_repeat_names - SKIP_LABEL_STEMS):
                yield WeakLabelSource(name, weak_type, weak_dir, per_repeat_override=True)
        else:
            top_names = {path.stem for path in weak_dir.glob("*.tif")}
            all_names = (per_repeat_names | top_names) - SKIP_LABEL_STEMS
            for name in sorted(all_names):
                is_per_repeat = name in per_repeat_names
                yield WeakLabelSource(name, weak_type, weak_dir, per_repeat_override=is_per_repeat)


def _ratio_counts(n: int, config: SplitConfig) -> tuple[int, int, int]:
    ratios = np.asarray(
        [config.train_ratio, config.val_ratio, config.test_ratio],
        dtype=np.float64,
    )
    raw = ratios * n
    counts = np.floor(raw).astype(np.int64)
    remainder = int(n - counts.sum())
    if remainder:
        order = np.argsort(-(raw - counts), kind="stable")
        counts[order[:remainder]] += 1
    active = np.flatnonzero(ratios > 0)
    if n >= len(active):
        for index in active:
            if counts[index] > 0:
                continue
            donors = [candidate for candidate in active if counts[candidate] > 1]
            if donors:
                donor = max(donors, key=lambda candidate: counts[candidate])
                counts[donor] -= 1
                counts[index] += 1
    elif n > 0:
        counts[:] = 0
        priority = [2, 0, 1]
        for index in priority:
            if ratios[index] > 0 and counts.sum() < n:
                counts[index] += 1
    return int(counts[0]), int(counts[1]), int(counts[2])


def fixed_master_split_masks(
    clean_label: np.ndarray,
    config: SplitConfig,
    *,
    valid_image_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train / val pools of one repeat, shared by every weak label of the repeat.

    ``clean_label`` holds the clean labels of the annotated set A (background elsewhere).
    Per class, A's valid pixels are split at random train_ratio : val_ratio
    (``default_rng(config.seed)``; with ``pixel_block`` > 1 whole source-pixel blocks,
    stratified by majority class). Every other valid pixel joins a pool by a coordinate
    hash, so weak labels outside A (boundary, mixed, scribble) have a pool too; pass a
    valid mask without the test pixels. The third mask (a test pool) is empty: the test
    split is a fixed raster (the official one, or the non-official split's test region).
    On Houston2013 (A = official training labels) these are the pools of the 2026-10 data.
    """
    valid = _normalized_valid_image_mask(
        valid_image_mask,
        clean_label.shape,
        name="master split image",
    )
    train_mask = np.zeros(clean_label.shape, dtype=bool)
    val_mask = np.zeros(clean_label.shape, dtype=bool)
    test_mask = np.zeros(clean_label.shape, dtype=bool)
    rng = np.random.default_rng(config.seed)
    foreground = valid & (clean_label != config.bg_value)
    background = valid & (clean_label == config.bg_value)
    total = config.train_ratio + config.val_ratio
    if total <= 0:
        raise ValueError("train_ratio + val_ratio must be positive.")
    pool_config = replace(
        config,
        train_ratio=config.train_ratio / total,
        val_ratio=config.val_ratio / total,
        test_ratio=0.0,
        repeat_count=1,
        num_workers=1,
        show_progress=False,
    )
    if config.pixel_block > 1:
        _split_blocks_train_val(foreground, clean_label, rng, pool_config, train_mask, val_mask)
    else:
        for cls in np.unique(clean_label[foreground]):
            coords = np.argwhere(foreground & (clean_label == cls))
            coords = coords[rng.permutation(len(coords))]
            n_train, n_val, _ = _ratio_counts(len(coords), pool_config)
            train_coords = coords[:n_train]
            val_coords = coords[n_train:n_train + n_val]
            train_mask[train_coords[:, 0], train_coords[:, 1]] = True
            if len(val_coords):
                val_mask[val_coords[:, 0], val_coords[:, 1]] = True
    _assign_background_train_val(background, train_mask, val_mask, config)
    return train_mask, val_mask, test_mask


MasterPools = tuple[np.ndarray, np.ndarray, np.ndarray]
_MASTER_POOL_CACHE: dict[tuple, MasterPools] = {}
_MASTER_POOL_CACHE_SIZE = 16


def _array_digest(array: np.ndarray | None) -> tuple:
    if array is None:
        return (None,)
    array = np.ascontiguousarray(array)
    digest = hashlib.sha1(array.tobytes()).hexdigest()
    return (array.shape, str(array.dtype), digest)


def cached_master_split_masks(
    clean_label: np.ndarray,
    config: SplitConfig,
    *,
    valid_image_mask: np.ndarray | None = None,
) -> MasterPools:
    """``fixed_master_split_masks`` computed once per repeat seed and label set.

    The pools depend only on the clean labels of A, the validity mask, the
    ratios and the seed, so every weak label of a repeat shares them.
    """

    key = (
        int(config.seed),
        float(config.train_ratio),
        float(config.val_ratio),
        float(config.test_ratio),
        int(config.bg_value),
        int(config.pixel_block),
        _array_digest(clean_label),
        _array_digest(valid_image_mask),
    )
    pools = _MASTER_POOL_CACHE.get(key)
    if pools is None:
        pools = fixed_master_split_masks(
            clean_label,
            config,
            valid_image_mask=valid_image_mask,
        )
        if len(_MASTER_POOL_CACHE) >= _MASTER_POOL_CACHE_SIZE:
            _MASTER_POOL_CACHE.pop(next(iter(_MASTER_POOL_CACHE)))
        _MASTER_POOL_CACHE[key] = pools
    return pools


def guard_sparse_class_pools(
    master_pools: MasterPools,
    weak_labels: Iterable[np.ndarray],
    config: SplitConfig,
) -> MasterPools:
    """Give every weak class at least one train and one validation pixel.

    Sparse weak labels (e.g. incomplete 1% on a small class) can put all of a
    class's labelled pixels in one pool. For each class with at least two
    labelled pixels in the train+val pools whose train or validation share is
    empty, one labelled pixel is moved to the empty pool. Everything else keeps
    its master-pool assignment, and the test pool is never touched.

    ``weak_labels`` are nested rasters ordered from sparsest to densest (the
    incomplete rates). Moves made for a sparse raster carry over to the denser
    ones, and a move for a denser raster picks a pixel that the sparser rasters
    do not label, so train and validation stay nested across rates. Returns the
    input pools unchanged (not copied) when nothing moves.
    """

    train_pool, val_pool, test_pool = master_pools
    copied = False
    previous_labeled: np.ndarray | None = None
    block = int(config.pixel_block)
    width = train_pool.shape[1]

    def cell(pixel: int) -> np.ndarray:
        """Flat indices of the source-pixel block holding ``pixel`` (itself when block == 1)."""
        if block == 1:
            return np.asarray([pixel])
        y, x = divmod(pixel, width)
        y0, x0 = y - y % block, x - x % block
        ys = np.arange(y0, min(y0 + block, train_pool.shape[0]))
        xs = np.arange(x0, min(x0 + block, width))
        return (ys[:, None] * width + xs[None, :]).ravel()

    for weak_label in weak_labels:
        weak_label = np.asarray(weak_label)
        if weak_label.shape != train_pool.shape:
            raise ValueError(
                f"Label shape mismatch: weak {weak_label.shape} vs pools {train_pool.shape}"
            )
        labeled = (weak_label != config.bg_value).ravel()
        flat_train = train_pool.ravel()
        flat_val = val_pool.ravel()
        index = np.flatnonzero(labeled & (flat_train | flat_val))
        classes = weak_label.ravel()[index]
        in_train = flat_train[index]
        for cls in np.unique(classes):
            cls_index = index[classes == cls]
            cls_in_train = in_train[classes == cls]
            n_train = int(cls_in_train.sum())
            n_val = len(cls_index) - n_train
            if len(cls_index) == 1:
                if n_train == 0 and config.train_ratio > 0:
                    if not copied:
                        train_pool, val_pool = train_pool.copy(), val_pool.copy()
                        flat_train, flat_val = train_pool.ravel(), val_pool.ravel()
                        copied = True
                    members = cell(int(cls_index[0]))
                    members = members[flat_train[members] | flat_val[members]]
                    flat_train[members] = True
                    flat_val[members] = False
                continue
            if len(cls_index) < 2 or (n_train and n_val):
                continue
            source = cls_index[cls_in_train] if n_val == 0 else cls_index[~cls_in_train]
            if previous_labeled is not None:
                fresh = source[~previous_labeled[source]]
                if len(fresh):
                    source = fresh
            rng = np.random.default_rng([int(config.seed) & 0xFFFFFFFF, int(cls)])
            pixel = int(source[rng.integers(len(source))])
            if not copied:
                train_pool, val_pool = train_pool.copy(), val_pool.copy()
                flat_train, flat_val = train_pool.ravel(), val_pool.ravel()
                copied = True
            moved_to_val = n_val == 0
            members = cell(pixel)
            members = members[flat_train[members] | flat_val[members]]
            flat_train[members] = not moved_to_val
            flat_val[members] = moved_to_val
        previous_labeled = labeled
    return train_pool, val_pool, test_pool


def incomplete_rate_family(weak_dir: Path, repeat_index: int, seed: int) -> list[np.ndarray]:
    """Read one repeat's nested ``incomplete_labels_<rate>percent`` rasters, sparsest first."""

    def rate(name: str) -> float:
        token = name.removeprefix("incomplete_labels_").removesuffix("percent")
        return float(token.replace("p", "."))

    sources = [
        source
        for source in iter_weak_label_sources(weak_dir.parent, ("incomplete_labels",))
        if source.name.startswith("incomplete_labels_") and source.name.endswith("percent")
    ]
    return [
        source.read_label(repeat_index, seed)
        for source in sorted(sources, key=lambda source: rate(source.name))
    ]


GUARDED_WEAK_TYPES = ("incomplete_labels", "inexact_labels")


def guard_sparse_label_pools(
    pools: dict[int, MasterPools],
    source: WeakLabelSource,
    repeats: Iterable[tuple[int, int]],
    config: SplitConfig,
) -> dict[int, MasterPools]:
    """Apply ``guard_sparse_class_pools`` to the pools of sparse weak labels.

    ``pools`` maps repeat seed to that repeat's pools. Incomplete labels are
    guarded with the repeat's whole rate family (not only the current raster),
    which keeps train and validation nested across rates. Inexact labels
    (points, scribbles) are guarded with their own raster: a class with two
    points would otherwise often keep both in one pool. Noisy labels cover
    every training pixel and keep the plain pools.
    """

    if source.weak_type not in GUARDED_WEAK_TYPES or not pools:
        return pools
    guarded = dict(pools)
    for repeat_index, seed in repeats:
        if seed in pools:
            if source.weak_type == "incomplete_labels":
                family = incomplete_rate_family(source.weak_dir, repeat_index, seed)
            else:
                family = [source.read_label(repeat_index, seed)]
            guarded[seed] = guard_sparse_class_pools(pools[seed], family, replace(config, seed=seed))
    return guarded


def _block_ids(mask: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """(flat pixel indices of ``mask``, id of the ``block`` x ``block`` cell holding each)."""
    rows, cols = np.nonzero(mask)
    blocks_per_row = -(-mask.shape[1] // block)
    return rows * mask.shape[1] + cols, (rows // block) * blocks_per_row + cols // block


def _split_blocks_train_val(
    foreground: np.ndarray,
    clean_label: np.ndarray,
    rng: np.random.Generator,
    pool_config: SplitConfig,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
) -> None:
    """Assign whole source-pixel blocks to train or val, stratified by majority class.

    Each block's labelled pixels go to one pool; blocks are grouped by the
    class most of their labelled pixels have (ties: the smaller class id) and
    each group is split with the pool ratio, like the per-pixel split.
    """
    flat, block_id = _block_ids(foreground, pool_config.pixel_block)
    classes = clean_label.ravel()[flat].astype(np.int64)
    blocks, inverse = np.unique(block_id, return_inverse=True)
    n_classes = int(classes.max()) + 1
    votes = np.zeros((len(blocks), n_classes), dtype=np.int64)
    np.add.at(votes, (inverse, classes), 1)
    majority = np.argmax(votes, axis=1)
    in_train = np.zeros(len(blocks), dtype=bool)
    in_val = np.zeros(len(blocks), dtype=bool)
    for cls in np.unique(majority):
        members = np.flatnonzero(majority == cls)
        members = members[rng.permutation(len(members))]
        n_train, n_val, _ = _ratio_counts(len(members), pool_config)
        in_train[members[:n_train]] = True
        in_val[members[n_train:n_train + n_val]] = True
    train_mask.ravel()[flat[in_train[inverse]]] = True
    val_mask.ravel()[flat[in_val[inverse]]] = True


def _assign_background_train_val(
    background: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    config: SplitConfig,
) -> None:
    """Hash-assign background pixels (whole source-pixel blocks when pixel_block > 1).

    With blocks, background pixels of a block that also holds labelled pixels
    follow that block's pool; the other blocks are hashed on their block cell.
    """
    total = config.train_ratio + config.val_ratio
    if total <= 0:
        return
    threshold = config.train_ratio / total
    block = int(config.pixel_block)
    width = background.shape[1]
    x = np.arange(width, dtype=np.uint64) // np.uint64(block)
    seed = np.uint64(config.seed & 0xFFFFFFFF)
    labelled_train = train_mask.copy() if block > 1 else None
    labelled_val = val_mask.copy() if block > 1 else None
    for y in range(background.shape[0]):
        row_mask = background[y]
        if not bool(np.any(row_mask)):
            continue
        y_key = np.uint64(((y // block) * 0x9E3779B185EBCA87) & 0xFFFFFFFFFFFFFFFF)
        values = x ^ y_key ^ seed
        values ^= values >> np.uint64(30)
        values *= np.uint64(0xBF58476D1CE4E5B9)
        values ^= values >> np.uint64(27)
        values *= np.uint64(0x94D049BB133111EB)
        values ^= values >> np.uint64(31)
        scores = values.astype(np.float64) / float(np.iinfo(np.uint64).max)
        row_train = row_mask & (scores < threshold)
        train_mask[y, row_train] = True
        val_mask[y, row_mask & ~row_train] = True
    if block > 1:
        # Background next to labelled pixels of the same block joins their pool.
        cells = (-(-background.shape[0] // block), -(-background.shape[1] // block))
        for source, target, other in ((labelled_train, train_mask, val_mask), (labelled_val, val_mask, train_mask)):
            flat, block_id = _block_ids(source, block)
            hit = np.zeros(cells[0] * cells[1], dtype=bool)
            hit[block_id] = True
            bg_flat, bg_block = _block_ids(background, block)
            follow = bg_flat[hit[bg_block]]
            target.ravel()[follow] = True
            other.ravel()[follow] = False


def make_master_pool_weak_clean_split(
    weak_label: np.ndarray,
    clean_label: np.ndarray,
    config: SplitConfig,
    *,
    include_unlabeled: bool = False,
    fixed_test_label: np.ndarray | None = None,
    valid_image_mask: np.ndarray | None = None,
    test_valid_image_mask: np.ndarray | None = None,
    master_pools: MasterPools | None = None,
    guard_sparse_classes: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Intersect a weak raster with the repeat's master pools.

    ``clean_label`` holds the clean labels of the annotated set A. train / val
    are the weak labels on the train / val pool; test is ``fixed_test_label``
    (the official test raster, or the clean labels of the non-official split's
    test region) on its valid pixels. ``unlabeled_train`` (requested for
    incomplete labels only) holds every pixel of A (train or val pool) that has
    no weak label, so train, val and unlabeled_train partition A at every rate:
    the rate only sets the share of L, nested weak labels keep train and val
    nested, and U shrinks as the rate grows. Pixels outside A never qualify.
    Noisy labels cover A; for inexact labels the unlabelled pixels are part of
    the weak supervision itself, so neither has an unlabeled split.

    ``master_pools`` may be passed in when the caller already computed them
    for this repeat (see ``cached_master_split_masks``). With
    ``guard_sparse_classes`` every weak class that has at least two labelled
    pixels gets at least one train and one validation pixel
    (see ``guard_sparse_class_pools``).
    """

    if weak_label.shape != clean_label.shape:
        raise ValueError(
            f"Label shape mismatch: weak {weak_label.shape} vs clean {clean_label.shape}"
        )
    if master_pools is None:
        master_pools = cached_master_split_masks(
            clean_label,
            config,
            valid_image_mask=valid_image_mask,
        )
    if guard_sparse_classes:
        master_pools = guard_sparse_class_pools(master_pools, [weak_label], config)
    train_pool, val_pool, internal_test_mask = master_pools
    train_mask = train_pool & (weak_label != config.bg_value)
    val_mask = val_pool & (weak_label != config.bg_value)
    test_label = clean_label if fixed_test_label is None else fixed_test_label
    if fixed_test_label is None:
        test_mask = internal_test_mask
    else:
        test_valid = _normalized_valid_image_mask(
            test_valid_image_mask,
            test_label.shape,
            name="test image",
        )
        test_mask = test_valid & (test_label != config.bg_value)

    result = {
        "train": _coords_and_labels_from_mask(weak_label, train_mask),
        "val": _coords_and_labels_from_mask(weak_label, val_mask),
        "test": _coords_and_labels_from_mask(test_label, test_mask),
    }
    if include_unlabeled:
        unlabeled_mask = (
            (train_pool | val_pool)
            & (clean_label != config.bg_value)
            & (weak_label == config.bg_value)
        )
        result["unlabeled_train"] = {
            "coords": np.argwhere(unlabeled_mask).astype(np.int32, copy=False).reshape(-1, 2)
        }
    _validate_split_result(
        result,
        test_label,
        test_mask,
        config,
        test_is_external=fixed_test_label is not None,
        source_shape=weak_label.shape,
    )
    return result


def _validate_split_result(
    result: dict[str, dict[str, np.ndarray]],
    test_label: np.ndarray,
    test_mask: np.ndarray,
    config: SplitConfig,
    *,
    test_is_external: bool,
    source_shape: tuple[int, int],
) -> None:
    occupied = np.zeros(source_shape, dtype=np.uint8)
    split_codes = {"train": 1, "val": 2, "test": 3, "unlabeled_train": 4}
    for name, values in result.items():
        if test_is_external and name == "test":
            continue
        coords = np.asarray(values["coords"], dtype=np.int64).reshape(-1, 2)
        if not len(coords):
            continue
        in_bounds = (
            (coords[:, 0] >= 0)
            & (coords[:, 0] < source_shape[0])
            & (coords[:, 1] >= 0)
            & (coords[:, 1] < source_shape[1])
        )
        if not bool(np.all(in_bounds)):
            raise ValueError(f"Out-of-bounds coordinates in {name} split.")
        previous = occupied[coords[:, 0], coords[:, 1]]
        if bool(np.any(previous != 0)):
            raise ValueError(f"Split coordinate overlap detected in {name} split.")
        occupied[coords[:, 0], coords[:, 1]] = split_codes[name]
    expected_classes = {
        int(cls) for cls in np.unique(test_label[test_mask]) if int(cls) != config.bg_value
    }
    actual_classes = {
        int(cls) for cls in np.asarray(result["test"]["labels"]) if int(cls) != config.bg_value
    }
    if actual_classes != expected_classes:
        raise ValueError(
            f"Test class coverage mismatch: expected={sorted(expected_classes)}, "
            f"actual={sorted(actual_classes)}."
        )


def _coords_and_labels_from_mask(
    label: np.ndarray,
    mask: np.ndarray,
) -> dict[str, np.ndarray]:
    coords = np.argwhere(mask).astype(np.int32, copy=False).reshape(-1, 2)
    labels = (
        label[coords[:, 0], coords[:, 1]].astype(np.int64, copy=False)
        if len(coords)
        else np.empty((0,), dtype=np.int64)
    )
    return {"coords": coords, "labels": labels}


def _normalized_valid_image_mask(
    valid_image_mask: np.ndarray | None,
    shape: tuple[int, int],
    *,
    name: str,
) -> np.ndarray:
    if valid_image_mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(valid_image_mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(
            f"{name.capitalize()} validity mask shape mismatch: {mask.shape} vs {shape}."
        )
    return mask


def _save_split_npz(
    output_dir: Path,
    split_data: dict[str, dict[str, np.ndarray]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, arrays in split_data.items():
        np.savez_compressed(output_dir / f"{split_name}.npz", **arrays)


def clear_split_outputs(repeat_dir: Path) -> None:
    """Remove the split indexes and metadata of one repeat folder.

    Weak-label rasters (``*.tif``) stay; everything else (``*.npz``,
    ``split_metadata.json``, the old ``pixel_based/`` folder) is generated by
    the split step. A folder left empty is removed.
    """

    if not repeat_dir.is_dir():
        return
    if not (repeat_dir.name.startswith("repeat_") and repeat_dir.parent.name.endswith("_splits")):
        raise ValueError(f"Refusing to clear a folder that is not a split repeat: {repeat_dir}")
    for child in repeat_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        elif child.suffix.lower() != ".tif":
            child.unlink()
    if not any(repeat_dir.iterdir()):
        repeat_dir.rmdir()


def _remove_generated_split_outputs(base_output_dir: Path) -> None:
    """Clear every repeat of ``<weak_label>_splits`` and drop its manifest.

    Per-repeat weak-label rasters are kept, so ``--overwrite`` rebuilds the
    splits without regenerating the labels.
    """

    target = _repeat_root_dir(base_output_dir)
    if not target.exists():
        return
    if not target.is_dir():
        raise ValueError(f"Refusing to remove non-directory split output: {target}")
    for repeat_dir in sorted(target.glob("repeat_*")):
        clear_split_outputs(repeat_dir)
    manifest = target / "manifest.json"
    if manifest.exists():
        manifest.unlink()
    if not any(target.iterdir()):
        target.rmdir()


def mask_sha256(mask: np.ndarray) -> str:
    """Return a deterministic SHA256 hex digest of a boolean 2D mask."""
    contiguous = np.ascontiguousarray(mask, dtype=np.bool_)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def read_dev_region_record(weak_dir: Path) -> dict | None:
    """Read ``dev_region`` from ``<weak_dir>/weak_metadata.json`` if present (tile-split data of 2026-11)."""
    metadata_path = Path(weak_dir) / WEAK_METADATA_FILENAME
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    params = metadata.get("parameters") or {}
    if isinstance(params, dict) and "dev_region" in params:
        return params["dev_region"]
    return metadata.get("dev_region")


def read_repeat_annotation(dataset_dir: Path, repeat_index: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    """(annotated set A, split region or None) of one repeat, written by data/generate_weak_labels.py."""
    folder = Path(dataset_dir) / ANNOTATION_DIR / repeat_dir_name(repeat_index, seed)
    annotated_path = folder / f"{ANNOTATED_SET_STEM}.tif"
    if not annotated_path.is_file():
        raise FileNotFoundError(
            f"Missing annotated set {annotated_path}; run data/generate_weak_labels.py for this "
            "dataset with the same repeat seeds first."
        )
    region_path = folder / f"{SPLIT_REGION_STEM}.tif"
    region = _read_tif_label(region_path).astype(np.uint8) if region_path.is_file() else None
    return _read_tif_label(annotated_path) != 0, region


def _reject_other_split_policy(records: list[dict | None], expected: str, output_dir: Path) -> None:
    """Refuse to keep repeats written under another split policy."""
    for record in records:
        if record is None:
            continue
        metadata = json.loads(Path(record["metadata_path"]).read_text(encoding="utf-8"))
        found = metadata.get("split_policy")
        if found != expected:
            raise ValueError(
                f"Existing splits below {output_dir}_splits use split_policy {found!r}, "
                f"expected {expected!r}. Rerun data/generate_splits.py with --overwrite for this dataset "
                "to replace them."
            )


def _existing_repeat_record(
    base_output_dir: Path,
    repeat_index: int,
    repeat_seed: int,
    config: SplitConfig,
    *,
    include_unlabeled: bool,
    announce: bool = True,
) -> dict | None:
    if config.overwrite:
        return None
    repeat_dir = _repeat_output_dir(base_output_dir, repeat_index, repeat_seed)
    if not _split_output_complete(repeat_dir, include_unlabeled=include_unlabeled):
        return None
    if announce:
        print(f"Skipping existing split output: {repeat_dir}")
    return {
        "repeat_index": repeat_index,
        "seed": repeat_seed,
        "metadata_path": str(repeat_dir / "split_metadata.json"),
        "relative_dir": repeat_dir.name,
        "skipped": True,
    }


def _split_output_complete(
    output_dir: Path,
    *,
    include_unlabeled: bool = False,
) -> bool:
    required = [output_dir / "split_metadata.json"]
    required.extend(output_dir / f"{name}.npz" for name in ("train", "val", "test"))
    if include_unlabeled:
        required.append(output_dir / "unlabeled_train.npz")
    return all(path.is_file() for path in required)


def _repeat_output_dir(
    base_output_dir: Path,
    repeat_index: int,
    seed: int,
    repeat_count: int | None = None,
) -> Path:
    del repeat_count
    return _repeat_root_dir(base_output_dir) / repeat_dir_name(repeat_index, seed)


def _repeat_root_dir(base_output_dir: Path, repeat_count: int | None = None) -> Path:
    del repeat_count
    return splits_dir(base_output_dir.parent, base_output_dir.name)


def _save_repeat_manifest(
    base_output_dir: Path,
    config: SplitConfig,
    repeats: list[dict],
) -> None:
    manifest_dir = _repeat_root_dir(base_output_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    portable_repeats = []
    for record in repeats:
        portable_record = dict(record)
        relative_dir = str(portable_record.get("relative_dir") or "")
        if not relative_dir:
            relative_dir = Path(str(portable_record["metadata_path"])).parent.name
            portable_record["relative_dir"] = relative_dir
        portable_record["metadata_path"] = (
            Path(relative_dir) / "split_metadata.json"
        ).as_posix()
        portable_repeats.append(portable_record)

    manifest = {
        "base_seed": config.seed,
        "repeat_count": config.repeat_count,
        "repeat_seeds": [record["seed"] for record in portable_repeats],
        "repeats": portable_repeats,
    }
    with (manifest_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")


def _save_metadata(
    output_path: Path,
    dataset_name: str,
    config: SplitConfig,
    split_image_paths: dict[str, str],
    split_label_paths: dict[str, str],
    split_data: dict[str, dict[str, np.ndarray]],
    *,
    split_policy: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": dataset_name,
        "split_image_paths": _portable_split_paths(split_image_paths, dataset_name),
        "split_label_paths": _portable_split_paths(split_label_paths, dataset_name),
        "split_policy": split_policy,
        "seed": config.seed,
        "split_ratios": {
            "train": config.train_ratio,
            "val": config.val_ratio,
            "test": config.test_ratio,
        },
        "bg_value": config.bg_value,
        "split_counts": _split_counts(split_data),
        "coordinate_hashes": {
            name: _coordinate_hash(values["coords"])
            for name, values in split_data.items()
        },
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
        file.write("\n")


def _split_counts(
    split_data: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, object]]:
    counts = {}
    for name, values in split_data.items():
        record: dict[str, object] = {"total": int(len(values["coords"]))}
        if "labels" in values:
            classes, class_counts = np.unique(values["labels"], return_counts=True)
            record["by_class"] = {
                str(int(cls)): int(count)
                for cls, count in zip(classes, class_counts)
            }
        counts[name] = record
    return counts


def _coordinate_hash(coords: np.ndarray) -> str:
    normalized = np.asarray(coords, dtype=np.int32).reshape(-1, 2)
    return hashlib.sha256(np.ascontiguousarray(normalized).tobytes()).hexdigest()


def _portable_split_paths(paths: dict[str, str], dataset_name: str) -> dict[str, str]:
    """Store paths relative to the configured dataset root."""
    portable = {}
    for split, raw_path in paths.items():
        path = Path(raw_path)
        parts = path.parts
        if dataset_name in parts:
            dataset_index = parts.index(dataset_name)
            path = Path(*parts[dataset_index:])
        elif path.is_absolute():
            raise ValueError(
                f"Split path is outside dataset '{dataset_name}' and cannot be made portable: {path}"
            )
        portable[split] = path.as_posix()
    return portable

def _primary_image_path(dataset_dir: Path) -> Path:
    image_dir = dataset_dir / "images"
    preferred = image_dir / "image.tif"
    if preferred.exists():
        return preferred
    images = sorted(image_dir.glob("*.tif"))
    if not images:
        raise FileNotFoundError(f"No tif image found in: {image_dir}")
    return images[0]


def _read_tif_label(path: Path) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        return src.read(1)


_VALID_MASK_CHUNK_BYTES = 256 * 1024 * 1024


def _read_tif_valid_pixel_mask(path: Path) -> np.ndarray:
    """Return pixels with valid, finite, nonzero spectra in every HSI band.

    Reads full-width row bands of up to ~256 MB; iterating the file's own
    blocks (single rows or 256x256 band-interleaved tiles) was ~30x slower.
    """

    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        valid = np.zeros((src.height, src.width), dtype=bool)
        row_bytes = src.width * src.count * np.dtype(src.dtypes[0]).itemsize
        rows_per_chunk = max(1, _VALID_MASK_CHUNK_BYTES // max(1, row_bytes))
        for y0 in range(0, src.height, rows_per_chunk):
            y1 = min(src.height, y0 + rows_per_chunk)
            window = Window(0, y0, src.width, y1 - y0)
            data = src.read(window=window, masked=False)
            band_masks = src.read_masks(window=window)
            window_valid = np.all(band_masks > 0, axis=0)
            window_valid &= np.all(np.isfinite(data), axis=0)
            window_valid &= np.any(data != 0, axis=0)
            valid[y0:y1] = window_valid
    return valid
