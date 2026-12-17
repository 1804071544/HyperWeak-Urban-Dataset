"""Splits for datasets with an official clean test split (Houston2013, Houston2018).

The annotated set A is the official training label set, so the train/val pools
(``fixed_master_split_masks``) are drawn from the official training labels and
shared by every weak label of a repeat; the test split is the official test
raster on its test image (the full scene for Houston2018, the same image for
Houston2013). On Houston2013 the pools are those of the 2026-10 data.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from data.utils.progress import progress

from .common import (
    WeakLabelSource,
    _existing_repeat_record as _common_existing_repeat_record,
    _read_tif_label,
    _read_tif_valid_pixel_mask,
    _reject_other_split_policy,
    _remove_generated_split_outputs,
    _repeat_output_dir,
    _repeat_root_dir,
    _save_metadata,
    _save_repeat_manifest,
    _save_split_npz,
    _split_output_complete,
    MasterPools,
    cached_master_split_masks,
    guard_sparse_label_pools,
    iter_weak_label_sources,
    make_master_pool_weak_clean_split,
)
from data.config import SPLIT_METADATA_FILENAME, SplitConfig


def create_houston2018_splits(
    dataset_name: str,
    dataset_dir: Path,
    train_image_path: Path,
    clean_label_path: Path,
    config: SplitConfig,
    *,
    test_image_path: Path | None = None,
    test_label_path: Path | None = None,
) -> None:
    """Create official-test splits; defaults are the Houston2018 file names."""
    config = config.for_dataset(dataset_name)
    test_image_path = Path(test_image_path or dataset_dir / "images" / "full_image.tif")
    test_label_path = Path(test_label_path or dataset_dir / "clean_labels" / "Test_Labels.tif")
    if not test_image_path.exists():
        raise FileNotFoundError(f"Missing {dataset_name} test image: {test_image_path}")
    if not test_label_path.exists():
        raise FileNotFoundError(f"Missing {dataset_name} official test labels: {test_label_path}")
    if not clean_label_path.exists():
        raise FileNotFoundError(f"Missing {dataset_name} train clean labels: {clean_label_path}")

    train_clean_label = _read_tif_label(clean_label_path)
    test_label = _read_tif_label(test_label_path)
    sources = list(iter_weak_label_sources(dataset_dir, config.weak_types))
    if not sources:
        selected = ", ".join(config.weak_types)
        raise FileNotFoundError(
            f"No weak labels found below {dataset_dir} for type(s): {selected}"
        )
    train_image_valid_mask = None
    test_image_valid_mask = None

    for source in progress(
        sources,
        desc=f"Split labels for {dataset_name}",
        unit="label",
        enabled=config.show_progress,
    ):
        output_dir = source.base_output_dir
        print(
            f"[Splits] Processing {dataset_name}/{source.weak_type}/{source.name}."
        )
        if config.overwrite:
            _remove_generated_split_outputs(output_dir)
        existing_records = [
            _existing_repeat_record(
                output_dir,
                source.weak_type,
                repeat_index,
                repeat_seed,
                config,
                announce=False,
            )
            for repeat_index, repeat_seed in enumerate(config.repeat_seeds())
        ]
        _reject_other_split_policy(existing_records, _split_policy(dataset_name), output_dir)
        if all(record is not None for record in existing_records):
            print(f"Skipping existing split outputs: {_repeat_root_dir(output_dir, config.repeat_count)}")
            _save_repeat_manifest(output_dir, config, existing_records)
            continue

        if train_image_valid_mask is None:
            train_image_valid_mask = _read_tif_valid_pixel_mask(train_image_path)
        if test_image_valid_mask is None:
            # Houston2013 evaluates on the training image itself.
            same_image = test_image_path.resolve() == train_image_path.resolve()
            if same_image:
                test_image_valid_mask = train_image_valid_mask.copy()
                # Official test pixels are background in the training labels, so noisy
                # labels can reach them; keep them out of the train/val pools.
                train_image_valid_mask = train_image_valid_mask & (test_label == config.bg_value)
            else:
                test_image_valid_mask = _read_tif_valid_pixel_mask(test_image_path)

        repeat_records = _run_houston2018_repeats(
            dataset_name,
            source,
            train_clean_label,
            test_label,
            clean_label_path,
            train_image_path,
            test_image_path,
            test_label_path,
            output_dir,
            config,
            train_image_valid_mask,
            test_image_valid_mask,
        )
        _save_repeat_manifest(output_dir, config, repeat_records)


def _make_houston2018_label_splits(
    train_label: np.ndarray,
    train_clean_label: np.ndarray,
    test_label: np.ndarray,
    label_group: str,
    label_path: Path,
    clean_label_path: Path,
    train_image_path: Path,
    test_image_path: Path,
    test_label_path: Path,
    config: SplitConfig,
    train_image_valid_mask: np.ndarray | None = None,
    test_image_valid_mask: np.ndarray | None = None,
    master_pools: MasterPools | None = None,
):
    split_image_paths = {
        "train": str(train_image_path),
        "val": str(train_image_path),
        "test": str(test_image_path),
    }
    split_label_paths = {
        "train": str(label_path),
        "val": str(label_path),
        "test": str(test_label_path),
    }
    has_unlabeled = _has_unlabeled_split(label_group)
    if has_unlabeled:
        split_image_paths["unlabeled_train"] = str(train_image_path)
        split_label_paths["unlabeled_train"] = str(label_path)
    if label_group == "incomplete_labels":
        pixel = make_houston2018_incomplete_split(
            train_label,
            train_clean_label,
            test_label,
            config,
            valid_image_mask=train_image_valid_mask,
            test_valid_image_mask=test_image_valid_mask,
            master_pools=master_pools,
        )
    else:
        pixel = make_fixed_eval_pixel_split(
            train_label,
            train_clean_label,
            test_label,
            config,
            train_valid_image_mask=train_image_valid_mask,
            test_valid_image_mask=test_image_valid_mask,
            master_pools=master_pools,
            include_unlabeled=has_unlabeled,
        )
    return pixel, split_image_paths, split_label_paths


def _has_unlabeled_split(label_group: str) -> bool:
    """Only incomplete labels have an unlabeled split (see ``make_master_pool_weak_clean_split``)."""
    return label_group == "incomplete_labels"


def _run_houston2018_repeats(
    dataset_name: str,
    source: WeakLabelSource,
    train_clean_label,
    test_label,
    clean_label_path: Path,
    train_image_path: Path,
    test_image_path: Path,
    test_label_path: Path,
    output_dir: Path,
    config: SplitConfig,
    train_image_valid_mask: np.ndarray | None,
    test_image_valid_mask: np.ndarray | None,
) -> list[dict]:
    repeats = list(enumerate(config.repeat_seeds()))
    pending = [
        (repeat_index, repeat_seed)
        for repeat_index, repeat_seed in repeats
        if _existing_repeat_record(
            output_dir, source.weak_type, repeat_index, repeat_seed, config, announce=False
        ) is None
    ]
    # Train/val pools are shared by every weak label of a repeat; compute once.
    pools = {
        repeat_seed: cached_master_split_masks(
            train_clean_label,
            replace(config, seed=repeat_seed, repeat_count=1, num_workers=1),
            valid_image_mask=train_image_valid_mask,
        )
        for _, repeat_seed in pending
    }
    pools = guard_sparse_label_pools(pools, source, pending, config)
    if config.num_workers > 1 and len(repeats) > 1:
        tasks = [
            (
                dataset_name,
                source,
                clean_label_path,
                test_label_path,
                train_image_path,
                test_image_path,
                output_dir,
                repeat_index,
                repeat_seed,
                config,
                train_image_valid_mask,
                test_image_valid_mask,
                pools.get(repeat_seed),
            )
            for repeat_index, repeat_seed in repeats
        ]
        max_workers = min(config.num_workers, len(tasks))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            records = list(executor.map(_run_houston2018_repeat_from_paths, tasks))
        return sorted(records, key=lambda record: record["repeat_index"])

    return [
        _run_houston2018_repeat_from_arrays(
            dataset_name,
            source,
            train_clean_label,
            test_label,
            clean_label_path,
            train_image_path,
            test_image_path,
            test_label_path,
            output_dir,
            repeat_index,
            repeat_seed,
            config,
            train_image_valid_mask,
            test_image_valid_mask,
            pools.get(repeat_seed),
        )
        for repeat_index, repeat_seed in repeats
    ]


def _run_houston2018_repeat_from_paths(args: tuple) -> dict:
    (
        dataset_name,
        source,
        clean_label_path,
        test_label_path,
        train_image_path,
        test_image_path,
        output_dir,
        repeat_index,
        repeat_seed,
        config,
        train_image_valid_mask,
        test_image_valid_mask,
        master_pools,
    ) = args
    existing = _existing_repeat_record(output_dir, source.weak_type, repeat_index, repeat_seed, config)
    if existing is not None:
        return existing
    train_clean_label = _read_tif_label(clean_label_path)
    test_label = _read_tif_label(test_label_path)
    return _run_houston2018_repeat_from_arrays(
        dataset_name,
        source,
        train_clean_label,
        test_label,
        clean_label_path,
        train_image_path,
        test_image_path,
        test_label_path,
        output_dir,
        repeat_index,
        repeat_seed,
        config,
        train_image_valid_mask,
        test_image_valid_mask,
        master_pools,
    )


def _run_houston2018_repeat_from_arrays(
    dataset_name: str,
    source: WeakLabelSource,
    train_clean_label,
    test_label,
    clean_label_path: Path,
    train_image_path: Path,
    test_image_path: Path,
    test_label_path: Path,
    output_dir: Path,
    repeat_index: int,
    repeat_seed: int,
    config: SplitConfig,
    train_image_valid_mask: np.ndarray | None,
    test_image_valid_mask: np.ndarray | None,
    master_pools: MasterPools | None = None,
) -> dict:
    repeat_config = replace(config, seed=repeat_seed, repeat_count=1, num_workers=1)
    current_output_dir = _repeat_output_dir(output_dir, repeat_index, repeat_seed, config.repeat_count)
    existing = _existing_repeat_record(output_dir, source.weak_type, repeat_index, repeat_seed, config)
    if existing is not None:
        return existing
    label_path = source.label_path(repeat_index, repeat_seed)
    train_label = source.read_label(repeat_index, repeat_seed)
    if train_label.shape != train_clean_label.shape:
        raise ValueError(
            f"{dataset_name} train label shape mismatch: {label_path} {train_label.shape} "
            f"vs clean {train_clean_label.shape}"
        )
    pixel, split_image_paths, split_label_paths = _make_houston2018_label_splits(
        train_label,
        train_clean_label,
        test_label,
        source.weak_type,
        label_path,
        clean_label_path,
        train_image_path,
        test_image_path,
        test_label_path,
        repeat_config,
        train_image_valid_mask,
        test_image_valid_mask,
        master_pools,
    )
    _save_split_npz(current_output_dir, pixel)
    _save_metadata(
        current_output_dir / SPLIT_METADATA_FILENAME,
        dataset_name,
        repeat_config,
        split_image_paths,
        split_label_paths,
        pixel,
        split_policy=_split_policy(dataset_name),
    )
    return {
        "repeat_index": repeat_index,
        "seed": repeat_seed,
        "metadata_path": str(current_output_dir / SPLIT_METADATA_FILENAME),
        "relative_dir": str(current_output_dir.relative_to(_repeat_root_dir(output_dir, config.repeat_count))),
        "skipped": False,
    }


def _split_policy(dataset_name: str) -> str:
    return f"{dataset_name.lower()}_shared_train_val_pools_fixed_official_test"


def _existing_repeat_record(
    output_dir: Path,
    label_group: str,
    repeat_index: int,
    repeat_seed: int,
    config: SplitConfig,
    *,
    announce: bool = True,
) -> dict | None:
    return _common_existing_repeat_record(
        output_dir,
        repeat_index,
        repeat_seed,
        config,
        include_unlabeled=_has_unlabeled_split(label_group),
        announce=announce,
    )

def make_houston2018_incomplete_split(
    weak_train_label: np.ndarray,
    clean_train_label: np.ndarray,
    eval_label: np.ndarray,
    config: SplitConfig,
    *,
    valid_image_mask: np.ndarray | None = None,
    test_valid_image_mask: np.ndarray | None = None,
    master_pools: MasterPools | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Stratify weak train pixels and keep the official fixed clean test split."""

    return make_master_pool_weak_clean_split(
        weak_train_label,
        clean_train_label,
        config,
        include_unlabeled=True,
        fixed_test_label=eval_label,
        valid_image_mask=valid_image_mask,
        test_valid_image_mask=test_valid_image_mask,
        master_pools=master_pools,
        guard_sparse_classes=True,
    )


def make_fixed_eval_pixel_split(
    train_label: np.ndarray,
    clean_train_label: np.ndarray,
    test_label: np.ndarray,
    config: SplitConfig,
    *,
    train_valid_image_mask: np.ndarray | None = None,
    test_valid_image_mask: np.ndarray | None = None,
    master_pools: MasterPools | None = None,
    include_unlabeled: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    return make_master_pool_weak_clean_split(
        train_label,
        clean_train_label,
        config,
        include_unlabeled=include_unlabeled,
        fixed_test_label=test_label,
        valid_image_mask=train_valid_image_mask,
        test_valid_image_mask=test_valid_image_mask,
        master_pools=master_pools,
    )
