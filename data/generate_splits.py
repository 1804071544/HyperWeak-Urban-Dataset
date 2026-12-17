"""Generate train/val/test split indexes from the generated weak labels.

Run after ``data/generate_weak_labels.py``. For every weak label and repeat it
writes pixel coordinates (``<split>.npz``) and ``split_metadata.json`` into the
repeat folder ``<weak label>_splits/repeat_<ii>_seed_<s>/`` (see the layout in
``data/config.py``); patches and blocks are cut from these coordinates at
training time. Weak labels are read from the same repeat folder, so each repeat
splits its own draw.

Train / val follow the rule of the 2026-10 data applied to the repeat's annotated
set A (``fixed_master_split_masks``): per class, A's pixels go at random 5 : 2 to
a train and a validation pool, every other valid non-test pixel by a coordinate
hash; a weak label's train / val labels are its labels on each pool (incomplete
and inexact labels keep one train and one validation pixel per class with two or
more labels), and incomplete labels add unlabeled_train = the rest of A. Test is
the official test raster (Houston2013, Houston2018) or the clean labels of the
repeat's test region (``annotation/<repeat>/split_region.tif``).

The implementation lives in ``data/split``. This module is the CLI entry point
and the import surface used by existing code.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.split import (  # noqa: E402
    DEFAULT_DATASETS,
    SplitConfig,
    create_houston2018_splits,
    make_clean_eval_split,
    make_incomplete_split,
    make_noisy_train_clean_eval_split,
)
from data.config import NON_OFFICIAL_SPLIT_POLICY, OFFICIAL_TEST_SPLITS, SPLIT_METADATA_FILENAME  # noqa: E402
from data.split.common import (  # noqa: E402
    WeakLabelSource,
    _existing_repeat_record as _common_existing_repeat_record,
    _primary_image_path,
    _read_tif_label,
    _read_tif_valid_pixel_mask,
    _reject_other_split_policy,
    _remove_generated_split_outputs,
    _repeat_output_dir,
    _repeat_root_dir,
    _save_repeat_manifest,
    _split_output_complete,
    _save_metadata,
    _save_split_npz,
    cached_master_split_masks,
    guard_sparse_label_pools,
    iter_weak_label_sources,
    read_repeat_annotation,
)
from data.split.annotation import TEST  # noqa: E402
from data.utils.path_config import get_dataset_root  # noqa: E402
from data.utils.progress import progress  # noqa: E402


def create_splits_for_dataset(
    dataset_name: str = "Washington_DC",
    *,
    dataset_root: str | Path | None = None,
    config: SplitConfig | None = None,
) -> None:
    config = (config or SplitConfig()).for_dataset(dataset_name)
    root = Path(dataset_root) if dataset_root is not None else get_dataset_root()
    dataset_dir = root / dataset_name
    image_path = _primary_image_path(dataset_dir)
    clean_label_path = dataset_dir / "clean_labels" / "labels.tif"

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Missing dataset directory: {dataset_dir}")
    if not image_path.exists():
        raise FileNotFoundError(f"Missing image file below: {dataset_dir / 'images'}")

    if dataset_name in OFFICIAL_TEST_SPLITS:
        test_image, test_labels = OFFICIAL_TEST_SPLITS[dataset_name]
        create_houston2018_splits(
            dataset_name,
            dataset_dir,
            image_path,
            clean_label_path,
            config,
            test_image_path=dataset_dir / test_image,
            test_label_path=dataset_dir / test_labels,
        )
        return
    if not clean_label_path.exists():
        raise FileNotFoundError(f"Missing clean label file: {clean_label_path}")

    clean_label = _read_tif_label(clean_label_path)
    sources = list(iter_weak_label_sources(dataset_dir, config.weak_types))
    if not sources:
        selected = ", ".join(config.weak_types)
        raise FileNotFoundError(
            f"No weak labels found below {dataset_dir} for type(s): {selected}"
        )
    image_valid_mask = None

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
        _reject_other_split_policy(existing_records, NON_OFFICIAL_SPLIT_POLICY, output_dir)
        if all(record is not None for record in existing_records):
            print(f"Skipping existing split outputs: {_repeat_root_dir(output_dir, config.repeat_count)}")
            _save_repeat_manifest(output_dir, config, existing_records)
            continue

        if image_valid_mask is None:
            image_valid_mask = _read_tif_valid_pixel_mask(image_path)

        repeat_records = _run_label_repeats(
            dataset_name,
            dataset_dir,
            source,
            clean_label,
            clean_label_path,
            image_path,
            config,
            image_valid_mask,
        )
        _save_repeat_manifest(output_dir, config, repeat_records)


def _repeat_split_inputs(
    dataset_dir: Path,
    repeat_index: int,
    repeat_seed: int,
    clean_label: np.ndarray,
    image_valid_mask: np.ndarray,
    bg_value: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(clean labels of A, clean test labels, valid mask of the train / val pools) of one repeat."""
    annotated, region = read_repeat_annotation(dataset_dir, repeat_index, repeat_seed)
    if region is None:
        raise FileNotFoundError(
            f"Missing split_region.tif for repeat {repeat_index} (seed {repeat_seed}) below "
            f"{dataset_dir}; rerun data/generate_weak_labels.py for this dataset."
        )
    if annotated.shape != clean_label.shape or region.shape != clean_label.shape:
        raise ValueError(f"Annotation shape mismatch below {dataset_dir} for repeat {repeat_index}.")
    test = region == TEST
    if np.any(annotated & test):
        raise ValueError(f"Annotated set overlaps the test region below {dataset_dir} (repeat {repeat_index}).")
    annotated_label = np.where(annotated, clean_label, bg_value)
    test_label = np.where(test, clean_label, bg_value)
    return annotated_label, test_label, image_valid_mask & ~test


def _make_label_splits(
    label,
    annotated_label,
    test_label,
    label_group: str,
    label_path: Path,
    clean_label_path: Path,
    image_path: Path,
    config: SplitConfig,
    pool_valid_mask: np.ndarray | None = None,
    image_valid_mask: np.ndarray | None = None,
    master_pools=None,
):
    split_image_paths = {
        "train": str(image_path),
        "val": str(image_path),
        "test": str(image_path),
    }
    split_label_paths = {
        "train": str(label_path),
        "val": str(label_path),
        "test": str(clean_label_path),
    }
    common = dict(
        valid_image_mask=pool_valid_mask,
        master_pools=master_pools,
        fixed_test_label=test_label,
        test_valid_image_mask=image_valid_mask,
    )
    if label_group == "incomplete_labels":
        split_image_paths["unlabeled_train"] = str(image_path)
        split_label_paths["unlabeled_train"] = str(label_path)
        pixel = make_incomplete_split(label, annotated_label, None, config, **common)
    elif label_group == "inexact_labels":
        pixel = make_clean_eval_split(label, annotated_label, config, **common)
    else:
        pixel = make_noisy_train_clean_eval_split(label, annotated_label, config, **common)
    return pixel, split_image_paths, split_label_paths, config


def _run_label_repeats(
    dataset_name: str,
    dataset_dir: Path,
    source: WeakLabelSource,
    clean_label,
    clean_label_path: Path,
    image_path: Path,
    config: SplitConfig,
    image_valid_mask: np.ndarray,
) -> list[dict]:
    output_dir = source.base_output_dir
    repeats = list(enumerate(config.repeat_seeds()))
    pending = [
        (repeat_index, repeat_seed)
        for repeat_index, repeat_seed in repeats
        if _existing_repeat_record(
            output_dir, source.weak_type, repeat_index, repeat_seed, config, announce=False
        ) is None
    ]
    inputs = {
        repeat_seed: _repeat_split_inputs(
            dataset_dir, repeat_index, repeat_seed, clean_label, image_valid_mask, config.bg_value
        )
        for repeat_index, repeat_seed in pending
    }
    # Master pools depend only on A and the repeat seed: compute them once here
    # (cached across weak labels) instead of once per weak label and repeat.
    pools = {
        repeat_seed: cached_master_split_masks(
            inputs[repeat_seed][0],
            replace(config, seed=repeat_seed, repeat_count=1, num_workers=1),
            valid_image_mask=inputs[repeat_seed][2],
        )
        for _, repeat_seed in pending
    }
    pools = guard_sparse_label_pools(pools, source, pending, config)
    if config.num_workers > 1 and len(pending) > 1:
        tasks = [
            (
                dataset_name,
                dataset_dir,
                source,
                clean_label_path,
                image_path,
                repeat_index,
                repeat_seed,
                config,
                image_valid_mask,
                pools.get(repeat_seed),
            )
            for repeat_index, repeat_seed in repeats
        ]
        max_workers = min(config.num_workers, len(tasks))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            records = list(executor.map(_run_label_repeat_from_paths, tasks))
        return sorted(records, key=lambda record: record["repeat_index"])

    return [
        _run_label_repeat_from_arrays(
            dataset_name,
            source,
            inputs.get(repeat_seed),
            clean_label_path,
            image_path,
            repeat_index,
            repeat_seed,
            config,
            image_valid_mask,
            pools.get(repeat_seed),
        )
        for repeat_index, repeat_seed in repeats
    ]


def _run_label_repeat_from_paths(args: tuple) -> dict:
    (
        dataset_name,
        dataset_dir,
        source,
        clean_label_path,
        image_path,
        repeat_index,
        repeat_seed,
        config,
        image_valid_mask,
        master_pools,
    ) = args
    existing = _existing_repeat_record(
        source.base_output_dir, source.weak_type, repeat_index, repeat_seed, config
    )
    if existing is not None:
        return existing
    inputs = _repeat_split_inputs(
        dataset_dir, repeat_index, repeat_seed, _read_tif_label(clean_label_path), image_valid_mask, config.bg_value
    )
    return _run_label_repeat_from_arrays(
        dataset_name,
        source,
        inputs,
        clean_label_path,
        image_path,
        repeat_index,
        repeat_seed,
        config,
        image_valid_mask,
        master_pools,
    )


def _run_label_repeat_from_arrays(
    dataset_name: str,
    source: WeakLabelSource,
    inputs,
    clean_label_path: Path,
    image_path: Path,
    repeat_index: int,
    repeat_seed: int,
    config: SplitConfig,
    image_valid_mask: np.ndarray | None,
    master_pools=None,
) -> dict:
    output_dir = source.base_output_dir
    repeat_config = replace(config, seed=repeat_seed, repeat_count=1, num_workers=1)
    current_output_dir = _repeat_output_dir(output_dir, repeat_index, repeat_seed, config.repeat_count)
    existing = _existing_repeat_record(output_dir, source.weak_type, repeat_index, repeat_seed, config)
    if existing is not None:
        return existing
    annotated_label, test_label, pool_valid_mask = inputs
    label_path = source.label_path(repeat_index, repeat_seed)
    label = source.read_label(repeat_index, repeat_seed)
    if label.shape != annotated_label.shape:
        raise ValueError(f"Label shape mismatch: {label_path} {label.shape} vs clean {annotated_label.shape}")
    leaked = int(np.count_nonzero((label != repeat_config.bg_value) & (test_label != repeat_config.bg_value)))
    if leaked:
        raise ValueError(f"Weak label {label_path} has {leaked} non-background pixel(s) on test pixels.")
    pixel, split_image_paths, split_label_paths, effective_config = _make_label_splits(
        label,
        annotated_label,
        test_label,
        source.weak_type,
        label_path,
        clean_label_path,
        image_path,
        repeat_config,
        pool_valid_mask,
        image_valid_mask,
        master_pools,
    )
    _save_split_npz(current_output_dir, pixel)
    _save_metadata(
        current_output_dir / SPLIT_METADATA_FILENAME,
        dataset_name,
        effective_config,
        split_image_paths,
        split_label_paths,
        pixel,
        split_policy=NON_OFFICIAL_SPLIT_POLICY,
    )
    return {
        "repeat_index": repeat_index,
        "seed": repeat_seed,
        "metadata_path": str(current_output_dir / SPLIT_METADATA_FILENAME),
        "relative_dir": str(current_output_dir.relative_to(_repeat_root_dir(output_dir, config.repeat_count))),
        "skipped": False,
    }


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
        include_unlabeled=label_group == "incomplete_labels",
        announce=announce,
    )

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create canonical pixel split indexes from weak labels.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Dataset name(s) to process. Use default to process all configured datasets.",
    )
    parser.add_argument("--root", default=None)
    SplitConfig.add_cli_args(parser)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = SplitConfig.from_args(args)
    datasets = DEFAULT_DATASETS if args.dataset == ["all"] else tuple(args.dataset)
    for dataset in datasets:
        print(f"\n========== Creating splits for {dataset} ==========")
        create_splits_for_dataset(dataset, dataset_root=args.root, config=cfg)


if __name__ == "__main__":
    main()
