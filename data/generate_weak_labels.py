"""
Generate the Hyper_Weak datasets: load each raw dataset, write its image and
clean labels, draw every repeat's dev/test split and annotated set A, and make
the incomplete, inaccurate and inexact weak labels from the clean labels of A.

Run this first; ``data/generate_splits.py`` then builds train/val/test splits from the
generated labels. Generation parameters are in ``data/config.py``.

The output root is ``data.dataset_root`` (``get_dataset_root()``, or
``--dataset-root``) and contains one folder per dataset:

    <dataset_root>/
        <dataset>/images
        <dataset>/clean_labels                         (+ Test_Labels.tif: official test split)
        <dataset>/annotation/<repeat>/
            annotated_set.tif                          A (1), the reference of every weak label
            split_region.tif                           non-official: 1 dev, 2 test, 3 dropped test px
        <dataset>/incomplete_labels/<name>_splits/<repeat>/<name>.tif
            incomplete_labels_<rate>percent            nested class-proportional subsets of A
        <dataset>/inaccurate_labels/<name>_splits/<repeat>/<name>.tif
            symmetric_noise_labels                     40% of A flipped (2026-10 random stream)
            asymmetric_noise_labels                    40% of A flipped to the nearest other-class centroid
            boundary_noise_labels                      A part boundaries moved out / in, 40% of A changed
            inaccurate_labels (+ noise_type_mask)      mixed: boundary noise, then 40% of its labels flipped
        <dataset>/inexact_labels/<name>_splits/<repeat>/<name>.tif
            point_labels                               one point per A region >= 9 px, >= 2 per class
            scribble_labels                            one jittered stroke per A region >= 9 px, >= 2 px per class

A (scheme of 2026-12-16, see data/split/annotation.py): Houston2013 / Houston2018
use the official training labels; the other datasets a geodesic subset of a
class-wise block dev split. Every repeat is drawn from its own seed
(``SplitConfig().repeat_seeds()``) through ``data.config.stream_seed``; on
Houston2013 and Houston2018 the incomplete, symmetric and asymmetric rasters equal
those of the preceding generation (Oct. / Nov. 2026). Writing a repeat's rasters clears that repeat's split indexes;
rerun ``data/generate_splits.py`` afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("SKIMAGE_DATADIR", str(Path(tempfile.gettempdir()) / "skimage_data"))

from data.weak_label_gen.Inaccurate import generate_inaccurate_labels
from data.weak_label_gen.Incomplete import generate_nested_incomplete_labels
from data.weak_label_gen.Inexact import point_labels_from_annotated, scribble_labels_from_annotated
from data.sub_dataset.AeroRIT import load_aerorit_data
from data.sub_dataset.Chikusei import load_chikusei_data
from data.sub_dataset.Houston2013 import load_houston2013_data
from data.sub_dataset.Houston2018 import load_houston2018_data
from data.sub_dataset.Pavia_Centre import load_pavia_centre_data
from data.sub_dataset.Pavia_University import load_pavia_university_data
from data.sub_dataset.Washington_DC import load_washington_dc_data
from data.config import (
    ANNOTATED_FRACTION,
    ANNOTATED_MAX_PART_AREA,
    ANNOTATED_MIN_PARTS,
    ANNOTATED_SET_STEM,
    ANNOTATION_DIR,
    DEFAULT_ANNOTATED_FRACTION,
    DEFAULT_ANNOTATED_MIN_PARTS,
    DEFAULT_DATASETS,
    DEFAULT_INACCURATE_CONFIG,
    DEFAULT_INCOMPLETE_CONFIG,
    DEFAULT_INEXACT_CONFIG,
    DEFAULT_SPLIT_BLOCK,
    OFFICIAL_TEST_SPLITS,
    SOURCE_PIXEL_BLOCK,
    SPLIT_BLOCK,
    SPLIT_BUFFER,
    SPLIT_MIN_UNITS,
    SPLIT_REGION_STEM,
    SUPERVISION_DIRS,
    SplitConfig,
    repeat_dir_name,
    splits_dir,
    stream_seed,
)
from data.split.annotation import DEV, DROPPED, TEST, annotation_masks, object_centres
from data.split.common import (
    _primary_image_path,
    _read_tif_valid_pixel_mask,
    clear_split_outputs,
    mask_sha256,
)
from data.utils.format_saver import (
    save_dataset_base,
    save_test_labels,
    save_weak_label_arrays,
    save_weak_metadata,
)
from data.utils.path_config import get_dataset_root, set_data_roots

ANNOTATION_SCHEME = "annotated_set_2026-12-16"


DatasetLoader = Callable[[], dict[str, Any]]


DATASET_LOADERS: dict[str, DatasetLoader] = {
    "AeroRIT": load_aerorit_data,
    "Chikusei": load_chikusei_data,
    "Houston2013": load_houston2013_data,
    "Houston2018": load_houston2018_data,
    "Pavia_Centre": load_pavia_centre_data,
    "Pavia_University": load_pavia_university_data,
    "Washington_DC": load_washington_dc_data,
}
if set(DATASET_LOADERS) != set(DEFAULT_DATASETS):
    raise RuntimeError("DATASET_LOADERS must list the datasets in data/config.py DEFAULT_DATASETS.")


def process_datasets(
    dataset_names: list[str] | tuple[str, ...],
    *,
    incomplete_config: dict[str, Any] | None = None,
    inaccurate_config: dict[str, Any] | None = None,
    inexact_config: dict[str, Any] | None = None,
    weak_types: tuple[str, ...] = SUPERVISION_DIRS,
    split_config: SplitConfig | None = None,
) -> None:
    """Generate the annotation and weak labels of the selected datasets below ``<dataset_root>/<dataset>``."""
    incomplete_params = {**DEFAULT_INCOMPLETE_CONFIG, **(incomplete_config or {})}
    inaccurate_params = {**DEFAULT_INACCURATE_CONFIG, **(inaccurate_config or {})}
    inexact_params = {**DEFAULT_INEXACT_CONFIG, **(inexact_config or {})}
    split_config = split_config or SplitConfig()

    for dataset_name in dataset_names:
        loader = DATASET_LOADERS.get(dataset_name)
        if loader is None:
            available = ", ".join(DATASET_LOADERS)
            raise KeyError(f"Unknown dataset '{dataset_name}'. Available: {available}")

        print(f"\n========== Processing {dataset_name} ==========")
        dataset = loader()
        images = _extract_images(dataset)
        clean_labels = np.asarray(dataset["labels"])
        primary_image = _select_primary_image(dataset_name, images)
        dataset_dir = _dataset_output_dir(dataset_name)
        save_dataset_base(dataset_dir, dataset, clean_labels)
        test_labels = dataset.get("test_labels")
        if test_labels is not None:
            # Official clean test split (Houston2013, Houston2018).
            save_test_labels(dataset_dir, dataset, np.asarray(test_labels))
        generate_dataset_labels(
            dataset_name,
            dataset,
            primary_image,
            clean_labels,
            None if test_labels is None else np.asarray(test_labels),
            _valid_pixel_mask(dataset_dir, primary_image, clean_labels.shape),
            weak_types=weak_types,
            incomplete_params=incomplete_params,
            inaccurate_params=inaccurate_params,
            inexact_params=inexact_params,
            split_config=split_config,
        )
        print(f"Finished {dataset_name}.")


def generate_dataset_labels(
    dataset_name: str,
    dataset: dict[str, Any],
    image: np.ndarray,
    clean_labels: np.ndarray,
    test_labels: np.ndarray | None,
    valid_mask: np.ndarray,
    *,
    weak_types: tuple[str, ...] = SUPERVISION_DIRS,
    incomplete_params: dict[str, Any] | None = None,
    inaccurate_params: dict[str, Any] | None = None,
    inexact_params: dict[str, Any] | None = None,
    split_config: SplitConfig | None = None,
) -> list[dict[str, Any]]:
    """Draw every repeat's split and A, then its weak labels; write rasters and metadata.

    ``test_labels`` (official test raster) masks the weak labels only when it lies on the
    training image (Houston2013); non-official test pixels come from the repeat's split.
    Returns one statistics record per repeat.
    """
    incomplete_params = {**DEFAULT_INCOMPLETE_CONFIG, **(incomplete_params or {})}
    inaccurate_params = {**DEFAULT_INACCURATE_CONFIG, **(inaccurate_params or {})}
    inexact_params = {**DEFAULT_INEXACT_CONFIG, **(inexact_params or {})}
    split_config = split_config or SplitConfig()
    bg_value = int(split_config.bg_value)
    dataset_dir = _dataset_output_dir(dataset_name)
    labels = np.where(valid_mask, clean_labels, bg_value)
    official_test = None
    if test_labels is not None and test_labels.shape == labels.shape:
        official_test = test_labels != bg_value
    dev_ratio = float(split_config.train_ratio) + float(split_config.val_ratio)
    centres = None if dataset_name in OFFICIAL_TEST_SPLITS else object_centres(labels, bg_value=bg_value)
    pixel_block = SOURCE_PIXEL_BLOCK.get(dataset_name, 1)
    repeats = _repeat_seeds(split_config)
    records = []
    for repeat_index, seed in repeats:
        print(f"[Annotation] {dataset_name} repeat {repeat_index} (seed {seed}).")
        region, annotated = annotation_masks(dataset_name, labels, valid_mask, seed, dev_ratio, centres=centres,
                                             bg_value=bg_value)
        if region is not None:
            test_mask = region == TEST
        elif official_test is not None:
            test_mask = official_test
        else:
            test_mask = np.zeros(labels.shape, bool)
        record = _save_annotation(dataset_dir, dataset, repeat_index, seed, labels, region, annotated)
        annotated_labels = np.where(annotated, labels, bg_value)
        if "incomplete_labels" in weak_types:
            nested = generate_nested_incomplete_labels(
                annotated_labels,
                incomplete_params["sampling_rates"],
                bg_value=bg_value,
                seed=stream_seed(seed, "incomplete_labels"),
                show_progress=incomplete_params.get("show_progress", True),
                min_per_class=incomplete_params.get("min_per_class", 2),
                sampling_mask=annotated,
                pixel_block=pixel_block,
            )
            weak = {
                f"incomplete_labels_{_format_percent_name(rate)}": nested[float(rate)]
                for rate in incomplete_params["sampling_rates"]
            }
            _save_repeat_labels(dataset_dir / "incomplete_labels", dataset, weak, repeat_index, seed)
        if "inaccurate_labels" in weak_types:
            maps, noise_stats = generate_inaccurate_labels(
                image,
                labels,
                annotated,
                class_noise_seed=stream_seed(seed, "inaccurate_labels"),
                boundary_seed=stream_seed(seed, "boundary_noise"),
                test_mask=test_mask,
                valid_mask=valid_mask,
                noise_ratio=inaccurate_params["noise_ratio"],
                boundary_move=inaccurate_params["boundary_move"],
                smooth_sigma=inaccurate_params["smooth_sigma"],
                bg_value=bg_value,
                asym_chunk_size=inaccurate_params.get("asym_chunk_size", 200000),
                n_jobs=inaccurate_params.get("n_jobs", 1),
                show_progress=inaccurate_params.get("show_progress", True),
            )
            # The noise-type mask describes the mixed map, so it sits next to it.
            extra = {"inaccurate_labels": {"noise_type_mask": maps.pop("noise_type_mask")}}
            _save_repeat_labels(dataset_dir / "inaccurate_labels", dataset, maps, repeat_index, seed, extra=extra)
            record["inaccurate"] = noise_stats
        if "inexact_labels" in weak_types:
            min_points = inexact_params.get("min_points_per_class", 2)
            min_area = inexact_params.get("min_region_area", 9)
            weak = {
                "point_labels": point_labels_from_annotated(
                    labels, annotated, min_region_area=min_area, min_points_per_class=min_points, bg_value=bg_value
                ),
                "scribble_labels": scribble_labels_from_annotated(
                    labels,
                    annotated,
                    stream_seed(seed, "inexact_labels"),
                    min_region_area=min_area,
                    end_jitter=inexact_params.get("scribble_end_jitter", 0.5),
                    min_points_per_class=min_points,
                    test_mask=test_mask,
                    valid_mask=valid_mask,
                    bg_value=bg_value,
                ),
            }
            _save_repeat_labels(dataset_dir / "inexact_labels", dataset, weak, repeat_index, seed)
        records.append(record)

    annotation_record = _annotation_record(dataset_name, split_config, records)
    _save_json(dataset_dir / ANNOTATION_DIR / "annotation_metadata.json", annotation_record)
    for weak_type, params, label in (
        ("incomplete_labels", incomplete_params, "Incomplete"),
        ("inaccurate_labels", inaccurate_params, "Inaccurate"),
        ("inexact_labels", inexact_params, "Inexact"),
    ):
        if weak_type in weak_types:
            record = _seed_record(params, repeats, weak_type)
            record["pixel_block"] = pixel_block
            record["annotation"] = {key: annotation_record[key] for key in ("scheme", "parameters")}
            save_weak_metadata(dataset_dir / weak_type, dataset, label, record)
    return records


def _valid_pixel_mask(dataset_dir: Path, image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Pixels with data: every band unmasked and finite, at least one band non-zero."""
    image_dir = dataset_dir / "images"
    if image_dir.is_dir() and any(image_dir.glob("*.tif")):
        valid = _read_tif_valid_pixel_mask(_primary_image_path(dataset_dir))
    else:
        img = np.asarray(image)
        valid = np.all(np.isfinite(img), axis=2) & np.any(img != 0, axis=2)
    if valid.shape != tuple(shape):
        raise ValueError(f"Valid-pixel mask shape {valid.shape} does not match the labels {shape}.")
    return valid


def _save_annotation(
    dataset_dir: Path,
    dataset: dict[str, Any],
    repeat_index: int,
    seed: int,
    labels: np.ndarray,
    region: np.ndarray | None,
    annotated: np.ndarray,
) -> dict[str, Any]:
    """Write ``annotation/<repeat>/annotated_set.tif`` (and ``split_region.tif``); return the repeat's record."""
    repeat = repeat_dir_name(repeat_index, seed)
    arrays = {f"{repeat}/{ANNOTATED_SET_STEM}": annotated.astype(np.uint8)}
    if region is not None:
        arrays[f"{repeat}/{SPLIT_REGION_STEM}"] = region.astype(np.uint8)
    save_weak_label_arrays(dataset_dir / ANNOTATION_DIR, dataset, arrays)
    labelled = labels != 0
    record = {
        "repeat_index": int(repeat_index),
        "seed": int(seed),
        "annotated_px": int(annotated.sum()),
        "annotated_sha256": mask_sha256(annotated),
        "annotated_by_class": {str(int(c)): int(n) for c, n in zip(*np.unique(labels[annotated], return_counts=True))},
    }
    if region is not None:
        record.update(
            dev_px=int(np.sum(labelled & (region == DEV))),
            test_px=int(np.sum(labelled & (region == TEST))),
            dropped_px=int(np.sum(labelled & (region == DROPPED))),
            region_sha256=mask_sha256(region),
        )
    return record


def _annotation_record(dataset_name: str, split_config: SplitConfig, repeats: list[dict[str, Any]]) -> dict[str, Any]:
    official = dataset_name in OFFICIAL_TEST_SPLITS
    if official:
        parameters: dict[str, Any] = {"annotated_set": "official training labels"}
    else:
        parameters = {
            "dev_ratio": float(split_config.train_ratio + split_config.val_ratio),
            "split_block": SPLIT_BLOCK.get(dataset_name, DEFAULT_SPLIT_BLOCK),
            "split_min_units": SPLIT_MIN_UNITS,
            "split_buffer_chessboard": SPLIT_BUFFER,
            "annotated_fraction": ANNOTATED_FRACTION.get(dataset_name, DEFAULT_ANNOTATED_FRACTION),
            "annotated_min_parts": ANNOTATED_MIN_PARTS.get(dataset_name, DEFAULT_ANNOTATED_MIN_PARTS),
            "annotated_max_part_area": ANNOTATED_MAX_PART_AREA,
        }
    return {
        "dataset": dataset_name,
        "scheme": ANNOTATION_SCHEME,
        "parameters": parameters,
        "base_seed": int(split_config.seed),
        "repeat_count": int(split_config.repeat_count),
        "repeats": repeats,
    }


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


def _repeat_seeds(split_config: SplitConfig | None = None) -> list[tuple[int, int]]:
    """(repeat index, seed) pairs; the same seeds name the split repeat folders."""
    return list(enumerate((split_config or SplitConfig()).repeat_seeds()))


def _label_seed(repeat_seed: int, weak_type: str) -> int:
    """Seed of a repeat's weak-label draw (``data.config.stream_seed``; kept for the docs scripts)."""
    return stream_seed(repeat_seed, weak_type)


def _seed_record(params: dict[str, Any], repeats: list[tuple[int, int]], weak_type: str) -> dict[str, Any]:
    record = {**params, "repeat_seeds": [seed for _, seed in repeats]}
    streams = {"incomplete_labels": ("incomplete_labels",), "inaccurate_labels": ("inaccurate_labels", "boundary_noise"),
               "inexact_labels": ("inexact_labels",)}[weak_type]
    record["label_seeds"] = [stream_seed(seed, streams[0]) for _, seed in repeats]
    if len(streams) > 1:
        record["boundary_seeds"] = [stream_seed(seed, streams[1]) for _, seed in repeats]
    return record


def _save_repeat_labels(
    weak_dir: Path,
    dataset: dict[str, Any],
    weak_labels: dict[str, np.ndarray],
    repeat_index: int,
    seed: int,
    *,
    extra: dict[str, dict[str, np.ndarray]] | None = None,
) -> None:
    """Write each raster to ``<name>_splits/<repeat>/<name>.tif``.

    ``extra`` adds rasters next to a weak label (e.g. the noise-type mask). The
    repeat's old split indexes no longer match its new labels and are removed.
    """
    arrays: dict[str, np.ndarray] = {}
    for name, array in weak_labels.items():
        repeat_dir = splits_dir(weak_dir, name) / repeat_dir_name(repeat_index, seed)
        clear_split_outputs(repeat_dir)
        relative = repeat_dir.relative_to(weak_dir)
        arrays[(relative / name).as_posix()] = array
        for extra_name, extra_array in (extra or {}).get(name, {}).items():
            arrays[(relative / extra_name).as_posix()] = extra_array
    save_weak_label_arrays(weak_dir, dataset, arrays)


def _extract_images(dataset: dict[str, Any]) -> dict[str, np.ndarray]:
    if "image" in dataset:
        return {"image": np.asarray(dataset["image"])}

    images = {}
    for key in ("reflectance", "radiance"):
        if key in dataset:
            images[key] = np.asarray(dataset[key])

    if not images:
        raise KeyError("Dataset loader must return 'image' or at least one image cube.")
    return images


def _select_primary_image(dataset_name: str, images: dict[str, np.ndarray]) -> np.ndarray:
    if "image" in images:
        return images["image"]
    if "reflectance" in images:
        return images["reflectance"]
    return next(iter(images.values()))


def _dataset_output_dir(dataset_name: str) -> Path:
    return get_dataset_root() / dataset_name


def _format_percent_name(rate: float) -> str:
    percent = float(rate) * 100.0
    if percent.is_integer():
        return f"{int(percent)}percent"
    return f"{percent:g}percent".replace(".", "p")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate weak labels for Hyper_Weak datasets.")
    parser.add_argument("--dataset", nargs="+", default=list(DATASET_LOADERS), choices=list(DATASET_LOADERS),
                        help="Datasets to process (default: all).")
    parser.add_argument("--dataset-root", default=None,
                        help="Output dataset root (default: data.dataset_root in configs/paths.yaml).")
    parser.add_argument("--raw-root", default=None,
                        help="Folder holding one raw folder per dataset (default: <dataset root>/Raw_Data).")
    parser.add_argument("--weak-type", dest="weak_types", nargs="+", default=list(SUPERVISION_DIRS),
                        choices=list(SUPERVISION_DIRS), help="Weak label types to generate (default: all).")
    SplitConfig.add_split_param_cli_args(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    set_data_roots(dataset_root=args.dataset_root, raw_data_root=args.raw_root)
    split_cfg = SplitConfig(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        bg_value=args.bg_value,
        seed=args.seed,
        repeat_count=args.repeat_count,
    )
    process_datasets(tuple(args.dataset), weak_types=tuple(args.weak_types), split_config=split_cfg)
