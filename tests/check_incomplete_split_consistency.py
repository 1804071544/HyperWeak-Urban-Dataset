"""Check consistency of generated incomplete-label split NPZ files.

This is a dataset-output checker, not a unit test. Run it after generating
splits to verify that incomplete-label splits keep the expected nested train
coordinates and shared validation/test coordinates within each repeat.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.config import split_index_path  # noqa: E402
from data.utils.path_config import get_dataset_root  # noqa: E402


INCOMPLETE_RATES = ("1percent", "2percent", "5percent", "10percent", "20percent", "50percent", "100percent")


def check_incomplete_split_consistency(
    dataset_name: str,
    *,
    dataset_root: str | Path | None = None,
) -> None:
    root = Path(dataset_root) if dataset_root is not None else get_dataset_root()
    incomplete_dir = root / dataset_name / "incomplete_labels"
    if not incomplete_dir.exists():
        raise FileNotFoundError(f"Missing incomplete label directory: {incomplete_dir}")

    split_dirs = {
        rate: incomplete_dir / f"incomplete_labels_{rate}_splits"
        for rate in INCOMPLETE_RATES
    }
    for rate, split_dir in split_dirs.items():
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split directory for {rate}: {split_dir}")

    repeat_names = _common_repeat_names(split_dirs)
    if not repeat_names:
        raise FileNotFoundError(f"No common repeat directories found below: {incomplete_dir}")

    failures: list[str] = []
    for repeat_name in repeat_names:
        train_coords = {
            rate: _load_coords(split_index_path(split_dirs[rate] / repeat_name, "train"))
            for rate in INCOMPLETE_RATES
        }
        val_coords = {
            rate: _load_coords(split_index_path(split_dirs[rate] / repeat_name, "val"))
            for rate in INCOMPLETE_RATES
        }
        test_coords = {
            rate: _load_coords(split_index_path(split_dirs[rate] / repeat_name, "test"))
            for rate in INCOMPLETE_RATES
        }

        train_sets = {rate: _coord_set(coords) for rate, coords in train_coords.items()}
        val_sets = {rate: _coord_set(coords) for rate, coords in val_coords.items()}
        for lower, higher in zip(INCOMPLETE_RATES, INCOMPLETE_RATES[1:]):
            for split_name, sets in (("train", train_sets), ("val", val_sets)):
                missing = sets[lower] - sets[higher]
                if missing:
                    failures.append(
                        f"{repeat_name}: {split_name} {lower} is not subset of {higher}; "
                        f"{len(missing)} coordinate(s) missing"
                    )

        reference_test = _coord_set(test_coords[INCOMPLETE_RATES[0]])
        for rate in INCOMPLETE_RATES[1:]:
            test_set = _coord_set(test_coords[rate])
            if test_set != reference_test:
                failures.append(
                    f"{repeat_name}: test coords differ between {INCOMPLETE_RATES[0]} and {rate}; "
                    f"left_only={len(reference_test - test_set)}, right_only={len(test_set - reference_test)}"
                )

        print(
            f"{dataset_name} {repeat_name}: "
            f"train counts={{{', '.join(f'{rate}: {len(train_sets[rate])}' for rate in INCOMPLETE_RATES)}}}, "
            f"val counts={{{', '.join(f'{rate}: {len(val_sets[rate])}' for rate in INCOMPLETE_RATES)}}}, "
            f"test={len(reference_test)}"
        )

    if failures:
        raise AssertionError("\n".join(failures))
    print(f"Checked {len(repeat_names)} repeat(s): OK")


def check_all_incomplete_split_consistency(
    *,
    dataset_root: str | Path | None = None,
    dataset_names: list[str] | tuple[str, ...] | None = None,
) -> None:
    root = Path(dataset_root) if dataset_root is not None else get_dataset_root()
    if dataset_names is None:
        dataset_names = [
            path.name
            for path in sorted(root.iterdir())
            if path.is_dir() and (path / "incomplete_labels").exists()
        ]
    if not dataset_names:
        raise FileNotFoundError(f"No dataset directories with incomplete_labels found below: {root}")

    failures: list[str] = []
    for dataset_name in dataset_names:
        try:
            check_incomplete_split_consistency(
                dataset_name,
                dataset_root=root,
            )
        except Exception as exc:
            failures.append(f"{dataset_name}: {exc}")

    if failures:
        raise AssertionError("\n\n".join(failures))
    print(f"All datasets checked: {len(dataset_names)}")


def _common_repeat_names(split_dirs: dict[str, Path]) -> list[str]:
    repeat_sets = [
        {path.name for path in split_dir.iterdir() if path.is_dir() and path.name.startswith("repeat_")}
        for split_dir in split_dirs.values()
    ]
    return sorted(set.intersection(*repeat_sets))


def _load_coords(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    with np.load(path) as data:
        if "coords" not in data:
            raise KeyError(f"Missing key 'coords' in {path}; available={list(data.keys())}")
        return np.asarray(data["coords"], dtype=np.int64).reshape(-1, 2)


def _coord_set(coords: np.ndarray) -> set[tuple[int, int]]:
    return set(map(tuple, coords.tolist()))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check generated incomplete split consistency.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=None,
        help="Optional dataset name(s) to check. Defaults to all datasets below the configured root.",
    )
    parser.add_argument("--root", default=None, help="Dataset root. Defaults to configs/paths.yaml.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    check_all_incomplete_split_consistency(
        dataset_root=args.root,
        dataset_names=args.dataset,
    )


if __name__ == "__main__":
    main()
