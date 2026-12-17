"""Generate the HyperWeak-Urban datasets in one go: weak labels, then train/val/test splits.

    python process_all.py --dataset-root <output root> --raw-root <folder with one raw folder per dataset>
    python process_all.py --dataset-root <output root> --raw-root <raw> --datasets Pavia_University Washington_DC

Equivalent to ``python -m data.generate_weak_labels`` followed by ``python -m data.generate_splits``
(both can be run on their own). Parameters of the scheme are in ``data/config.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.config import DEFAULT_DATASETS, SUPERVISION_DIRS, SplitConfig  # noqa: E402
from data.generate_splits import create_splits_for_dataset  # noqa: E402
from data.generate_weak_labels import process_datasets  # noqa: E402
from data.utils.path_config import get_dataset_root, set_data_roots  # noqa: E402


def main() -> None:
    defaults = SplitConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", "--dataset", nargs="+", default=list(DEFAULT_DATASETS),
                        choices=list(DEFAULT_DATASETS), help="Datasets to process (default: all).")
    parser.add_argument("--dataset-root", default=None,
                        help="Output root (default: data.dataset_root in configs/paths.yaml).")
    parser.add_argument("--raw-root", default=None,
                        help="Folder holding one raw folder per dataset (default: <dataset root>/Raw_Data).")
    parser.add_argument("--weak-type", dest="weak_types", nargs="+", default=list(SUPERVISION_DIRS),
                        choices=list(SUPERVISION_DIRS), help="Weak label types (default: all).")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Base seed of the repeat seeds.")
    parser.add_argument("--repeat-count", type=int, default=defaults.repeat_count)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers, help="Processes for the splits.")
    parser.add_argument("--skip-splits", action="store_true", help="Only generate the weak labels.")
    args = parser.parse_args()

    set_data_roots(dataset_root=args.dataset_root, raw_data_root=args.raw_root)
    config = SplitConfig(seed=args.seed, repeat_count=args.repeat_count, num_workers=args.num_workers,
                         weak_types=tuple(args.weak_types))
    process_datasets(tuple(args.datasets), weak_types=tuple(args.weak_types), split_config=config)
    if not args.skip_splits:
        for dataset in args.datasets:
            print(f"\n========== Creating splits for {dataset} ==========")
            create_splits_for_dataset(dataset, dataset_root=get_dataset_root(), config=config)


if __name__ == "__main__":
    main()
