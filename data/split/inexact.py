from __future__ import annotations

import numpy as np

from .common import MasterPools, make_master_pool_weak_clean_split
from data.config import SplitConfig


def make_clean_eval_split(
    weak_label: np.ndarray,
    clean_label: np.ndarray,
    config: SplitConfig,
    *,
    valid_image_mask: np.ndarray | None = None,
    master_pools: MasterPools | None = None,
    fixed_test_label: np.ndarray | None = None,
    test_valid_image_mask: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Intersect sparse weak labels with shared master train/val pools.

    Every class with at least two weak pixels keeps one in train and one in
    validation (see ``guard_sparse_class_pools``).
    """

    return make_master_pool_weak_clean_split(
        weak_label,
        clean_label,
        config,
        valid_image_mask=valid_image_mask,
        master_pools=master_pools,
        fixed_test_label=fixed_test_label,
        test_valid_image_mask=test_valid_image_mask,
        guard_sparse_classes=True,
    )
