from __future__ import annotations

import numpy as np

from .common import MasterPools, make_master_pool_weak_clean_split
from data.config import SplitConfig


def make_incomplete_split(
    weak_label: np.ndarray,
    clean_label: np.ndarray,
    incomplete_50_label: np.ndarray | None,
    config: SplitConfig,
    *,
    valid_image_mask: np.ndarray | None = None,
    master_pools: MasterPools | None = None,
    fixed_test_label: np.ndarray | None = None,
    test_valid_image_mask: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Split nested incomplete labels with the shared master pools.

    ``unlabeled_train`` holds every pixel of A without a weak label (see
    ``make_master_pool_weak_clean_split``), never a test coordinate, so train,
    val and unlabeled_train partition A at every rate. Every class with at
    least two weak pixels keeps one in train and one in validation.
    """

    return make_master_pool_weak_clean_split(
        weak_label,
        clean_label,
        config,
        include_unlabeled=True,
        valid_image_mask=valid_image_mask,
        master_pools=master_pools,
        fixed_test_label=fixed_test_label,
        test_valid_image_mask=test_valid_image_mask,
        guard_sparse_classes=True,
    )
