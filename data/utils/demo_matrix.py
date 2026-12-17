"""Shared demo matrices for weak-supervision generators."""

from __future__ import annotations

import numpy as np


def build_demo_label_matrix(size: int = 256) -> np.ndarray:
    labels = np.zeros((size, size), dtype=np.uint8)

    labels[35:85, 45:180] = 1
    labels[85:165, 45:85] = 1
    labels[85:165, 140:180] = 1

    for row in range(105, 215):
        col = row - 35
        labels[row:row + 3, max(0, col - 16):min(size, col + 16)] = 2

    labels[170:230, 45:120] = 3
    labels[150:205, 155:220] = 4

    return labels


def build_demo_hsi_cube(labels: np.ndarray, channels: int = 8, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hsi = rng.normal(0, 0.03, size=(*labels.shape, channels)).astype(np.float32)
    signatures = {
        1: np.array([0.9, 0.2, 0.2, 0.1, 0.1, 0.0, 0.0, 0.1]),
        2: np.array([0.1, 0.8, 0.2, 0.2, 0.0, 0.1, 0.1, 0.0]),
        3: np.array([0.2, 0.2, 0.9, 0.1, 0.1, 0.2, 0.0, 0.0]),
        4: np.array([0.3, 0.3, 0.1, 0.8, 0.2, 0.1, 0.1, 0.2]),
    }
    for cls, signature in signatures.items():
        hsi[labels == cls] += signature[:channels]
    return hsi
