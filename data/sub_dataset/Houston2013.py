"""
Loader for the Houston 2013 hyperspectral dataset with the official GRSS DFC 2013
train/test split, in MATLAB ``.mat`` format.
"""

from __future__ import annotations

import numpy as np

from data.utils.path_config import get_raw_data_dir
from data.utils._mat_utils import (
    load_mat_variable,
    print_dataset_summary,
    validate_image_and_labels,
)
from data.utils.label_mapping import (
    get_or_create_label_mapping,
    print_label_mapping,
    read_dataset_metadata,
)


def load_houston2013_data():
    """
    Load Houston2013 with its official split from ``<raw root>/Houston2013``.

    Expected files:
        - HSI.mat, variable ``HSI``: (H, W, C) image shared by train and test
        - TRLabel.mat, variable ``TRLabel``: (H, W) official training labels
        - TSLabel.mat, variable ``TSLabel``: (H, W) official test labels
        - gt.mat, variable ``gt`` (optional): (H, W) train + test labels, used
          only to check that the two splits are disjoint and complete

    As for Houston2018, ``labels`` are the official training labels (weak
    labels are generated from them) and ``test_labels`` are kept for the
    fixed clean test split.

    Returns:
        dict with ``image``, ``labels``, ``test_labels``, ``label_mapping``,
        ``metadata`` and ``meta``.
    """
    dataset_dir = get_raw_data_dir() / "Houston2013"
    image_path = dataset_dir / "HSI.mat"
    labels_path = dataset_dir / "TRLabel.mat"
    test_labels_path = dataset_dir / "TSLabel.mat"
    gt_path = dataset_dir / "gt.mat"

    for path in (image_path, labels_path, test_labels_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing expected dataset file: {path}")

    print("Loading Houston2013 hyperspectral image from .mat...")
    image = load_mat_variable(image_path, ("HSI", "hsi"))

    print("Loading Houston2013 official train/test labels from .mat...")
    labels = load_mat_variable(labels_path, ("TRLabel", "trlabel")).astype("uint8", copy=False)
    test_labels = load_mat_variable(test_labels_path, ("TSLabel", "tslabel")).astype("uint8", copy=False)

    validate_image_and_labels(image, labels, "Houston2013")
    validate_image_and_labels(image, test_labels, "Houston2013 (test)")
    overlap = int(np.sum((labels != 0) & (test_labels != 0)))
    if overlap:
        raise ValueError(f"Houston2013 official train and test labels overlap on {overlap} pixels.")
    if gt_path.exists():
        gt = load_mat_variable(gt_path, ("gt", "GT")).astype("uint8", copy=False)
        if not np.array_equal(np.where(labels != 0, labels, test_labels), gt):
            raise ValueError("Houston2013 TRLabel + TSLabel do not reproduce gt.mat.")

    print_dataset_summary("Houston2013", image, labels)
    print(f"Official test pixels: {int(np.sum(test_labels != 0))}")
    label_mapping = get_or_create_label_mapping(labels, dataset_dir, "Houston2013")
    print_label_mapping(label_mapping)
    metadata = read_dataset_metadata(dataset_dir)

    return {
        "image": image,
        "labels": labels,
        "test_labels": test_labels,
        "label_mapping": label_mapping,
        "metadata": metadata,
        "meta": {
            "dataset_name": "Houston2013",
            "image_format": "mat",
            "label_format": "mat",
            "image_path": str(image_path),
            "labels_path": str(labels_path),
            "test_labels_path": str(test_labels_path),
        },
    }


if __name__ == "__main__":
    data = load_houston2013_data()
    features = data["image"]
    ground_truth = data["labels"]
    print("\nReady for training / weak supervision pipeline.")
    print(f"features shape:     {features.shape}")
    print(f"ground_truth shape: {ground_truth.shape}")
    print(f"test labels shape:  {data['test_labels'].shape}")
    print('end')
