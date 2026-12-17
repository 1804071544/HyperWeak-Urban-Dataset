"""
=============================================================================
File Name:     generate_incomplete_labels.py
Description:   Performs stratified random sampling on a 2D label matrix to
               simulate the "Incomplete" weak supervision scenario in
               hyperspectral urban remote sensing classification. Utilizes
               NumPy vectorized operations for efficient processing of large
               matrices, avoiding explicit for-loops over the pixel space.

Author:        Enzhao
Date:          2026-04-24
Version:       1.1
Dependencies:  numpy, matplotlib
=============================================================================
"""

import numpy as np

from data.utils.progress import progress


def generate_incomplete_labels(label_matrix, sampling_rate=0.01, bg_value=0, seed=None, show_progress=True,
                               min_per_class=2, sampling_mask=None):
    """
    Performs stratified random sampling on a 2D label matrix to simulate
    an Incomplete weak supervision scenario.

    Parameters:
        label_matrix (np.ndarray): The original 2D label matrix (Absolute Ground Truth).
        sampling_rate (float): The sampling ratio, default is 0.01 (1%).
        bg_value (int): The background value (unselected pixels will be assigned this value). Default is 0.
        seed (int, optional): Random seed to ensure reproducibility of the generated weak labels.
        min_per_class (int): Minimum samples kept per class (capped at the class size), so
            the split can give every class at least one train and one validation pixel.
        sampling_mask (np.ndarray, optional): Boolean mask restricting candidate pixels
            (e.g. a dev-region mask). Pixels outside the mask are never sampled.

    Returns:
        np.ndarray: The new label matrix after sampling, where unselected pixels are set to bg_value.
    """
    return generate_nested_incomplete_labels(
        label_matrix,
        [sampling_rate],
        bg_value=bg_value,
        seed=seed,
        show_progress=show_progress,
        min_per_class=min_per_class,
        sampling_mask=sampling_mask,
    )[float(sampling_rate)]


def generate_nested_incomplete_labels(label_matrix, sampling_rates, bg_value=0, seed=None, show_progress=True,
                                      min_per_class=2, sampling_mask=None, pixel_block=1):
    """
    Generate nested stratified samples. For each class, one random permutation is
    shared by all rates, so smaller-rate labels are subsets of larger-rate labels.
    Each class keeps ``max(min_per_class, int(n * rate))`` pixels, capped at ``n``.
    When ``sampling_mask`` is provided, only pixels where it is True are eligible.

    With ``pixel_block`` > 1 (an image upsampled from a coarser sensor grid) the
    sampling unit is the source-pixel block: each class draws its blocks in one
    random order and takes them until it has its pixel count (and at least
    ``min_per_class`` blocks), and a drawn block labels every annotated eligible
    pixel in it. Labels then never split a source
    pixel, and the counts may slightly exceed ``int(n * rate)``.
    """
    if int(pixel_block) > 1:
        return _nested_block_labels(label_matrix, sampling_rates, bg_value, seed, show_progress,
                                    min_per_class, sampling_mask, int(pixel_block))
    rng = np.random.default_rng(seed)
    label_matrix = np.asarray(label_matrix)
    rates = sorted(float(rate) for rate in sampling_rates)
    if sampling_mask is not None:
        mask = np.asarray(sampling_mask, dtype=bool)
        if mask.shape != label_matrix.shape:
            raise ValueError(
                f"sampling_mask shape {mask.shape} does not match label_matrix shape {label_matrix.shape}."
            )
        mask_flat = mask.ravel()
    else:
        mask_flat = None

    weak_labels = {
        rate: np.full_like(label_matrix, fill_value=bg_value)
        for rate in rates
    }

    flat_labels = label_matrix.ravel()
    eligible = flat_labels if mask_flat is None else flat_labels[mask_flat]
    classes = [cls for cls in np.unique(eligible) if cls != bg_value]
    for cls in progress(classes, desc="Incomplete nested", unit="class", enabled=show_progress):
        cls_mask = flat_labels == cls
        if mask_flat is not None:
            cls_mask &= mask_flat
        cls_indices = np.flatnonzero(cls_mask)
        if len(cls_indices) == 0:
            continue
        shuffled = rng.permutation(cls_indices)
        for rate in rates:
            num_samples = min(len(shuffled), max(min_per_class, int(len(shuffled) * rate)))
            np.put(weak_labels[rate], shuffled[:num_samples], cls)

    return weak_labels


def _nested_block_labels(label_matrix, sampling_rates, bg_value, seed, show_progress, min_per_class,
                         sampling_mask, block):
    rng = np.random.default_rng(seed)
    label_matrix = np.asarray(label_matrix)
    rates = sorted(float(rate) for rate in sampling_rates)
    eligible = label_matrix != bg_value
    if sampling_mask is not None:
        mask = np.asarray(sampling_mask, dtype=bool)
        if mask.shape != label_matrix.shape:
            raise ValueError(
                f"sampling_mask shape {mask.shape} does not match label_matrix shape {label_matrix.shape}."
            )
        eligible &= mask
    rows, cols = np.nonzero(eligible)
    blocks_per_row = -(-label_matrix.shape[1] // block)
    block_id = (rows // block) * blocks_per_row + cols // block
    flat = rows * label_matrix.shape[1] + cols
    values = label_matrix.ravel()[flat]
    chosen = {rate: set() for rate in rates}
    for cls in progress([c for c in np.unique(values)], desc="Incomplete nested blocks", unit="class",
                        enabled=show_progress):
        cls_blocks, counts = np.unique(block_id[values == cls], return_counts=True)
        order = rng.permutation(len(cls_blocks))
        cumulative = np.cumsum(counts[order])
        n = int(cumulative[-1])
        for rate in rates:
            num_samples = min(n, max(min_per_class, int(n * rate)))
            # At least min_per_class blocks, so the split guard can move one to val.
            k = max(int(np.searchsorted(cumulative, num_samples) + 1), min(min_per_class, len(cls_blocks)))
            chosen[rate].update(cls_blocks[order[:k]].tolist())
    weak_labels = {}
    for rate in rates:
        picked = np.isin(block_id, np.fromiter(chosen[rate], dtype=np.int64, count=len(chosen[rate])))
        out = np.full_like(label_matrix, fill_value=bg_value)
        out.ravel()[flat[picked]] = values[picked]
        weak_labels[rate] = out
    return weak_labels


# ==========================================
# Testing and Visualization (256x256 Matrix)
# ==========================================
if __name__ == "__main__":
    from pathlib import Path
    import sys

    import matplotlib.pyplot as plt

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from data.utils.demo_matrix import build_demo_label_matrix


    def test_and_visualize_random_sampling():
        """
        Simulates a 256x256 label matrix and visualizes the effect of
        stratified random sampling at different rates (10% and 1%).
        """
        print("Generating shared demo matrix and extracting random samples...")

        test_matrix = build_demo_label_matrix()
        matrix_size = test_matrix.shape[0]

        weak_10_percent = generate_incomplete_labels(test_matrix, sampling_rate=0.10, bg_value=0, seed=42)
        weak_1_percent = generate_incomplete_labels(test_matrix, sampling_rate=0.01, bg_value=0, seed=42)

        # 6. Plotting the results
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Subplot 1: Original Ground Truth
        ax1 = axes[0]
        ax1.imshow(test_matrix, cmap='viridis', origin='upper')
        ax1.set_title("Original 256x256 (Dense GT)", fontsize=14)

        # Helper function to plot sparse points clearly
        def plot_sparse_labels(ax, label_matrix, title):
            ax.imshow(test_matrix, cmap='viridis', origin='upper', alpha=0.2)

            # Extract and plot each class explicitly with distinct colors
            classes_colors = [(1, 'red', 'Class 1'),
                              (2, 'magenta', 'Class 2'),
                              (3, 'cyan', 'Class 3'),
                              (4, 'orange', 'Class 4')]

            for cls, color, label in classes_colors:
                y_coords, x_coords = np.where(label_matrix == cls)
                if len(x_coords) > 0:
                    # s=5 controls the dot size. Slightly larger for visibility.
                    ax.scatter(x_coords, y_coords, c=color, s=5, label=label)

            ax.set_title(title, fontsize=14)
            ax.legend(loc='upper right', markerscale=3)  # Make legend markers bigger

        # Subplot 2: 10% Sampling
        ax2 = axes[1]
        plot_sparse_labels(ax2, weak_10_percent, "10% Random Sampling (Incomplete)")

        # Subplot 3: 1% Sampling
        ax3 = axes[2]
        plot_sparse_labels(ax3, weak_1_percent, "1% Random Sampling (Extreme Incomplete)")

        # Format axes
        for ax in axes:
            ax.set_xlim(0, matrix_size - 1)
            ax.set_ylim(matrix_size - 1, 0)
            ax.set_xlabel("X Pixel")
            ax.set_ylabel("Y Pixel")
            ax.grid(color='white', linestyle='-', linewidth=0.2, alpha=0.5)

        plt.tight_layout()
        plt.show()


    test_and_visualize_random_sampling()
