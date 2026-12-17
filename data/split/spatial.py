"""2-way object-first spatial isolation (dev vs test) and component-preserving splits."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from scipy.ndimage import label as connected_components

DEV_REGION = 1
TEST_REGION = 2
BUFFER_REGION = 3
CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)


def _assign_tiles_2way(
    hist: np.ndarray,
    dev_ratio: float,
    test_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Greedy rarest-first 2-way tile assignment to dev (1) and test (2)."""
    ratios = np.asarray([dev_ratio, test_ratio], dtype=np.float64)
    ratios /= ratios.sum()
    total = hist.sum(axis=0).astype(np.float64)
    target = ratios[:, None] * total[None, :]
    assigned = np.zeros_like(target)
    split = np.zeros(len(hist), dtype=np.uint8)

    labelled = np.flatnonzero(hist.sum(axis=1) > 0)
    if len(labelled):
        rarest = np.array([total[hist[t] > 0].min() for t in labelled])
        order = labelled[np.lexsort((rng.random(len(labelled)), rarest))]
        for t in order:
            present = np.flatnonzero(hist[t] > 0)
            need = (target - assigned)[:, present] / np.maximum(total[present], 1.0)
            rare = present[np.argmin(total[present])]
            rare_need = (target - assigned)[:, rare] / max(float(total[rare]), 1.0)
            choice = int(np.argmax(rare_need + 1e-3 * need.sum(axis=1) + 1e-6 * rng.random(2)))
            split[t] = choice + 1
            assigned[choice] += hist[t]

    empty = np.flatnonzero(hist.sum(axis=1) == 0)
    if len(empty):
        split[empty] = rng.choice([DEV_REGION, TEST_REGION], size=len(empty), p=ratios)
    return split


def spatial_dev_test_masks(
    clean_label: np.ndarray,
    valid_image_mask: np.ndarray | None = None,
    *,
    dev_ratio: float,
    test_ratio: float,
    bg_value: int = 0,
    seed: int = 42,
    tile_size: int = 32,
    min_objects: int = 4,
    buffer: int = 0,
    max_tries: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition an image into spatially disjoint dev and test region masks.

    Uses rarest-first tile assignment followed by object-first snapping for
    small connected components (``<= tile_size ** 2``) of classes with at least
    ``min_objects`` components. Any class that still misses its per-class
    coverage floor falls back to deterministic spatial bisection along its
    longer bounding-box axis.
    """
    clean_label = np.asarray(clean_label)
    if clean_label.ndim != 2:
        raise ValueError(f"clean_label must be 2D, got shape {clean_label.shape}.")
    if valid_image_mask is None:
        valid = np.ones(clean_label.shape, dtype=bool)
    else:
        valid = np.asarray(valid_image_mask, dtype=bool)
        if valid.shape != clean_label.shape:
            raise ValueError(
                f"valid_image_mask shape mismatch: {valid.shape} vs {clean_label.shape}."
            )
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}.")
    if min_objects < 1:
        raise ValueError(f"min_objects must be >= 1, got {min_objects}.")
    if buffer < 0:
        raise ValueError(f"buffer must be non-negative, got {buffer}.")
    if dev_ratio < 0 or test_ratio < 0 or dev_ratio + test_ratio <= 0:
        raise ValueError(
            f"dev_ratio ({dev_ratio}) and test_ratio ({test_ratio}) must be non-negative with positive sum."
        )

    if test_ratio == 0:
        return valid.copy(), np.zeros_like(valid)
    if dev_ratio == 0:
        return np.zeros_like(valid), valid.copy()

    total_ratio = float(dev_ratio) + float(test_ratio)
    dev_r = float(dev_ratio) / total_ratio
    test_r = float(test_ratio) / total_ratio

    height, width = clean_label.shape
    tile_h = min(tile_size, max(1, height // 2)) if height < tile_size else tile_size
    tile_w = min(tile_size, max(1, width // 2)) if width < tile_size else tile_size
    rows, cols = -(-height // tile_h), -(-width // tile_w)

    foreground = valid & (clean_label != bg_value)
    if not np.any(foreground):
        rng = np.random.default_rng(int(seed))
        ts = rng.choice([DEV_REGION, TEST_REGION], size=rows * cols, p=[dev_r, test_r]).reshape(rows, cols)
        region = np.repeat(np.repeat(ts, tile_h, axis=0), tile_w, axis=1)[:height, :width]
        return (region == DEV_REGION) & valid, (region == TEST_REGION) & valid

    ys, xs = np.nonzero(foreground)
    classes = np.unique(clean_label[ys, xs])
    cls_lut = np.full(int(classes.max()) + 1, -1, dtype=np.int64)
    for idx, cls in enumerate(classes):
        cls_lut[int(cls)] = idx
    cls_ids = cls_lut[clean_label[ys, xs]]

    tile_ids = (ys // tile_h) * cols + (xs // tile_w)
    hist = np.zeros((rows * cols, len(classes)), dtype=np.int64)
    np.add.at(hist, (tile_ids, cls_ids), 1)

    totals = hist.sum(axis=0)
    tiles_per_cls = (hist > 0).sum(axis=0)
    min_dev = np.zeros(len(classes), dtype=np.int64)
    min_test = np.zeros(len(classes), dtype=np.int64)
    for idx, total_px in enumerate(totals):
        if total_px >= 3:
            m_dev = min(int(total_px) - 1, max(2, int(np.floor(0.4 * total_px * dev_r))))
            m_test = min(int(total_px) - m_dev, max(1, int(np.floor(0.4 * total_px * test_r))))
        elif total_px == 2:
            m_dev, m_test = 1, 1
        else:
            m_dev, m_test = 0, 1
        min_dev[idx] = m_dev
        min_test[idx] = m_test

    checkable = tiles_per_cls >= 2
    best_ts = None
    best_score = (10**9, float("inf"))
    for attempt in range(max(1, int(max_tries))):
        rng = np.random.default_rng(int(seed) + attempt)
        ts = _assign_tiles_2way(hist, dev_r, test_r, rng)
        dev_counts = hist[ts == DEV_REGION].sum(axis=0)
        test_counts = totals - dev_counts
        deficits = int(np.sum(checkable & ((dev_counts < min_dev) | (test_counts < min_test))))
        if np.any(checkable):
            err = float(np.sum(np.abs(dev_counts[checkable] / np.maximum(totals[checkable], 1) - dev_r)))
        else:
            err = 0.0
        if (deficits, err) < best_score:
            best_score = (deficits, err)
            best_ts = ts
        if deficits == 0:
            break

    region = np.repeat(np.repeat(best_ts.reshape(rows, cols), tile_h, axis=0), tile_w, axis=1)[:height, :width].copy()

    # Object-first snapping: keep small connected objects whole when a class has enough objects.
    max_area = tile_h * tile_w
    whole = np.zeros((height, width), dtype=bool)
    for cls in classes:
        comp, count = connected_components(foreground & (clean_label == cls), structure=CONNECTIVITY_8)
        if count < min_objects:
            continue
        sizes = np.bincount(comp.ravel())
        for obj_id, obj in enumerate(find_objects(comp), start=1):
            if obj is None or sizes[obj_id] > max_area:
                continue
            inside = comp[obj] == obj_id
            votes = np.bincount(region[obj][inside], minlength=3)[1:3]
            winner = DEV_REGION if votes[0] >= votes[1] else TEST_REGION
            region[obj][inside] = winner
            whole[obj] |= inside

    if buffer > 0:
        kept = region.copy()
        for code, other_code in ((DEV_REGION, TEST_REGION), (TEST_REGION, DEV_REGION)):
            other = region == other_code
            other_open = other & ~whole
            other_whole = other & whole
            drop = np.zeros((height, width), dtype=bool)
            if np.any(other_open):
                drop |= distance_transform_edt(~other_open) <= (buffer / 2.0)
            if np.any(other_whole):
                drop |= distance_transform_edt(~other_whole) <= float(buffer)
            kept[(region == code) & ~whole & drop] = BUFFER_REGION
        region = kept

    # Deterministic spatial bisection fallback for any class missing dev or test coverage.
    dev_final = np.bincount(cls_ids[region[ys, xs] == DEV_REGION], minlength=len(classes))
    test_final = np.bincount(cls_ids[region[ys, xs] == TEST_REGION], minlength=len(classes))
    rng_fb = np.random.default_rng(int(seed) + 100000)
    for idx in range(len(classes)):
        if dev_final[idx] < min_dev[idx] or test_final[idx] < min_test[idx]:
            mask_c = cls_ids == idx
            cy, cx = ys[mask_c], xs[mask_c]
            span_y = int(cy.max() - cy.min())
            span_x = int(cx.max() - cx.min())
            primary_vals = cy if span_y >= span_x else cx
            order = np.lexsort((cx, cy)) if span_y >= span_x else np.lexsort((cy, cx))
            if rng_fb.random() < 0.5:
                order = order[::-1]
            cy, cx, primary_vals = cy[order], cx[order], primary_vals[order]
            n_px = len(cy)
            n_target = max(int(min_dev[idx]), min(n_px - int(min_test[idx]), int(round(n_px * dev_r))))

            region[cy[:n_target], cx[:n_target]] = DEV_REGION
            region[cy[n_target:], cx[n_target:]] = TEST_REGION
            if buffer > 0 and n_px > int(min_dev[idx]) + int(min_test[idx]) and n_target < n_px:
                cut_coord = float(primary_vals[n_target])
                buf_mask = np.abs(primary_vals.astype(np.float64) - cut_coord) < (buffer / 2.0)
                dev_kept = int(np.sum(~buf_mask[:n_target]))
                test_kept = int(np.sum(~buf_mask[n_target:]))
                if dev_kept >= int(min_dev[idx]) and test_kept >= int(min_test[idx]):
                    region[cy[buf_mask], cx[buf_mask]] = BUFFER_REGION

    return (region == DEV_REGION) & valid, (region == TEST_REGION) & valid
