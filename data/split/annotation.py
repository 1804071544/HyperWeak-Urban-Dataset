"""Dev/test split and annotated set A of a repeat (scheme of 2026-12-16).

Non-official datasets: ``classwise_block_split`` gives the dev / test regions and
``geodesic_annotated_set`` the annotated set A inside dev. Official-test datasets
(Houston2013, Houston2018): A is the official training label set. Every weak label
of the repeat is made from the clean labels of A; train / val pools are drawn from A
(``data/split/common.fixed_master_split_masks``). Parameters: ``data/config.py``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_cdt, distance_transform_edt, label as connected_components

from data.config import (
    ANNOTATED_FRACTION,
    ANNOTATED_MAX_PART_AREA,
    DEFAULT_ANNOTATED_FRACTION,
    ANNOTATED_MIN_PARTS,
    DEFAULT_ANNOTATED_MIN_PARTS,
    DEFAULT_SPLIT_BLOCK,
    OFFICIAL_TEST_SPLITS,
    SPLIT_BLOCK,
    SPLIT_BUFFER,
    SPLIT_MIN_UNITS,
    stream_seed,
)

CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)
DEV, TEST, DROPPED = 1, 2, 3


def classwise_block_split(labels, dev_ratio, seed, block=DEFAULT_SPLIT_BLOCK, buffer=SPLIT_BUFFER,
                          min_units=SPLIT_MIN_UNITS, bg_value=0):
    """Dev / test regions, drawn per class: 1 dev, 2 test, 3 test pixel dropped by the buffer, 0 unlabelled.

    Per class, objects (8-connected) of at most ``block``**2 px are units of their own; larger
    objects are cut into ``block``-px cells of one grid (random offset). Units are drawn in random
    order into dev while the dev pixels stay within half a unit of ``dev_ratio`` of the class, and
    the rest go to test (a class of two or more units keeps at least one unit on each side). A class
    of a single unit is cut along its longer axis; a class of fewer than ``min_units`` units has every
    object halved along its longer axis (random side), so dev and test share each object. Test pixels
    of a class within ``buffer`` px (chessboard distance) of a dev pixel of the class are dropped.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    h, w = labels.shape
    region = np.zeros(labels.shape, np.uint8)
    oy, ox = rng.integers(0, block, 2)
    yy, xx = np.mgrid[:h, :w]
    tile = ((yy + oy) // block) * (w // block + 2) + (xx + ox) // block + 1
    for cls in np.unique(labels[labels != bg_value]):
        mask = labels == cls
        comp, _ = connected_components(mask, structure=CONNECTIVITY_8)
        sizes = np.bincount(comp.ravel())
        key = comp.astype(np.int64) * (tile.max() + 1) + np.where(sizes[comp] > block * block, tile, 0)
        ids, inverse, counts = np.unique(key[mask], return_inverse=True, return_counts=True)
        target, got = dev_ratio * mask.sum(), 0
        side = np.full(len(ids), TEST, np.uint8)
        for k in rng.permutation(len(ids)):
            if got + counts[k] / 2 <= target:
                side[k], got = DEV, got + counts[k]
        if len(ids) >= 2 and (side == DEV).all():
            side[np.argmin(counts)] = TEST
        if len(ids) >= 2 and (side == TEST).all():
            side[np.argmin(counts)] = DEV
        assigned = side[inverse]
        if len(ids) == 1:  # one small object: cut along its longer axis
            ys, xs = np.nonzero(mask)
            axis = ys if np.ptp(ys) >= np.ptp(xs) else xs
            rank = np.argsort(np.argsort(axis, kind="stable"))
            assigned = np.where(rank < round(dev_ratio * len(axis)), DEV, TEST).astype(np.uint8)
        elif len(ids) < min_units:  # few small objects: halve each one
            ys, xs = np.nonzero(mask)
            objects = comp[mask]
            for obj in np.unique(objects):
                sel = objects == obj
                axis = ys[sel] if np.ptp(ys[sel]) >= np.ptp(xs[sel]) else xs[sel]
                if rng.random() < 0.5:
                    axis = -axis
                rank = np.argsort(np.argsort(axis, kind="stable"))
                assigned[sel] = np.where(rank < round(dev_ratio * len(axis)), DEV, TEST)
        region[mask] = assigned
        dev = mask & (region == DEV)
        if dev.any():
            near_dev = distance_transform_cdt(~dev, metric="chessboard") <= buffer
            region[mask & (region == TEST) & near_dev] = DROPPED
    return region


def geodesic_annotated_set(labels, dev_mask, fraction, seed, min_parts=DEFAULT_ANNOTATED_MIN_PARTS, centres=None,
                           max_part_area=ANNOTATED_MAX_PART_AREA, min_per_class=2, bg_value=0):
    """Shape-keeping annotated set inside ``dev_mask``: a fraction ``fraction`` of every class's dev pixels.

    Per class (target t = max(min_per_class, fraction x dev px)), the dev pixels are cut into geodesic
    Voronoi parts: seeds on a jittered grid of spacing sqrt(t / k), k = max(min_parts, t / max_part_area),
    flooded inside each object (8-connected), every object holding at least one seed. ``centres`` (bool map
    of true object centres, the point labels of the complete clean map) are seeds of their own (grid seeds
    closer than half a spacing are dropped) and parts holding a centre are drawn first. Parts are taken in
    random order while the class stays within half a part of t; a class with no part taken gets its
    smallest one.
    """
    from skimage.segmentation import watershed

    labels = np.asarray(labels)
    dev_mask = np.asarray(dev_mask, dtype=bool)
    rng = np.random.default_rng(seed)
    h, w = labels.shape
    pool = np.zeros(h * w, bool)
    yy, xx = np.mgrid[:h, :w]
    for cls in np.unique(labels[(labels != bg_value) & dev_mask]):
        mask = (labels == cls) & dev_mask
        target = max(min_per_class, fraction * mask.sum())
        k = min_parts
        if max_part_area:
            k = max(k, int(np.ceil(target / max_part_area)))
        spacing = np.sqrt(max(4.0, target / k))
        oy, ox = rng.random(2) * spacing
        seeds = (np.floor((yy + oy) / spacing) != np.floor((yy + oy - 1) / spacing)) & \
                (np.floor((xx + ox) / spacing) != np.floor((xx + ox - 1) / spacing)) & mask
        cs = None if centres is None else (np.asarray(centres, dtype=bool) & mask)
        if cs is not None and cs.any():
            seeds &= distance_transform_edt(~cs) >= spacing / 2
            seeds |= cs
        comp, _ = connected_components(mask, structure=CONNECTIVITY_8)
        idx = np.flatnonzero(mask.ravel())
        seeded = np.zeros(comp.max() + 1, bool)
        seeded[comp[seeds]] = True
        shuffled = idx[rng.permutation(len(idx))]
        objects, first = np.unique(comp.ravel()[shuffled], return_index=True)
        seeds.ravel()[shuffled[first[~seeded[objects]]]] = True  # every object gets a seed
        markers = np.zeros(h * w, np.int32)
        markers[np.flatnonzero(seeds.ravel())] = np.arange(1, seeds.sum() + 1)
        part = watershed(np.zeros(labels.shape, np.uint8), markers.reshape(h, w), mask=mask, connectivity=2)
        ids, inverse, counts = np.unique(part[mask].astype(np.int64), return_inverse=True, return_counts=True)
        order = rng.permutation(len(ids))
        if cs is not None and cs.any():
            has_centre = np.zeros(len(ids), bool)
            has_centre[inverse[cs[mask]]] = True
            order = np.concatenate([order[has_centre[order]], order[~has_centre[order]]])
        take, got = np.zeros(len(ids), bool), 0
        for k_part in order:
            if got + counts[k_part] / 2 <= target:
                take[k_part], got = True, got + counts[k_part]
        if not take.any():
            take[np.argmin(counts)] = True
        pool[idx[take[inverse]]] = True
    return pool.reshape(h, w)


def object_centres(labels, bg_value=0):
    """True object centres: the point labels of the complete clean map (one per 8-connected object)."""
    from data.weak_label_gen.Inexact import generate_point_level_labels

    points = generate_point_level_labels(labels, bg_value=bg_value, show_progress=False, min_points_per_class=0)
    return (points != bg_value) & (points == labels)


def annotation_masks(dataset_name, labels, valid, repeat_seed, dev_ratio, *, centres=None, bg_value=0):
    """(split region or None, annotated set A) of one repeat.

    ``labels`` are the clean training labels; pixels outside ``valid`` count as unlabelled.
    Official-test datasets: no region (the test split is the official raster), A = every valid
    training label. Otherwise the class-wise block split and the geodesic A of ``dataset_name``'s
    parameters, drawn from the repeat's ``split_region`` and ``annotated_set`` streams. ``centres``
    (see ``object_centres``) may be passed in to reuse them across repeats.
    """
    labels = np.where(np.asarray(valid, dtype=bool), np.asarray(labels), bg_value)
    if dataset_name in OFFICIAL_TEST_SPLITS:
        return None, labels != bg_value
    region = classwise_block_split(
        labels,
        dev_ratio,
        stream_seed(repeat_seed, "split_region"),
        block=SPLIT_BLOCK.get(dataset_name, DEFAULT_SPLIT_BLOCK),
        buffer=SPLIT_BUFFER,
        min_units=SPLIT_MIN_UNITS,
        bg_value=bg_value,
    )
    if centres is None:
        centres = object_centres(labels, bg_value=bg_value)
    annotated = geodesic_annotated_set(
        labels,
        region == DEV,
        ANNOTATED_FRACTION.get(dataset_name, DEFAULT_ANNOTATED_FRACTION),
        stream_seed(repeat_seed, "annotated_set"),
        min_parts=ANNOTATED_MIN_PARTS.get(dataset_name, DEFAULT_ANNOTATED_MIN_PARTS),
        centres=centres,
        max_part_area=ANNOTATED_MAX_PART_AREA,
        bg_value=bg_value,
    )
    return region, annotated
