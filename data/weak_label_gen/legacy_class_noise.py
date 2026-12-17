"""Frozen class-noise draw of the 2026-10 version of this generator (symmetric and asymmetric labels).

The symmetric and asymmetric noise rasters of the 2026-10 version were drawn by its
``generate_inaccurate_labels`` (data/weak_label_gen/Inaccurate.py). In that generator the two standalone maps are drawn from numpy's global random stream after the mixed map, whose
boundary noise (the old segment deformation: max_shift 15, adaptive_shift_ratio 0.25, smooth_sigma 10) consumes
a data-dependent number of random numbers. This module keeps that code unchanged (the unused "global" boundary
method and the standalone boundary map, drawn after both class-noise maps, are left out) so the same seed gives
the same symmetric and asymmetric labels. Run on the clean labels of the annotated set A (0 elsewhere), it flips
int(0.4 |A|) pixels to a uniformly drawn other class (symmetric) or to the class of the nearest other-class
spectral centroid, centroids from A (asymmetric). On Houston2013 and Houston2018 (A = official training labels) the
output equals the rasters of the preceding generation bit for bit for all five repeats. Do not edit: any change to the random draws changes the labels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    label as connected_components,
)
from scipy.spatial.distance import cdist

from data.utils.progress import progress


CONNECTIVITY_8 = np.ones((3, 3), dtype=np.uint8)
# Parameters of the 2026-10 generation (its DEFAULT_INACCURATE_CONFIG).
LEGACY_PARAMETERS = {
    "noise_weights": (1, 1, 1),
    "max_shift": 15,
    "adaptive_shift_ratio": 0.25,
    "smooth_sigma": 10.0,
}


def legacy_class_noise(hsi_data, annotated_labels, seed, noise_ratio=0.40, bg_value=0, asym_chunk_size=200000,
                       n_jobs=1, show_progress=True):
    """Symmetric and asymmetric noise maps of ``annotated_labels`` (clean labels on A, ``bg_value`` elsewhere),
    drawn as the 2026-10 data: returns (symmetric, asymmetric)."""
    return _legacy_generate(
        hsi_data,
        annotated_labels,
        noise_ratio=noise_ratio,
        bg_value=bg_value,
        seed=seed,
        asym_chunk_size=asym_chunk_size,
        n_jobs=n_jobs,
        show_progress=show_progress,
        **LEGACY_PARAMETERS,
    )


def _legacy_generate(
    hsi_data,
    label_matrix,
    noise_ratio=0.30,
    noise_weights=(1, 1, 1),
    max_shift=5,
    smooth_sigma=5.0,
    bg_value=0,
    seed=None,
    adaptive_shift_ratio=0.15,
    asym_chunk_size=200000,
    n_jobs=1,
    show_progress=True,
):
    """The 2026-10 generate_inaccurate_labels, boundary_method "segment", stopped after the
    standalone asymmetric map: returns (symmetric_only, asymmetric_only). The mixed map and its boundary noise are
    still drawn (and discarded) because the standalone draws follow them in numpy's global random stream."""
    if seed is not None:
        np.random.seed(seed)

    hsi_data = np.asarray(hsi_data)
    labels = np.asarray(label_matrix)
    if hsi_data.ndim != 3:
        raise ValueError(f"hsi_data must be a 3D HWC array, got shape {hsi_data.shape}.")
    if labels.ndim != 2:
        raise ValueError(f"label_matrix must be a 2D array, got shape {labels.shape}.")
    if hsi_data.shape[:2] != labels.shape:
        raise ValueError(
            "HSI/label spatial shape mismatch: "
            f"{hsi_data.shape[:2]} vs {labels.shape}."
        )
    if not 0 <= float(noise_ratio) <= 1:
        raise ValueError(f"noise_ratio must be between 0 and 1, got {noise_ratio}.")
    weights = np.asarray(noise_weights, dtype=float)
    if weights.shape != (3,):
        raise ValueError(f"noise_weights must contain three values, got shape {weights.shape}.")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("noise_weights must be finite, non-negative, and have a positive sum.")

    h, w, channels = hsi_data.shape
    valid_mask = labels != bg_value
    classes = np.unique(labels[valid_mask])
    if len(classes) < 2:
        clean = labels.copy()
        return clean, clean.copy()

    total_noise = int(np.sum(valid_mask) * noise_ratio)
    weights = weights / weights.sum()
    target_sym = int(total_noise * weights[0])
    target_asym = int(total_noise * weights[1])
    target_bound = total_noise - target_sym - target_asym

    # Boundary segments depend only on the
    # clean labels (no random draws).
    segment_cache = {}

    def boundary_segments():
        if "segments" not in segment_cache:
            segment_cache["segments"] = _find_boundary_segments(
                labels,
                max_shift,
                adaptive_shift_ratio,
                bg_value,
                show_progress=show_progress,
            )
        return segment_cache["segments"]

    def boundary_noise(target_count):
        return _generate_boundary_noise(
            labels,
            target_count,
            max_shift=max_shift,
            smooth_sigma=smooth_sigma,
            adaptive_shift_ratio=adaptive_shift_ratio,
            bg_value=bg_value,
            show_progress=show_progress,
            segments_fn=boundary_segments,
        )

    noisy = labels.copy()
    noise_mask = np.zeros((h, w), dtype=np.uint8)
    if target_bound > 0:
        boundary_labels, boundary_mask = boundary_noise(target_bound)
        noisy[boundary_mask] = boundary_labels[boundary_mask]
        noise_mask[boundary_mask] = 3

        shortfall = target_bound - int(np.sum(boundary_mask))
        if shortfall > 0 and weights[0] + weights[1] > 0:
            target_sym += int(shortfall * weights[0] / (weights[0] + weights[1]))
            target_asym = total_noise - int(np.sum(boundary_mask)) - target_sym

    available = np.flatnonzero(valid_mask & (noise_mask == 0))
    np.random.shuffle(available)
    if target_sym + target_asym > len(available):
        target_sym = min(target_sym, len(available))
        target_asym = len(available) - target_sym

    sym_indices = available[:target_sym]
    asym_indices = available[target_sym:target_sym + target_asym]
    flat_noisy = noisy.ravel()
    flat_labels = labels.ravel()

    sym_values = _symmetric_noise_values(flat_labels, sym_indices, classes)
    flat_noisy[sym_indices] = sym_values
    noise_mask.ravel()[sym_indices] = 1

    asym_values = _asymmetric_noise_values(
        flat_labels,
        hsi_data.reshape(-1, channels),
        asym_indices,
        classes,
        chunk_size=asym_chunk_size,
        n_jobs=n_jobs,
        show_progress=show_progress,
    )
    flat_noisy[asym_indices] = asym_values
    noise_mask.ravel()[asym_indices] = 2

    # The three standalone experiments each use the full noise budget.  They
    # are intentionally independent of the components used in the mixed map;
    # otherwise, with equal weights, each standalone setting would contain
    # only one third of the configured noise rate.
    standalone_indices = np.flatnonzero(valid_mask)
    np.random.shuffle(standalone_indices)
    standalone_sym_indices = standalone_indices[:total_noise]
    symmetric_only = labels.copy()
    symmetric_only.ravel()[standalone_sym_indices] = _symmetric_noise_values(
        flat_labels,
        standalone_sym_indices,
        classes,
    )

    np.random.shuffle(standalone_indices)
    standalone_asym_indices = standalone_indices[:total_noise]
    asymmetric_only = labels.copy()
    asymmetric_only.ravel()[standalone_asym_indices] = _asymmetric_noise_values(
        flat_labels,
        hsi_data.reshape(-1, channels),
        standalone_asym_indices,
        classes,
        chunk_size=asym_chunk_size,
        n_jobs=n_jobs,
        show_progress=show_progress,
    )

    return symmetric_only, asymmetric_only


def _generate_boundary_noise(
    labels,
    target_count,
    max_shift,
    smooth_sigma,
    adaptive_shift_ratio,
    bg_value,
    show_progress=True,
    segments_fn=None,
):
    target_labels = labels.copy()
    empty_mask = np.zeros(labels.shape, dtype=bool)
    if target_count <= 0:
        return target_labels, empty_mask
    if max_shift <= 0:
        return _fill_boundary_shortfall(labels, target_labels, target_count, bg_value)

    if segments_fn is not None:
        boundary_segments = segments_fn()
    else:
        boundary_segments = _find_boundary_segments(
            labels,
            max_shift,
            adaptive_shift_ratio,
            bg_value,
            show_progress=show_progress,
        )
    if not boundary_segments:
        return _fill_boundary_shortfall(labels, target_labels, target_count, bg_value)

    remaining = target_count
    max_rounds = max(1, int(np.ceil(target_count / max(1, len(boundary_segments) * 20))))
    blocked = np.zeros(labels.shape, dtype=bool)

    # Background boundaries use one direction per class pair to avoid simultaneous
    # expansion and shrinkage around the same object/background contour.
    pair_directions = {
        pair: np.random.choice([-1.0, 1.0])
        for pair, *_ in boundary_segments
        if bg_value in pair
    }

    for _ in range(max_rounds):
        segment_order = np.arange(len(boundary_segments))
        np.random.shuffle(segment_order)

        added_this_round = 0
        for index in progress(
            segment_order,
            desc=f"Inaccurate boundary round {_ + 1}/{max_rounds}",
            unit="segment",
            leave=False,
            enabled=show_progress,
        ):
            pair, y_slice, x_slice, skeleton, radius = boundary_segments[int(index)]
            patch_labels, changed = _deform_boundary_segment(
                labels,
                pair,
                y_slice,
                x_slice,
                skeleton,
                radius,
                smooth_sigma,
                bg_value,
                pair_directions.get(pair),
            )
            labels_crop = labels[y_slice, x_slice]
            target_crop = target_labels[y_slice, x_slice]
            blocked_crop = blocked[y_slice, x_slice]
            changed &= target_crop == labels_crop
            changed &= ~blocked_crop
            if not np.any(changed):
                continue

            # Keep the boundary budget strict; a boundary-distance fallback
            # fills any geometric shortfall after the deformation rounds.
            if int(np.sum(changed)) > remaining:
                changed = _smooth_subset(changed, remaining, smooth_sigma)
            target_crop[changed] = patch_labels[changed]
            changed_count = int(np.sum(changed))
            remaining -= changed_count
            added_this_round += changed_count
            blocked_crop |= binary_dilation(changed, structure=CONNECTIVITY_8, iterations=max(1, int(radius)))
            if remaining <= 0:
                return target_labels, target_labels != labels

        if added_this_round == 0:
            break

    return _fill_boundary_shortfall(labels, target_labels, remaining, bg_value)


def _fill_boundary_shortfall(labels, target_labels, remaining, bg_value):
    """Fill a deformation shortfall with pixels nearest a class boundary."""
    if remaining <= 0:
        return target_labels, target_labels != labels

    has_alternative = np.zeros(labels.shape, dtype=bool)
    alternative = labels.copy()
    directions = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    for dy, dx in directions:
        src_y, dst_y = _slice_pair(labels.shape[0], dy)
        src_x, dst_x = _slice_pair(labels.shape[1], dx)
        center = labels[dst_y, dst_x]
        neighbor = labels[src_y, src_x]
        boundary = (center != bg_value) & (center != neighbor)
        alternative[dst_y, dst_x][boundary] = neighbor[boundary]
        has_alternative[dst_y, dst_x][boundary] = True

    candidate_distance = np.full(labels.shape, np.inf, dtype=np.float32)
    candidate_value = labels.copy()
    unchanged = target_labels == labels
    for cls in np.unique(labels[labels != bg_value]):
        seeds = has_alternative & (labels == cls)
        if not np.any(seeds):
            continue
        distances, nearest = distance_transform_edt(~seeds, return_indices=True)
        cls_candidates = unchanged & (labels == cls)
        candidate_distance[cls_candidates] = distances[cls_candidates]
        nearest_values = alternative[nearest[0], nearest[1]]
        candidate_value[cls_candidates] = nearest_values[cls_candidates]

    candidates = np.flatnonzero(
        np.isfinite(candidate_distance.ravel())
        & (candidate_value.ravel() != labels.ravel())
    )
    if len(candidates) < remaining:
        raise ValueError(
            "Unable to generate the requested boundary-noise ratio: "
            f"need {remaining} more pixels but only {len(candidates)} are available."
        )

    scores = candidate_distance.ravel()[candidates]
    scores = scores + np.random.random(len(candidates)) * 1e-6
    if remaining < len(candidates):
        chosen = candidates[np.argpartition(scores, remaining - 1)[:remaining]]
    else:
        chosen = candidates
    target_labels.ravel()[chosen] = candidate_value.ravel()[chosen]
    return target_labels, target_labels != labels


def _find_boundary_segments(labels, max_shift, adaptive_shift_ratio, bg_value, show_progress=True):
    segment_masks = {}
    component_labels, component_short_sides = _foreground_component_shapes(labels, bg_value)
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))
    for dy, dx in progress(directions, desc="Inaccurate boundary scan", unit="dir", enabled=show_progress):
        src_y, dst_y = _slice_pair(labels.shape[0], dy)
        src_x, dst_x = _slice_pair(labels.shape[1], dx)
        center = labels[dst_y, dst_x]
        neighbor = labels[src_y, src_x]
        different = center != neighbor
        if not np.any(different):
            continue

        for value_a, value_b in np.unique(np.stack([center[different], neighbor[different]], axis=1), axis=0):
            pair = tuple(sorted((value_a.item(), value_b.item())))
            if pair not in segment_masks:
                segment_masks[pair] = np.zeros(labels.shape, dtype=bool)
            pair_mask = different & (
                ((center == pair[0]) & (neighbor == pair[1]))
                | ((center == pair[1]) & (neighbor == pair[0]))
            )
            segment_masks[pair][dst_y, dst_x] |= pair_mask

    segments = []
    for pair, mask in progress(
        segment_masks.items(),
        desc="Inaccurate boundary components",
        total=len(segment_masks),
        unit="pair",
        enabled=show_progress,
    ):
        components, count = connected_components(mask, structure=CONNECTIVITY_8)
        slices = find_objects(components)
        for component_id, obj in enumerate(slices, start=1):
            if obj is None:
                continue
            radius_y, radius_x = _pad_slices(obj[0], obj[1], labels.shape, padding=1)
            radius_crop = components[radius_y, radius_x] == component_id
            if not np.any(radius_crop):
                continue
            radius = _segment_radius(
                labels,
                pair,
                radius_crop,
                radius_y,
                radius_x,
                component_labels,
                component_short_sides,
                max_shift,
                adaptive_shift_ratio,
                bg_value,
            )
            skeleton_y, skeleton_x = _pad_slices(obj[0], obj[1], labels.shape, padding=radius)
            skeleton_crop = components[skeleton_y, skeleton_x] == component_id
            segments.append((pair, skeleton_y, skeleton_x, skeleton_crop, radius))
    return segments


def _foreground_component_shapes(labels, bg_value):
    component_labels = {}
    component_short_sides = {}
    for cls in np.unique(labels):
        if cls == bg_value:
            continue
        components, _ = connected_components(labels == cls, structure=CONNECTIVITY_8)
        slices = find_objects(components)
        component_labels[cls.item()] = components
        component_short_sides[cls.item()] = {
            idx: min(obj[0].stop - obj[0].start, obj[1].stop - obj[1].start)
            for idx, obj in enumerate(slices, start=1)
            if obj is not None
        }
    return component_labels, component_short_sides


def _segment_radius(
    labels,
    pair,
    boundary_component,
    y_slice,
    x_slice,
    component_labels,
    component_short_sides,
    max_shift,
    adaptive_shift_ratio,
    bg_value,
):
    labels_crop = labels[y_slice, x_slice]
    touching = binary_dilation(boundary_component, structure=CONNECTIVITY_8, iterations=1)
    foreground_sides = []
    for value in pair:
        if value == bg_value or value not in component_labels:
            continue
        component_ids = component_labels[value][y_slice, x_slice]
        touched_ids = np.unique(component_ids[touching & (labels_crop == value)])
        touched_ids = touched_ids[touched_ids > 0]
        foreground_sides.extend(
            component_short_sides[value][component_id]
            for component_id in touched_ids
            if component_id in component_short_sides[value]
        )
    if not foreground_sides:
        return 1
    min_side = min(foreground_sides)
    adaptive_limit = max(1, int(np.ceil(min_side * adaptive_shift_ratio)))
    half_side_limit = max(1, int(np.floor((min_side - 1) / 2)))
    return int(min(max(1, int(max_shift)), adaptive_limit, half_side_limit))


def _deform_boundary_segment(
    labels,
    pair,
    y_slice,
    x_slice,
    skeleton,
    radius,
    smooth_sigma,
    bg_value,
    forced_direction=None,
):
    side_a, side_b = pair
    labels_crop = labels[y_slice, x_slice]

    # Anchor the displacement on one side of the boundary, then let nearby pixels
    # inherit the nearest boundary anchor's movement direction and magnitude.
    boundary_seed = skeleton & (labels_crop == side_a)
    if not np.any(boundary_seed):
        boundary_seed = skeleton
    distance_to_seed, displacement = _smooth_boundary_displacement(boundary_seed, radius, smooth_sigma)
    if forced_direction is not None:
        displacement = float(forced_direction) * np.abs(displacement)

    threshold = max(0.5, float(radius) * 0.15)
    grow_a = (displacement > threshold) & (labels_crop == side_b) & (distance_to_seed <= displacement)
    grow_b = (displacement < -threshold) & (labels_crop == side_a) & (distance_to_seed <= -displacement)
    changed_crop = grow_a | grow_b

    # Non-background boundaries may bend both ways, but not at immediately
    # adjacent anchors; transition zones stay unchanged to avoid double edges.
    if forced_direction is None:
        changed_crop &= ~_boundary_direction_transition_zone(boundary_seed, displacement, radius, threshold)
    if not np.any(changed_crop):
        return labels_crop.copy(), changed_crop

    proposed_crop = labels_crop.copy()
    proposed_crop[grow_a] = side_a
    proposed_crop[grow_b] = side_b
    return proposed_crop, changed_crop


def _smooth_boundary_displacement(skeleton, radius, smooth_sigma):
    # Smooth random values on boundary anchors, then propagate each anchor's
    # displacement to its nearest surrounding pixels.
    displacement = np.random.uniform(-1.0, 1.0, size=skeleton.shape)
    if smooth_sigma > 0:
        sigma = min(float(smooth_sigma), max(skeleton.shape) / 4.0)
        displacement = gaussian_filter(displacement, sigma=sigma, mode="nearest")

    boundary_values = displacement[skeleton]
    if boundary_values.size == 0:
        return np.zeros(skeleton.shape, dtype=float)

    displacement -= float(np.median(boundary_values))
    scale = float(np.max(np.abs(displacement[skeleton])))
    if scale <= 1e-8:
        return np.full(skeleton.shape, np.inf), np.zeros(skeleton.shape, dtype=float)

    distance_to_seed, nearest = distance_transform_edt(~skeleton, return_indices=True)
    boundary_displacement = displacement[nearest[0], nearest[1]]
    return distance_to_seed, boundary_displacement / scale * max(1, int(radius))


def _boundary_direction_transition_zone(boundary_seed, displacement, radius, threshold):
    positive_seed = boundary_seed & (displacement > threshold)
    negative_seed = boundary_seed & (displacement < -threshold)
    if not np.any(positive_seed) or not np.any(negative_seed):
        return np.zeros(boundary_seed.shape, dtype=bool)

    transition_seed = (
        binary_dilation(positive_seed, structure=CONNECTIVITY_8, iterations=1)
        & binary_dilation(negative_seed, structure=CONNECTIVITY_8, iterations=1)
    )
    if not np.any(transition_seed):
        return np.zeros(boundary_seed.shape, dtype=bool)

    transition_radius = max(1, min(3, int(radius)))
    return distance_transform_edt(~transition_seed) <= transition_radius


def _pad_slices(y_slice, x_slice, shape, padding):
    padding = int(padding)
    return (
        slice(max(0, y_slice.start - padding), min(shape[0], y_slice.stop + padding)),
        slice(max(0, x_slice.start - padding), min(shape[1], x_slice.stop + padding)),
    )


def _smooth_subset(component, target_count, smooth_sigma):
    selected = np.zeros_like(component, dtype=bool)
    coords = np.argwhere(component)
    if target_count <= 0 or len(coords) == 0:
        return selected
    if len(coords) <= target_count:
        selected[component] = True
        return selected

    activation = np.random.random(component.shape)
    if smooth_sigma > 0:
        activation = gaussian_filter(activation, sigma=float(smooth_sigma), mode="nearest")

    values = activation[component]
    order = np.argsort(-values, kind="stable")
    chosen = coords[order[:target_count]]
    selected[chosen[:, 0], chosen[:, 1]] = True
    return selected


def _slice_pair(size, offset):
    if offset < 0:
        return slice(0, size + offset), slice(-offset, size)
    if offset > 0:
        return slice(offset, size), slice(0, size - offset)
    return slice(0, size), slice(0, size)


def _symmetric_noise_values(flat_labels, indices, classes):
    values = flat_labels[indices].copy()
    for cls in classes:
        cls_mask = flat_labels[indices] == cls
        other_classes = np.setdiff1d(classes, cls)
        if np.any(cls_mask) and len(other_classes) > 0:
            values[cls_mask] = np.random.choice(other_classes, size=int(np.sum(cls_mask)))
    return values


def _asymmetric_noise_values(
    flat_labels,
    flat_hsi,
    indices,
    classes,
    chunk_size=200000,
    n_jobs=1,
    show_progress=True,
):
    if len(indices) == 0:
        return flat_labels[indices].copy()
    centroids = np.asarray([np.mean(flat_hsi[flat_labels == cls], axis=0) for cls in classes])
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    def solve_chunk(chunk_indices):
        distances = cdist(flat_hsi[chunk_indices], centroids, metric="euclidean")
        true_indices = np.array([class_to_idx[cls] for cls in flat_labels[chunk_indices]])
        distances[np.arange(len(chunk_indices)), true_indices] = np.inf
        return np.asarray([classes[idx] for idx in np.argmin(distances, axis=1)])

    chunk_size = max(1, int(chunk_size))
    chunks = [indices[start:start + chunk_size] for start in range(0, len(indices), chunk_size)]
    if int(n_jobs) > 1 and len(chunks) > 1:
        with ThreadPoolExecutor(max_workers=int(n_jobs)) as executor:
            results = progress(
                executor.map(solve_chunk, chunks),
                desc="Inaccurate asymmetric chunks",
                total=len(chunks),
                unit="chunk",
                enabled=show_progress,
            )
            return np.concatenate(list(results))
    chunks = progress(
        chunks,
        desc="Inaccurate asymmetric chunks",
        total=len(chunks),
        unit="chunk",
        enabled=show_progress,
    )
    return np.concatenate([solve_chunk(chunk) for chunk in chunks])
