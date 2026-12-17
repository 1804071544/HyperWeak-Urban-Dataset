"""
Generate inexact weak annotations.

Scheme of 2026-12-16 (made from the annotated set A, see data/generate_weak_labels.py):
    - point_labels_from_annotated: one point per A region (8-connected, per class) of at
      least ``min_region_area`` px, the midpoint of its skeleton's longest path; classes
      with fewer than ``min_points_per_class`` points topped up inside A.
    - scribble_labels_from_annotated: one stroke per such region, the longest path of its
      skeleton, each end trimmed or extended at random; same top-up.

Helpers on a dense label map: generate_point_level_labels (one point per connected object),
ensure_min_points_per_class (farthest-point top-up), generate_scribble_level_labels (the
complete-object skeleton of the 2026-11 data, kept for the design study).
"""

from __future__ import annotations

import os
import tempfile
from collections import deque
from pathlib import Path
import sys

import numpy as np

os.environ.setdefault("SKIMAGE_DATADIR", str(Path(tempfile.gettempdir()) / "skimage_data"))

from scipy.ndimage import distance_transform_edt
from skimage.measure import label as connected_components
from skimage.measure import regionprops
from skimage.morphology import skeletonize

from data.utils.progress import progress


def _normalize_region_mask(region_mask, shape: tuple[int, int]) -> np.ndarray | None:
    if region_mask is None:
        return None
    mask = np.asarray(region_mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(f"region_mask shape {mask.shape} does not match label shape {shape}.")
    return mask


def _project_class_scribbles(
    class_mask: np.ndarray,
    y_slice: slice,
    x_slice: slice,
    full_skeleton: np.ndarray,
    region: np.ndarray | None,
    cls: int,
    out: np.ndarray,
) -> None:
    if region is None:
        out[y_slice, x_slice][full_skeleton] = cls
        return

    region_crop = region[y_slice, x_slice]
    kept = full_skeleton & region_crop
    out[y_slice, x_slice][kept] = cls

    # If a component intersects region_mask but none of its full-object skeleton
    # fell inside region_mask, fall back to skeletonizing the visible piece.
    mask_crop = class_mask[y_slice, x_slice]
    if not np.any(mask_crop & region_crop):
        return
    components, _ = connected_components(mask_crop, connectivity=2, return_num=True)
    for reg in regionprops(components):
        comp_y0, comp_x0, comp_y1, comp_x1 = reg.bbox
        comp_mask = components[comp_y0:comp_y1, comp_x0:comp_x1] == reg.label
        vis_comp = comp_mask & region_crop[comp_y0:comp_y1, comp_x0:comp_x1]
        if not np.any(vis_comp):
            continue
        if np.any(comp_mask & kept[comp_y0:comp_y1, comp_x0:comp_x1]):
            continue
        fb_skel = skeletonize(np.ascontiguousarray(vis_comp))
        if not np.any(fb_skel):
            fb_skel = vis_comp
        out[
            y_slice.start + comp_y0 : y_slice.start + comp_y1,
            x_slice.start + comp_x0 : x_slice.start + comp_x1,
        ][fb_skel] = cls


def _project_component_point(
    component: np.ndarray,
    full_skeleton: np.ndarray,
    full_center: tuple[int, int] | None,
    region_crop: np.ndarray | None,
) -> tuple[int, int] | None:
    if full_center is None:
        return None
    if region_crop is None:
        return full_center
    visible_comp = component & region_crop
    if not np.any(visible_comp):
        return None
    if region_crop[full_center[0], full_center[1]]:
        return full_center
    visible_skeleton = full_skeleton & region_crop
    if np.any(visible_skeleton):
        pt = _longest_path_midpoint_from_skeleton(visible_skeleton)
        if pt is not None:
            return pt
    vis_coords = np.argwhere(visible_comp)
    d2 = np.sum((vis_coords - np.asarray(full_center)) ** 2, axis=1)
    best = vis_coords[int(np.argmin(d2))]
    return int(best[0]), int(best[1])


def generate_scribble_level_labels(label_matrix, bg_value=0, show_progress=True, region_mask=None,
                                   min_points_per_class=None):
    # ``min_points_per_class`` is accepted (and ignored) so both generators take
    # the same inexact parameters.
    label_matrix = np.asarray(label_matrix)
    region = _normalize_region_mask(region_mask, label_matrix.shape)
    scribble_matrix = np.full_like(label_matrix, fill_value=bg_value)
    classes = [cls for cls in np.unique(label_matrix) if cls != bg_value]

    for cls in progress(classes, desc="Inexact scribble", unit="class", enabled=show_progress):
        class_mask = label_matrix == cls
        y_slice, x_slice = _mask_bbox(class_mask)
        if y_slice.stop == y_slice.start:
            continue
        skeleton = skeletonize(np.ascontiguousarray(class_mask[y_slice, x_slice]))
        _project_class_scribbles(class_mask, y_slice, x_slice, skeleton, region, cls, scribble_matrix)

    return scribble_matrix


def ensure_min_points_per_class(point_matrix, label_matrix, region_mask=None, min_points=2, bg_value=0):
    """Top up classes with fewer than ``min_points`` points, in place.

    Candidates are the class's interior pixels inside ``region_mask``: those at
    least half the class's largest inscribed radius from its edge (the region
    border counts as an edge). Each added point is the candidate farthest from
    the class's existing points (the most interior one when it has none); ties
    go to the first pixel in raster order, so the result is deterministic.
    Classes with fewer labelled pixels than ``min_points`` get all of them.
    """
    if min_points <= 0:
        return point_matrix
    label_matrix = np.asarray(label_matrix)
    region = _normalize_region_mask(region_mask, label_matrix.shape)
    visible = label_matrix if region is None else np.where(region, label_matrix, bg_value)
    for cls in (c for c in np.unique(visible) if c != bg_value):
        have = np.argwhere(point_matrix == cls)
        cls_mask = visible == cls
        need = min(int(min_points), int(cls_mask.sum())) - len(have)
        if need <= 0:
            continue
        y_slice, x_slice = _mask_bbox(cls_mask)
        crop = np.pad(cls_mask[y_slice, x_slice], 1)
        depth = distance_transform_edt(crop)[1:-1, 1:-1]
        interior = depth >= max(1.0, 0.5 * float(depth.max()))
        candidates = np.argwhere(interior & cls_mask[y_slice, x_slice]) + (y_slice.start, x_slice.start)
        chosen = [tuple(p) for p in have]
        for _ in range(need):
            taken = point_matrix[candidates[:, 0], candidates[:, 1]] == cls
            pool = candidates[~taken]
            if len(pool) == 0:
                pool = np.argwhere(cls_mask & (point_matrix != cls))
            if chosen:
                ref = np.asarray(chosen, dtype=np.float64)
                score = ((pool[:, None, :] - ref[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
            else:
                score = depth[pool[:, 0] - y_slice.start, pool[:, 1] - x_slice.start]
            y, x = pool[int(np.argmax(score))]
            point_matrix[y, x] = cls
            chosen.append((int(y), int(x)))
    return point_matrix


def generate_point_level_labels(label_matrix, bg_value=0, show_progress=True, region_mask=None,
                                min_points_per_class=2):
    label_matrix = np.asarray(label_matrix)
    region = _normalize_region_mask(region_mask, label_matrix.shape)
    point_matrix = np.full_like(label_matrix, fill_value=bg_value)
    classes = [cls for cls in np.unique(label_matrix) if cls != bg_value]

    for cls in progress(classes, desc="Inexact point classes", unit="class", enabled=show_progress):
        components, _ = connected_components(label_matrix == cls, connectivity=2, return_num=True)
        regions = regionprops(components)
        for comp_region in progress(
            regions,
            desc=f"Inexact point class {cls}",
            unit="region",
            leave=False,
            enabled=show_progress,
        ):
            y_min, x_min, y_max, x_max = comp_region.bbox
            component = components[y_min:y_max, x_min:x_max] == comp_region.label
            full_skeleton = skeletonize(np.ascontiguousarray(component))
            full_center = _longest_path_midpoint_from_skeleton(full_skeleton, fallback_mask=component)
            region_crop = None if region is None else region[y_min:y_max, x_min:x_max]
            pt = _project_component_point(component, full_skeleton, full_center, region_crop)
            if pt is not None:
                point_matrix[y_min + pt[0], x_min + pt[1]] = cls

    return ensure_min_points_per_class(
        point_matrix, label_matrix, region, min_points=min_points_per_class, bg_value=bg_value
    )


def point_labels_from_annotated(label_matrix, annotated_mask, min_region_area=9, min_points_per_class=2, bg_value=0,
                                show_progress=False):
    """Point labels of the annotated set A: ``generate_point_level_labels`` on the A map restricted to A regions
    (8-connected, per class) of at least ``min_region_area`` px, then classes with fewer than
    ``min_points_per_class`` points topped up inside A (``ensure_min_points_per_class``)."""
    labels = np.asarray(label_matrix)
    amap = np.where(np.asarray(annotated_mask, dtype=bool), labels, bg_value)
    keep = np.zeros(labels.shape, bool)
    for cls in (c for c in np.unique(amap) if c != bg_value):
        regions = connected_components(amap == cls, connectivity=2)
        area = np.bincount(regions.ravel())
        area[0] = 0
        keep |= area[regions] >= min_region_area
    points = generate_point_level_labels(np.where(keep, amap, bg_value), bg_value=bg_value, show_progress=show_progress,
                                         min_points_per_class=0)
    return ensure_min_points_per_class(points, amap, None, min_points=min_points_per_class, bg_value=bg_value)


def scribble_labels_from_annotated(label_matrix, annotated_mask, seed, min_region_area=9, end_jitter=0.5,
                                   min_points_per_class=2, test_mask=None, valid_mask=None, bg_value=0):
    """Scribble labels of the annotated set A: one stroke per A region (8-connected, per class) of at least
    ``min_region_area`` px, the longest path of the region's skeleton (no branches; the point label is its
    midpoint). Each stroke end is trimmed or extended with equal odds by U(a/2, a) half stroke lengths
    (a = ``end_jitter``): a trimmed end loses path pixels (the middle pixel stays), an extended end continues
    straight on along the end direction (the end pixel minus the path pixel max(2, n // 4) steps back) and
    labels whatever lies there with the stroke's class. The draws are made for every A region in a fixed
    order from ``seed``. Classes with fewer than ``min_points_per_class`` stroke pixels are topped up inside A
    (``ensure_min_points_per_class``) before the extensions are added; extension pixels never overwrite a
    stroke or a top-up pixel and skip ``test_mask`` pixels and pixels outside ``valid_mask``."""
    labels = np.asarray(label_matrix)
    amap = np.where(np.asarray(annotated_mask, dtype=bool), labels, bg_value)
    h, w = labels.shape
    rng = np.random.default_rng(seed)
    scribble = np.full_like(amap, bg_value)
    extension = np.full_like(amap, bg_value)
    for cls in (c for c in np.unique(amap) if c != bg_value):
        regions_map = connected_components(amap == cls, connectivity=2)
        regions = regionprops(regions_map)
        draws = rng.uniform(-1.0, 1.0, (len(regions), 2))
        for i, region in enumerate(regions):
            if region.area < min_region_area:
                continue
            y0, x0, y1, x1 = region.bbox
            path = _longest_skeleton_path(np.pad(regions_map[y0:y1, x0:x1] == region.label, 1)) - 1 + (y0, x0)
            n = len(path)
            ends = end_jitter * np.sign(draws[i]) * (0.5 + 0.5 * np.abs(draws[i]))
            steps = np.rint(np.abs(ends) * n / 2).astype(int)
            k = min(n - 1, max(2, n // 4))
            for end, add, tip, back in ((ends[0], steps[0], path[0], path[min(k, n - 1)]),
                                        (ends[1], steps[1], path[-1], path[max(n - 1 - k, 0)])):
                if end > 0 and add > 0 and n >= 2:
                    direction = (tip - back).astype(np.float64)
                    direction /= np.abs(direction).max()  # one px per step along the major axis
                    q = np.rint(tip + np.outer(np.arange(1, add + 1), direction)).astype(np.int64)
                    q = q[(q[:, 0] >= 0) & (q[:, 0] < h) & (q[:, 1] >= 0) & (q[:, 1] < w)]
                    extension[q[:, 0], q[:, 1]] = cls
            lo, hi = (steps[0] if ends[0] < 0 else 0), n - (steps[1] if ends[1] < 0 else 0)
            path = path[lo:hi] if hi > lo else path[n // 2:n // 2 + 1]
            scribble[path[:, 0], path[:, 1]] = cls
    scribble = ensure_min_points_per_class(scribble, amap, None, min_points=min_points_per_class, bg_value=bg_value)
    free = (scribble == bg_value) & (extension != bg_value)
    if test_mask is not None:
        free &= ~np.asarray(test_mask, dtype=bool)
    if valid_mask is not None:
        free &= np.asarray(valid_mask, dtype=bool)
    scribble[free] = extension[free]
    return scribble


def _longest_skeleton_path(mask):
    """Pixels (row, col) of the longest path of a region's skeleton (its largest 8-connected piece): double-sweep
    BFS over the skeleton graph; a region without skeleton gives its first pixel."""
    skeleton = skeletonize(mask)
    if not skeleton.any():
        return np.argwhere(mask)[:1]
    pieces = connected_components(skeleton, connectivity=2)
    if pieces.max() > 1:
        skeleton = pieces == np.argmax(np.bincount(pieces.ravel())[1:]) + 1
    pts = [tuple(q) for q in np.argwhere(skeleton)]
    index = {q: i for i, q in enumerate(pts)}

    def bfs(start):
        parent, queue, last = {start: None}, deque([start]), start
        while queue:
            u = queue.popleft()
            last = u
            y, x = pts[u]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    v = index.get((y + dy, x + dx))
                    if v is not None and v not in parent:
                        parent[v] = u
                        queue.append(v)
        return last, parent

    a, _ = bfs(0)
    b, parent = bfs(a)
    path = []
    while b is not None:
        path.append(pts[b])
        b = parent[b]
    return np.array(path)


def _mask_bbox(mask):
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return slice(0, 0), slice(0, 0)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0) + 1
    return slice(y_min, y_max), slice(x_min, x_max)


def _get_longest_path_midpoint(binary_mask):
    skeleton = skeletonize(np.ascontiguousarray(binary_mask))
    return _longest_path_midpoint_from_skeleton(skeleton, fallback_mask=binary_mask)


def _longest_path_midpoint_from_skeleton(skeleton, fallback_mask=None):
    coords = np.argwhere(skeleton)

    if len(coords) == 0:
        if fallback_mask is None:
            return None
        fallback = np.argwhere(fallback_mask)
        if len(fallback) == 0:
            return None
        return tuple(np.round(np.mean(fallback, axis=0)).astype(int))
    if len(coords) == 1:
        return int(coords[0][0]), int(coords[0][1])

    sk_comp, sk_count = connected_components(skeleton, connectivity=2, return_num=True)
    if sk_count > 1:
        sizes = np.bincount(sk_comp.ravel())[1:]
        best_id = int(np.argmax(sizes)) + 1
        coords = np.argwhere(sk_comp == best_id)
        if len(coords) == 1:
            return int(coords[0][0]), int(coords[0][1])

    coord_to_idx = {tuple(coord): idx for idx, coord in enumerate(coords)}
    idx_to_coord = {idx: tuple(coord) for idx, coord in enumerate(coords)}
    graph = {idx: [] for idx in range(len(coords))}
    directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    for coord in coords:
        idx = coord_to_idx[tuple(coord)]
        for dy, dx in directions:
            neighbor = (coord[0] + dy, coord[1] + dx)
            if neighbor in coord_to_idx:
                graph[idx].append(coord_to_idx[neighbor])

    def bfs(start_idx):
        queue = deque([start_idx])
        parent = {start_idx: None}
        depth = {start_idx: 0}
        farthest = start_idx

        while queue:
            node = queue.popleft()
            if depth[node] > depth[farthest]:
                farthest = node
            for neighbor in graph[node]:
                if neighbor not in parent:
                    parent[neighbor] = node
                    depth[neighbor] = depth[node] + 1
                    queue.append(neighbor)

        return farthest, parent

    def trace_path(parent, end_idx):
        path = []
        node = end_idx
        while node is not None:
            path.append(node)
            node = parent[node]
        return path[::-1]

    end_a, _ = bfs(0)
    end_b, parent = bfs(end_a)
    path = trace_path(parent, end_b)
    return idx_to_coord[path[len(path) // 2]]


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from data.utils.demo_matrix import build_demo_label_matrix

    print("Generating shared demo matrix and extracting weak annotations...")
    labels = build_demo_label_matrix()
    scribble_labels = generate_scribble_level_labels(labels, bg_value=0)
    point_labels = generate_point_level_labels(labels, bg_value=0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(labels, cmap="viridis", origin="upper")
    axes[0].set_title("Dense labels")

    axes[1].imshow(labels, cmap="viridis", origin="upper", alpha=0.2)
    for cls, color in [(1, "red"), (2, "magenta"), (3, "cyan"), (4, "orange")]:
        y, x = np.where(scribble_labels == cls)
        if len(x) > 0:
            axes[1].scatter(x, y, c=color, s=5, label=f"Class {cls}")
    axes[1].set_title("Scribble labels")
    axes[1].legend(loc="upper right")

    axes[2].imshow(labels, cmap="viridis", origin="upper", alpha=0.2)
    for cls, color in [(1, "red"), (2, "magenta"), (3, "cyan"), (4, "orange")]:
        y, x = np.where(point_labels == cls)
        if len(x) > 0:
            axes[2].scatter(x, y, c=color, marker="*", s=220, edgecolor="white",
                            linewidths=1.2, label=f"Class {cls}")
    axes[2].set_title("Point labels")
    axes[2].legend(loc="upper right")

    for ax in axes:
        ax.set_xlim(0, labels.shape[1] - 1)
        ax.set_ylim(labels.shape[0] - 1, 0)
        ax.set_xlabel("X Pixel")
        ax.set_ylabel("Y Pixel")

    plt.tight_layout()
    plt.show()
