"""Generate inaccurate weak labels of the annotated set A (scheme of 2026-12-16).

``generate_inaccurate_labels`` gives the symmetric and asymmetric noise (drawn as the 2026-10 data by
``legacy_class_noise``), the boundary noise (``boundary_noise_labels``) and the stacked mixed noise
(``stacked_mixed_noise``). ``_symmetric_noise_values`` / ``_asymmetric_noise_values`` stay available
for the verification scripts.
"""

from __future__ import annotations

import os

import numpy as np
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    label as connected_components,
)
from scipy.spatial.distance import cdist

from data.utils.progress import progress


# Holes smaller than this (pixels) neither narrow an object nor grow.
SMALL_HOLE_AREA = 64


def generate_inaccurate_labels(
    hsi_data,
    label_matrix,
    annotated_mask,
    *,
    class_noise_seed,
    boundary_seed,
    test_mask=None,
    valid_mask=None,
    noise_ratio=0.40,
    boundary_move=0.5,
    smooth_sigma=3.0,
    bg_value=0,
    asym_chunk_size=200000,
    n_jobs=1,
    show_progress=True,
):
    """Inaccurate labels of the annotated set A (``annotated_mask``; clean labels on A, ``bg_value`` elsewhere).

    Returns ``(maps, stats)``; ``maps`` holds the four weak labels and the mixed map's noise-type mask:
      symmetric_noise_labels / asymmetric_noise_labels: int(noise_ratio |A|) A pixels flipped to a uniformly
        drawn other class / to the class of the nearest other-class spectral centroid (centroids from A), drawn
        exactly as the 2026-10 data (``legacy_class_noise``, ``class_noise_seed``);
      boundary_noise_labels: random outward / inward moves of A part boundaries along the local normal until
        noise_ratio |A| pixels differ from A (``boundary_noise_labels``, ``boundary_seed``);
      inaccurate_labels (mixed): that boundary noise, then noise_ratio of all its labels flipped, half
        symmetric, half asymmetric (``stacked_mixed_noise``);
      noise_type_mask: 0 clean, 1 symmetric, 2 asymmetric, 3 boundary (of the mixed map).
    Pixels in ``test_mask`` never carry a label; boundary moves only reach ``valid_mask`` pixels.
    """
    from data.weak_label_gen.legacy_class_noise import legacy_class_noise

    hsi_data = np.asarray(hsi_data)
    labels = np.asarray(label_matrix)
    annotated = np.asarray(annotated_mask, dtype=bool)
    if hsi_data.ndim != 3 or hsi_data.shape[:2] != labels.shape or annotated.shape != labels.shape:
        raise ValueError(
            f"Shape mismatch: hsi {hsi_data.shape}, labels {labels.shape}, annotated {annotated.shape}."
        )
    if not 0 <= float(noise_ratio) <= 1:
        raise ValueError(f"noise_ratio must be between 0 and 1, got {noise_ratio}.")
    test = np.zeros(labels.shape, bool) if test_mask is None else np.asarray(test_mask, dtype=bool)
    valid = np.ones(labels.shape, bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if np.any(annotated & test):
        raise ValueError("The annotated set overlaps the test pixels.")
    annotated_labels = np.where(annotated, labels, bg_value)
    symmetric, asymmetric = legacy_class_noise(
        hsi_data,
        annotated_labels,
        class_noise_seed,
        noise_ratio=noise_ratio,
        bg_value=bg_value,
        asym_chunk_size=asym_chunk_size,
        n_jobs=n_jobs,
        show_progress=show_progress,
    )
    boundary, boundary_stats = boundary_noise_labels(
        labels, annotated, test, valid, boundary_seed, rate=noise_ratio, move=boundary_move,
        smooth_sigma=smooth_sigma, bg_value=bg_value,
    )
    mixed, noise_type, mixed_stats = stacked_mixed_noise(
        labels, annotated, boundary, hsi_data.reshape(-1, hsi_data.shape[2]), boundary_seed,
        rate=noise_ratio, bg_value=bg_value,
    )
    maps = {
        "inaccurate_labels": mixed,
        "noise_type_mask": noise_type,
        "symmetric_noise_labels": symmetric,
        "asymmetric_noise_labels": asymmetric,
        "boundary_noise_labels": boundary,
    }
    return maps, {"boundary": boundary_stats, "mixed": mixed_stats}


def boundary_noise_labels(label_matrix, annotated_mask, test_mask, valid_mask, seed, rate=0.40, move=0.5,
                          smooth_sigma=3.0, bg_value=0):
    """Boundary noise on A: random outward / inward moves along the local boundary normal.

    Works on the A map (clean labels on A, ``bg_value`` elsewhere) with the boundary geometry
    (``_prepare_boundary_geometry``) and the smooth random field (``_width_scaled_field``, numpy's global
    generator seeded with ``seed``). Each crack is driven by one A part (8-connected piece of one class;
    part vs background: the part; between two parts: the higher label). Per part, the field's first
    component at the part's edge pixels loses its least-squares fit a + b y + c x (whole-part swelling,
    shrinking or shift) and is standardised over the part: z. The driving part's boundary moves by
    d = move x local width x clip(z, -1, 1) along the normal (local width = 2 min(own, across half-width) - 1;
    d > 0 grows, d < 0 recedes), so a part grows in some stretches and recedes in others. A pixel takes the
    label across when the whole pixel lies in the moved band (dist + 0.5 < |d|) and its neighbour one step
    towards its boundary pixel changed too. With move = 0.5 no part loses its centre line, and 1-2 px wide
    parts do not change. Parts change in random order (``seed``) until a share ``rate`` of |A| pixels
    differs from A (added and removed pixels both count, after the test mask); the last part's move is
    scaled down by bisection. Moves only reach ``valid_mask`` pixels; ``test_mask`` pixels are set to
    ``bg_value`` afterwards. Returns the label map and stats.
    """
    from skimage.measure import label as sk_label

    labels = np.asarray(label_matrix)
    annotated = np.asarray(annotated_mask, dtype=bool)
    h, w = labels.shape
    amap = np.where(annotated, labels, bg_value)
    flat_amap = amap.reshape(-1)
    test_flat = np.asarray(test_mask, dtype=bool).reshape(-1)
    valid_flat = np.asarray(valid_mask, dtype=bool).reshape(-1)
    n_a = int(np.count_nonzero(annotated))
    g = _prepare_boundary_geometry(amap, bg_value=bg_value) if n_a else None
    if g is None or rate <= 0:
        out = amap.copy()
        out.reshape(-1)[test_flat] = bg_value
        return out, {"changed": float(np.count_nonzero(out != amap) / max(n_a, 1)), "parts_moved": 0.0, "amplitude": 0.0}
    np.random.seed(seed)
    field = _width_scaled_field(labels.shape, g["edge_pixels"], g["wobble_width"], smooth_sigma)[0].reshape(-1)
    across, across_index, dist = g["across"].reshape(-1), g["across_index"].reshape(-1), g["dist"].reshape(-1)
    width = (2.0 * np.minimum(g["hw_own"], g["hw_across"]) - 1.0).reshape(-1)
    idx = np.flatnonzero((dist + 0.5 < move * width) & (across != flat_amap) & ~g["small_hole"].reshape(-1)
                         & valid_flat & valid_flat[across_index])
    edge = g["edge"].reshape(-1)[idx]
    del g
    new = across[idx]
    up = new > flat_amap[idx]  # the part across drives the crack: the pixel changes when that part grows
    drv = np.where(up, across_index[idx], edge)  # the driving part's edge pixel at the crack
    comp = sk_label(np.where(amap == bg_value, 0, amap), connectivity=2).reshape(-1)
    unit = comp[drv]
    n_c = int(comp.max()) + 1
    e = np.unique(drv)  # per part: field at its driving edge pixels minus a + b y + c x, standardised
    c = comp[e]
    cnt = np.maximum(np.bincount(c, minlength=n_c), 1).astype(np.float64)
    ey, ex = np.divmod(e, w)
    yc, xc = ey - (np.bincount(c, ey, n_c) / cnt)[c], ex - (np.bincount(c, ex, n_c) / cnt)[c]
    s = field[e].astype(np.float64)
    r = s - (np.bincount(c, s, n_c) / cnt)[c]
    gram = np.stack([np.bincount(c, yc * yc, n_c), np.bincount(c, yc * xc, n_c),
                     np.bincount(c, yc * xc, n_c), np.bincount(c, xc * xc, n_c)], 1).reshape(-1, 2, 2)
    rhs = np.stack([np.bincount(c, yc * r, n_c), np.bincount(c, xc * r, n_c)], 1)[..., None]
    beta = (np.linalg.pinv(gram, rcond=1e-6) @ rhs)[..., 0]  # pinv: lines and single pixels
    r = r - beta[c, 0] * yc - beta[c, 1] * xc
    sd = np.sqrt(np.bincount(c, r * r, n_c) / cnt)[c]
    z = np.zeros(h * w)
    z[e] = np.where(sd > 1e-6, r / np.maximum(sd, 1e-12), 0.0)
    shift = move * width[idx] * np.clip(z[drv], -1.0, 1.0)
    shift = np.where(up, shift, -shift)  # > 0: the boundary moves across the pixel
    reach = dist[idx] + 0.5  # the whole pixel must lie in the moved band
    py, px = np.divmod(idx, w)
    dy, dx = edge // w - py, edge % w - px
    step = np.maximum(np.maximum(np.abs(dy), np.abs(dx)), 1)
    parent = (py + np.rint(dy / step).astype(np.int64)) * w + px + np.rint(dx / step).astype(np.int64)
    root = (dy == 0) & (dx == 0)  # the edge pixels themselves
    pos = np.full(h * w, -1, np.int64)
    pos[idx] = np.arange(len(idx))
    ppos = pos[parent]
    del pos

    def draw(scale):  # move scale, scalar or one per candidate pixel (0 = no move, 1 = full)
        hit = reach < scale * shift
        flip = hit & root
        for _ in range(4096):  # continuous sweep outward from the boundary
            nxt = hit & (root | np.where(ppos >= 0, flip[np.maximum(ppos, 0)], False))
            if np.array_equal(nxt, flip):
                break
            flip = nxt
        out = flat_amap.copy()
        out[idx[flip]] = new[flip]
        out[test_flat] = bg_value
        return out

    def changed(out):
        return np.count_nonzero(out != flat_amap) / n_a

    full = draw(1.0)
    units = np.unique(comp[flat_amap != bg_value])
    cnt_u = np.bincount(unit[full[idx] != flat_amap[idx]], minlength=n_c)
    order = np.random.default_rng(seed).permutation(units)
    j = int(np.searchsorted(np.cumsum(cnt_u[order]), rate * n_a))
    amp, moved_share = 1.0, 1.0
    if j < len(order):  # else the budget is out of reach: every part changes
        selected = np.zeros(n_c, bool)
        selected[order[:j]] = True
        base, last = np.where(selected[unit], 1.0, 0.0), unit == order[j]
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if changed(draw(np.where(last, mid, base))) < rate else (lo, mid)
        amp = np.where(last, hi, base)
        moved_share = (j + 1) / len(units)
    out = draw(amp)
    stats = {"changed": float(changed(out)), "parts_moved": float(moved_share), "amplitude": float(np.max(amp))}
    return out.reshape(h, w), stats


def stacked_mixed_noise(label_matrix, annotated_mask, boundary_labels, flat_hsi, seed, rate=0.40, bg_value=0):
    """Mixed noise: the boundary noise ``boundary_labels``, then class noise on top.

    A share ``rate`` of all labels of the boundary map (A labels and labels the boundary added or
    changed alike) is flipped (``default_rng([seed, 12])``), half symmetric (a uniformly drawn other
    class), half asymmetric (the class of the nearest other-class centroid of the pixel's spectrum in
    ``flat_hsi``, centroids from the clean labels of A), away from the label the pixel carries.
    Returns the label map, the noise-type map (0 clean, 1 symmetric, 2 asymmetric, 3 boundary only; a
    boundary pixel flipped again counts as 1 / 2) and stats.
    """
    labels = np.asarray(label_matrix)
    annotated = np.asarray(annotated_mask, dtype=bool)
    shape = labels.shape
    amap = np.where(annotated, labels, bg_value).reshape(-1)
    out = np.asarray(boundary_labels).reshape(-1).copy()
    kind = np.where(out != amap, 3, 0).astype(np.uint8)
    classes = np.unique(amap[amap != bg_value])
    if len(classes) < 2:
        return out.reshape(shape), kind.reshape(shape), {"class_flipped": 0.0}
    carried = out.copy()
    labelled = np.flatnonzero(out != bg_value)
    rng = np.random.default_rng([int(seed), 12])
    flip = rng.permutation(labelled)[:int(round(rate * len(labelled)))]
    sym_idx, asym_idx = flip[:len(flip) // 2], flip[len(flip) // 2:]
    for cls in classes:  # symmetric
        k = sym_idx[carried[sym_idx] == cls]
        out[k] = rng.choice(classes[classes != cls], len(k))
    centroids = np.stack([flat_hsi[np.flatnonzero(amap == cls)].astype(np.float64).mean(0) for cls in classes])
    for start in range(0, len(asym_idx), 20000):  # asymmetric
        k = asym_idx[start:start + 20000]
        d = ((flat_hsi[k].astype(np.float64)[:, None, :] - centroids[None]) ** 2).sum(-1)
        d[np.arange(len(k)), np.searchsorted(classes, carried[k])] = np.inf
        out[k] = classes[d.argmin(1)]
    kind[sym_idx], kind[asym_idx] = 1, 2
    n_a = max(int(annotated.sum()), 1)
    stats = {
        "changed": float(np.count_nonzero(out != amap) / n_a),
        "boundary_changed": float(np.count_nonzero(carried != amap) / n_a),
        "class_flipped": float(len(flip) / max(len(labelled), 1)),
    }
    return out.reshape(shape), kind.reshape(shape), stats


def _upsample_2d(coarse, target_shape):
    """Bilinearly upsample a 2D array ``coarse`` to ``target_shape``."""
    ch, cw = coarse.shape
    h, w = target_shape
    if (ch, cw) == (h, w):
        return coarse.astype(np.float32, copy=False)
    ys = np.linspace(0.0, ch - 1.0, h, dtype=np.float32)
    xs = np.linspace(0.0, cw - 1.0, w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, ch - 1)
    x1 = np.minimum(x0 + 1, cw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    interp_y = coarse[y0] * (1.0 - wy) + coarse[y1] * wy
    return (interp_y[:, x0] * (1.0 - wx) + interp_y[:, x1] * wx).astype(np.float32, copy=False)


def _smooth_noise_2d(shape, sigma):
    """Zero-mean, unit-std 2D Gaussian-smoothed random field of exact ``shape``."""
    h, w = shape
    sigma = max(float(sigma), 0.5)
    if sigma <= 8.0:
        layer = gaussian_filter(
            np.random.standard_normal(shape).astype(np.float32),
            sigma=sigma,
        )
        layer = layer - float(layer.mean())
        std = max(float(layer.std()), 1e-6)
        return (layer / std).astype(np.float32, copy=False)

    ds = max(1, int(np.floor(sigma / 4.0)))
    ch = max(4, (h + ds - 1) // ds + 1)
    cw = max(4, (w + ds - 1) // ds + 1)
    coarse = gaussian_filter(
        np.random.standard_normal((ch, cw)).astype(np.float32),
        sigma=sigma / ds,
    )
    coarse = coarse - float(coarse.mean())
    std = max(float(coarse.std()), 1e-6)
    coarse = coarse / std
    return _upsample_2d(coarse, shape)


def _small_interior_hole_mask(outside_mask):
    """Return a boolean mask of true interior holes smaller than ``SMALL_HOLE_AREA``."""
    holes, count = connected_components(outside_mask)
    if count <= 0:
        return np.zeros(outside_mask.shape, dtype=bool)
    sizes = np.bincount(holes.ravel(), minlength=count + 1)
    is_small_hole = sizes < SMALL_HOLE_AREA
    is_small_hole[0] = False
    for border in (holes[0, :], holes[-1, :], holes[:, 0], holes[:, -1]):
        is_small_hole[border] = False
    if not np.any(is_small_hole):
        return np.zeros(outside_mask.shape, dtype=bool)
    return is_small_hole[holes]


def _edge_pixels(labels):
    """Pixels with a 4-neighbour of another label, and the offset to one such neighbour."""
    h, w = labels.shape
    off_y = np.zeros((h, w), dtype=np.int8)
    off_x = np.zeros((h, w), dtype=np.int8)
    is_edge = np.zeros((h, w), dtype=bool)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        here = (slice(max(-dy, 0), h - max(dy, 0)), slice(max(-dx, 0), w - max(dx, 0)))
        there = (slice(max(dy, 0), h - max(-dy, 0)), slice(max(dx, 0), w - max(-dx, 0)))
        new = (labels[here] != labels[there]) & ~is_edge[here]
        is_edge[here] |= new
        off_y[here][new] = dy
        off_x[here][new] = dx
    return is_edge, off_y, off_x


def _local_halfwidth(labels, d0, bg_value=0, max_hw=128.0):
    """Local half-width of every labelled region: the radius of the largest disk
    inside the region that covers the pixel (local thickness / 2), from ``d0``,
    the distance to the nearest edge pixel.  Radii grow geometrically (x1.4);
    background gets ``inf``.  A final 3-step max-propagation within each class
    gives one- to three-pixel staircase jags the width of the part they belong to."""
    h, w = labels.shape
    fg = labels != bg_value
    hw = np.where(fg, 1.0, np.inf).astype(np.float32)
    max_r = min(float(d0[fg].max()), float(max_hw)) if np.any(fg) else 0.0
    radii = []
    r = 1.0
    while r <= max_r:
        radii.append(r)
        r = max(r + 1.0, float(np.floor(r * 1.4)))

    def cover(radius):
        centres = fg & (d0 >= radius)
        return (distance_transform_edt(~centres) <= radius) & fg if np.any(centres) else None

    if radii:
        with ThreadPoolExecutor(max_workers=min(len(radii), os.cpu_count() or 1)) as pool:
            for radius, mask in zip(radii, pool.map(cover, radii)):
                if mask is not None:
                    hw[mask] = radius + 1.0
    for _ in range(3):
        nxt = hw.copy()
        for a, b in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                     ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            same = fg[a] & (labels[a] == labels[b])
            nxt[a] = np.where(same, np.maximum(nxt[a], hw[b]), nxt[a])
            nxt[b] = np.where(same, np.maximum(nxt[b], hw[a]), nxt[b])
        hw = nxt
    return hw


def _estimate_local_halfwidth(labels, bg_value=0, max_hw=128.0):
    """Distance to the nearest edge pixel (+1) and local half-width (see ``_local_halfwidth``)."""
    is_edge, _, _ = _edge_pixels(labels)
    d0 = distance_transform_edt(~is_edge).astype(np.float32) if np.any(is_edge) else np.full(labels.shape, float(max(labels.shape)), np.float32)
    return d0 + 1.0, _local_halfwidth(labels, d0, bg_value=bg_value, max_hw=max_hw)


def _interior_halfwidth(labels, halfwidth, bg_value=0):
    """Half-width of the object interior next to each pixel, for the wobble
    scale at a boundary point (the narrower of its two regions).

    The local half-width ``halfwidth`` drops at corners and staircase jags of
    a wide object (the inscribed disks do not reach them).  Here a pixel takes
    the largest half-width ``h`` found in its own region within ``h / 2``
    (one pass per distinct half-width value), which covers the corner of a rectangle
    (``0.41 h`` from its inscribed disk) but does not let a wide region lend
    its width to a narrow part further away.  Background stays ``inf``."""
    fg = labels != bg_value
    out = np.where(fg, halfwidth, np.inf).astype(np.float32)
    for h in np.unique(halfwidth[fg & (halfwidth >= 2.0)]):
        centres = fg & (halfwidth >= h)
        d, (iy, ix) = distance_transform_edt(~centres, return_indices=True)
        reach = fg & (d <= 0.5 * h) & (labels[iy, ix] == labels)
        out[reach] = np.maximum(out[reach], h)
    return out


def _prepare_boundary_geometry(labels, bg_value=0, max_hw=128.0):
    """Boundary geometry of the label map (independent of the random draw).

    For every pixel: its nearest edge pixel ``edge`` (flat index), the
    distance ``dist`` to the boundary there (the crack between two pixels of
    different labels), the boundary's unit normal ``n`` there, pointing into
    the pixel's side, the label ``across`` the boundary, and
    the local half-widths of its own region and of the region across.  Small
    interior holes are filled first, so they neither narrow an object nor act
    as a boundary.  One EDT with nearest-edge indices plus the half-width
    radii; no per-class passes."""
    small_hole = _small_interior_hole_mask(labels == bg_value)
    filled = labels
    if np.any(small_hole):
        iy, ix = distance_transform_edt(small_hole, return_distances=False, return_indices=True)
        filled = labels.copy()
        filled[small_hole] = labels[iy[small_hole], ix[small_hole]]

    is_edge, off_y, off_x = _edge_pixels(filled)
    if not np.any(is_edge):
        return None
    d0, (ey, ex) = distance_transform_edt(~is_edge, return_indices=True)
    halfwidth = _local_halfwidth(filled, d0.astype(np.float32), bg_value=bg_value, max_hw=max_hw)
    interior = _interior_halfwidth(filled, halfwidth, bg_value=bg_value)

    # Nearest edge pixel e (own side); the boundary point is half a pixel
    # beyond it, towards its neighbour of another label.
    ay = ey + off_y[ey, ex]
    ax = ex + off_x[ey, ex]
    across = filled[ay, ax]
    dist = np.hypot(ey + 0.5 * off_y[ey, ex] - np.arange(labels.shape[0])[:, None],
                    ex + 0.5 * off_x[ey, ex] - np.arange(labels.shape[1])[None, :])
    # One normal per boundary point, shared by both sides: the crack
    # direction oriented towards the higher label (a convention; the
    # displacement field is isotropic), averaged along the boundary so the
    # pixel staircase of a slanted edge gives the edge's own normal.
    edge_across = filled[np.clip(np.arange(labels.shape[0])[:, None] + off_y, 0, labels.shape[0] - 1),
                         np.clip(np.arange(labels.shape[1])[None, :] + off_x, 0, labels.shape[1] - 1)]
    toward_higher = np.where(filled > edge_across, -1.0, 1.0) * is_edge
    sy = gaussian_filter((toward_higher * off_y).astype(np.float32), sigma=1.5)
    sx = gaussian_filter((toward_higher * off_x).astype(np.float32), sigma=1.5)
    sn = np.maximum(np.hypot(sy, sx), 1e-6)
    # Unit normal from the boundary into each pixel's own side.
    side = np.where(filled > across, 1.0, -1.0).astype(np.float32)
    ny = side * (sy / sn)[ey, ex]
    nx = side * (sx / sn)[ey, ex]
    return {
        "edge": (ey * labels.shape[1] + ex).astype(np.int64),
        "edge_pixels": np.flatnonzero(is_edge),
        "across_index": (ay * labels.shape[1] + ax).astype(np.int64),
        "dist": dist.astype(np.float32),
        "ny": ny.astype(np.float32),
        "nx": nx.astype(np.float32),
        "across": across,
        "hw_own": halfwidth,
        "hw_across": halfwidth[ay, ax],
        "wobble_width": np.minimum(interior, interior[ay, ax]),
        "small_hole": small_hole,
    }


def _width_scaled_field(shape, points, width, smooth_sigma):
    """Unit-variance 2D random vector field, evaluated at the flat indices
    ``points``, whose smoothing scale at each point is
    ``max(smooth_sigma, width)``.  Fields at octave scales
    ``smooth_sigma * 2**k`` are drawn once and, per point, the two octaves
    around its scale are blended with weights ``cos``/``sin`` of the
    fractional octave (independent fields, so the variance stays one and the
    field changes continuously with the scale)."""
    base = max(float(smooth_sigma), 0.5)
    scale = np.maximum(width.reshape(-1)[points].astype(np.float64), base)
    octave = np.log2(scale / base)
    lower = np.floor(octave).astype(np.int64)
    frac = octave - lower
    uy = np.zeros(shape, dtype=np.float32)
    ux = np.zeros(shape, dtype=np.float32)
    for k in range(int(lower.max()) + 2 if len(points) else 0):
        weight = np.where(lower == k, np.cos(0.5 * np.pi * frac), 0.0) \
            + np.where(lower == k - 1, np.sin(0.5 * np.pi * frac), 0.0)
        fy = _smooth_noise_2d(shape, base * 2.0 ** k)
        fx = _smooth_noise_2d(shape, base * 2.0 ** k)
        uy.reshape(-1)[points] += weight * fy.reshape(-1)[points]
        ux.reshape(-1)[points] += weight * fx.reshape(-1)[points]
    return uy, ux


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
    centroid_mask=None,
):
    if len(indices) == 0:
        return flat_labels[indices].copy()
    if centroid_mask is not None:
        centroids = np.asarray([
            np.mean(
                flat_hsi[(flat_labels == cls) & centroid_mask]
                if np.any((flat_labels == cls) & centroid_mask)
                else flat_hsi[flat_labels == cls],
                axis=0,
            )
            for cls in classes
        ])
    else:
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


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from data.utils.demo_matrix import build_demo_hsi_cube, build_demo_label_matrix

    labels = build_demo_label_matrix()
    hsi = build_demo_hsi_cube(labels)
    maps, stats = generate_inaccurate_labels(
        hsi, labels, labels != 0, class_noise_seed=42, boundary_seed=43, noise_ratio=0.30, show_progress=False
    )
    print(stats)

    label_cmap = ListedColormap(["#111111", "#e41a1c", "#4daf4a", "#377eb8", "#ff7f00"])
    noise_cmap = ListedColormap(["#111111", "#ffd92f", "#00c5ff", "#d627ff"])
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [(labels, label_cmap, 4, "Clean labels"), (maps["inaccurate_labels"], label_cmap, 4, "Mixed labels"),
              (maps["noise_type_mask"], noise_cmap, 3, "Noise type mask"),
              (maps["boundary_noise_labels"], label_cmap, 4, "Boundary noise only")]
    for ax, (image, cmap, vmax, title) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    plt.show()
