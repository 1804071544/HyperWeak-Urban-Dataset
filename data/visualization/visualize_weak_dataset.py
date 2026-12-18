"""Figures of the generated weak-supervision datasets below ``<dataset root>/<dataset>``.

Paper figures (``--plots``, default; ``paper`` = all), drawn at the printed width
with lettered panels and no suptitle (the caption explains them). Every weak label
of a repeat is made from the clean labels of its annotated set A
(``annotation/<repeat>/annotated_set.tif``), so the weak-label figures compare them
with the clean labels of A, not with the full ground truth, and outline A:

scene        (a) RGB composite, (b) ground truth (Houston: (c) official training /
             test sets).
weak_labels  (Without --zoom: three candidate crops, fig_*_c1..c3.png, coordinates
             in crop_candidates.json; pick one and pass it with --zoom.)
             One crop with the clean labels of A and every kind of weak label:
             incomplete 1% and 10%, mixed inaccurate labels and their noise types,
             points and scribbles; A's boundary drawn on every label panel.
splits       Training / validation / unlabeled / test samples of each --weak-label,
             with the development / test border dashed.
noise_labels One crop with the clean labels of A and each noise type (symmetric,
             asymmetric, boundary, mixed) with A's boundary, and their A -> noisy
             transitions.
repeat_maps  Development / test regions of every repeat (Houston: the point
             labels' training / validation samples, as the split is fixed).
statistics   Training labels per class and setting (mean over repeats).

Check figures (``--plots check`` = all; written to ``<output>/<dataset>/check/``),
with counts and diagnostics for auditing the data:

overview   RGB composite, clean labels, the repeat's dev/test regions and its
           test samples. Non-official datasets: the class-wise block dev/test regions
           of ``annotation/<repeat>/split_region.tif``; for 2026-11 data without it,
           the spatial regions of ``data/split/spatial.py`` (recomputed from the
           ``dev_region`` record of ``weak_metadata.json`` and checked against its
           mask hashes).
           Houston2013/2018: official training labels (dev pool) vs official test
           labels; Houston2018's training crop is placed inside the test scene.
weak       Every weak label of one repeat next to the clean labels of A: incomplete
           rates, mixed and single-type noisy labels (noise rate vs A, as the
           generator counts it), scribbles and points.
split      One weak label and repeat: where the train / val / test (and
           unlabeled_train) samples lie, plus per-class counts.
repeats    One weak label across repeats: dev/test regions with train/val samples
           per repeat, how often each pixel is in the dev region, per-class
           train/val counts per repeat and the overlap of train sets.
zoom       Full-resolution crop: RGB, clean labels of A, regions, every weak label
           (with A's boundary) and the split samples of the chosen weak label
           (``--zoom ROW COL SIZE`` in test-scene pixels; default: the window
           holding most of its samples).
noise      Noisy labels of one repeat: A -> noisy transition matrices (bg = outside
           A) and the noise-type map.
coverage   All weak labels x classes: the smallest train and val count over the
           repeats (0 = a repeat misses that class), read from split_metadata.json.

Output: ``data/visualization/results/<dataset>/fig_<plot>.png`` (paper) and
``.../<dataset>/check/<plot>[_<weak label>][_r<repeat>].png`` (check).

Example:
    python data/visualization/visualize_weak_dataset.py --root <dataset_root> --dataset Pavia_University \
        --weak-label point_labels incomplete_labels_1percent --repeat 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Paper figures: Arial (the sans-serif of the paper's schematic figures) for text and maths.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})
# Sizes are set for the printed figure: a saved figure W inches wide is shown
# PRINT_WIDTH_IN wide in the paper (IEEE double-column width by default), so
# text gets PRINT_FONT_PT * W / PRINT_WIDTH_IN points and gaps scale the same
# way. The suptitle is one step larger, numbers inside heat-map cells smaller.
PRINT_WIDTH_IN = 7.16
PRINT_FONT_PT = 8.0
PRINT_MAX_HEIGHT_IN = 8.5  # taller figures are printed smaller so they fit a page with caption
SUPTITLE_RATIO = 1.25
CELL_TEXT_RATIO = 0.75
PRINT_PANEL_GAP_IN = 0.08   # between panels, as printed
PRINT_LEGEND_GAP_IN = 0.04  # between panels, legends and the suptitle
PRINT_PAD_IN = 0.03         # border around the saved figure
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from data.config import (  # noqa: E402
    ANNOTATED_SET_STEM,
    ANNOTATION_DIR,
    DATASET_METADATA_FILENAME,
    DEFAULT_DATASETS,
    OFFICIAL_TEST_SPLITS,
    SPLIT_METADATA_FILENAME,
    SPLIT_REGION_STEM,
    SplitConfig,
    repeat_dir_name,
    split_index_path,
    splits_dir,
)
from data.split.common import (  # noqa: E402
    WeakLabelSource,
    _primary_image_path,
    _read_tif_label,
    _read_tif_valid_pixel_mask,
    iter_weak_label_sources,
    mask_sha256,
    read_dev_region_record,
)
from data.split.spatial import spatial_dev_test_masks  # noqa: E402
from data.utils.path_config import get_dataset_root, set_data_roots  # noqa: E402

PLOTS = ("overview", "weak", "split", "repeats", "zoom", "noise", "coverage")
SPLITS = ("train", "val", "test", "unlabeled_train")
SPLIT_COLORS = {
    "train": "#1f77b4",
    "val": "#ff7f0e",
    "test": "#2ca02c",
    "unlabeled_train": "#9467bd",
}
# Region codes of the region map.
DEV, TEST, OTHER = 1, 2, 3
# Regions: soft pastel fills, apart from the saturated split and class colours.
REGION_COLORS = {DEV: "#EBCB8B", TEST: "#A3BCD6", OTHER: "#D9D9D9"}
REGION_ALPHA = {DEV: 0.6, TEST: 0.6, OTHER: 0.6}
REGION_EDGE = "#3A3A3A"
NOISE_TYPES = {1: "symmetric", 2: "asymmetric", 3: "boundary"}
NOISE_COLORS = {1: "#d62728", 2: "#9467bd", 3: "#ff7f0e"}
# Rasters with at most this many labelled pixels are drawn as markers, so single
# points stay visible after the display downsampling.
SCATTER_LIMIT = 30000
CLASS_PALETTE = (
    "#e6194b #3cb44b #ffe119 #4363d8 #f58231 #911eb4 #46f0f0 #f032e6 #bcf60c #fabebe "
    "#008080 #e6beff #9a6324 #fffac8 #800000 #aaffc3 #808000 #ffd8b1 #000075 #808080 "
    "#1b9e77 #d95f02 #7570b3 #e7298a #66a61e"
).split()


# ----------------------------------------------------------------------- data
def _frame_offset(path: Path, scene_path: Path) -> tuple[int, int]:
    """(row, col) of ``path``'s pixel (0, 0) inside the scene raster."""
    import rasterio

    if path.resolve() == scene_path.resolve():
        return 0, 0
    with rasterio.open(path) as src, rasterio.open(scene_path) as scene:
        a, s = src.transform, scene.transform
    if a.is_identity or s.is_identity:
        return 0, 0
    return int(round((a.f - s.f) / s.e)), int(round((a.c - s.c) / s.a))


@dataclass
class Repeat:
    index: int
    seed: int


@dataclass
class SplitSamples:
    coords: dict[str, np.ndarray]  # scene-frame (row, col)
    labels: dict[str, np.ndarray]
    counts: dict[str, dict[int, int]]


@dataclass
class DatasetView:
    name: str
    dataset_dir: Path
    max_display: int
    check_regions: bool = True
    _cache: dict = field(default_factory=dict)

    # -- frames -----------------------------------------------------------
    @cached_property
    def official(self) -> bool:
        return self.name in OFFICIAL_TEST_SPLITS

    @cached_property
    def scene_path(self) -> Path:
        if self.official:
            return self.dataset_dir / OFFICIAL_TEST_SPLITS[self.name][0]
        return _primary_image_path(self.dataset_dir)

    @cached_property
    def train_image_path(self) -> Path:
        return _primary_image_path(self.dataset_dir)

    @cached_property
    def scene_shape(self) -> tuple[int, int]:
        import rasterio

        with rasterio.open(self.scene_path) as src:
            return src.height, src.width

    @cached_property
    def factor(self) -> int:
        return max(1, math.ceil(max(self.scene_shape) / self.max_display))

    @cached_property
    def display_shape(self) -> tuple[int, int]:
        h, w = self.scene_shape
        return -(-h // self.factor), -(-w // self.factor)

    @cached_property
    def aspect(self) -> float:
        h, w = self.display_shape
        return w / h

    def offset_of(self, path: Path) -> tuple[int, int]:
        key = ("offset", str(path))
        if key not in self._cache:
            self._cache[key] = _frame_offset(path, self.scene_path)
        return self._cache[key]

    @cached_property
    def train_offset(self) -> tuple[int, int]:
        return self.offset_of(self.train_image_path)

    def to_scene(self, raster: np.ndarray, offset: tuple[int, int] | None = None) -> np.ndarray:
        """Place a training-frame raster inside the scene frame."""
        offset = self.train_offset if offset is None else offset
        if raster.shape == self.scene_shape and offset == (0, 0):
            return raster
        out = np.zeros(self.scene_shape, dtype=raster.dtype)
        r, c = offset
        out[r:r + raster.shape[0], c:c + raster.shape[1]] = raster
        return out

    # -- metadata -----------------------------------------------------------
    @cached_property
    def metadata(self) -> dict:
        path = self.dataset_dir / DATASET_METADATA_FILENAME
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    @cached_property
    def class_names(self) -> dict[int, str]:
        path = self.dataset_dir / "clean_labels" / "label_mapping.json"
        if not path.is_file():
            return {}
        mapping = json.loads(path.read_text(encoding="utf-8"))
        return {int(item["label"]): str(item["land_cover"]) for item in mapping.get("labels", [])}

    @cached_property
    def clean_train(self) -> np.ndarray:
        """Clean labels in the training frame (official training labels for Houston)."""
        return _read_tif_label(self.dataset_dir / "clean_labels" / "labels.tif")

    @cached_property
    def test_label_scene(self) -> np.ndarray | None:
        if not self.official:
            return None
        return _read_tif_label(self.dataset_dir / OFFICIAL_TEST_SPLITS[self.name][1])

    @cached_property
    def classes(self) -> list[int]:
        values = set(np.unique(self.clean_train).tolist())
        if self.test_label_scene is not None:
            values |= set(np.unique(self.test_label_scene).tolist())
        return sorted(int(v) for v in values if v != 0)

    def class_name(self, cls: int) -> str:
        return f"{cls} {self.class_names.get(cls, '')}".strip()

    @cached_property
    def cmap(self) -> tuple[ListedColormap, BoundaryNorm]:
        top = max(self.classes + [1])
        colors = [(0, 0, 0, 0)] + [CLASS_PALETTE[(i - 1) % len(CLASS_PALETTE)] for i in range(1, top + 1)]
        cmap = ListedColormap(colors)
        return cmap, BoundaryNorm(np.arange(-0.5, top + 1.5), cmap.N)

    def class_color(self, cls: int):
        return CLASS_PALETTE[(cls - 1) % len(CLASS_PALETTE)]

    # -- weak labels and repeats ------------------------------------------
    @cached_property
    def sources(self) -> list[WeakLabelSource]:
        order = {"incomplete_labels": 0, "inaccurate_labels": 1, "inexact_labels": 2}

        def key(source: WeakLabelSource):
            rate = 0.0
            if source.name.startswith("incomplete_labels_") and source.name.endswith("percent"):
                rate = float(source.name[len("incomplete_labels_"):-len("percent")].replace("p", "."))
            return order.get(source.weak_type, 9), rate, source.name != "inaccurate_labels", source.name

        return sorted(iter_weak_label_sources(self.dataset_dir), key=key)

    def source(self, name: str) -> WeakLabelSource:
        for source in self.sources:
            if source.name == name:
                return source
        raise SystemExit(f"{self.name}: no weak label {name!r}; have {[s.name for s in self.sources]}.")

    @cached_property
    def repeats(self) -> list[Repeat]:
        for source in self.sources:
            manifest = splits_dir(source.weak_dir, source.name) / "manifest.json"
            if manifest.is_file():
                data = json.loads(manifest.read_text(encoding="utf-8"))
                return [Repeat(int(r["repeat_index"]), int(r["seed"])) for r in data["repeats"]]
        return [Repeat(i, s) for i, s in enumerate(SplitConfig().repeat_seeds())]

    def repeat(self, index: int) -> Repeat:
        for rep in self.repeats:
            if rep.index == index:
                return rep
        raise SystemExit(f"{self.name}: no repeat {index}; have {[r.index for r in self.repeats]}.")

    def repeat_dir(self, source: WeakLabelSource, rep: Repeat) -> Path:
        return splits_dir(source.weak_dir, source.name) / repeat_dir_name(rep.index, rep.seed)

    def weak_label_scene(self, source: WeakLabelSource, rep: Repeat) -> np.ndarray:
        key = ("weak", source.weak_type, source.name, rep.index)
        if key not in self._cache:
            self._cache[key] = self.to_scene(source.read_label(rep.index, rep.seed))
        return self._cache[key]

    def split_metadata(self, source: WeakLabelSource, rep: Repeat) -> dict:
        path = self.repeat_dir(source, rep) / SPLIT_METADATA_FILENAME
        if not path.is_file():
            raise SystemExit(f"Missing {path}; run data/generate_splits.py first.")
        return json.loads(path.read_text(encoding="utf-8"))

    def samples(self, source: WeakLabelSource, rep: Repeat) -> SplitSamples:
        key = ("samples", source.weak_type, source.name, rep.index)
        if key in self._cache:
            return self._cache[key]
        metadata = self.split_metadata(source, rep)
        root = get_dataset_root()
        coords, labels, counts = {}, {}, {}
        for split in SPLITS:
            path = split_index_path(self.repeat_dir(source, rep), split)
            if not path.is_file():
                continue
            with np.load(path) as data:
                xy = np.asarray(data["coords"], dtype=np.int64).reshape(-1, 2)
                lab = np.asarray(data["labels"]) if "labels" in data else None
            image = metadata.get("split_image_paths", {}).get(split)
            offset = self.offset_of(root / image) if image else self.train_offset
            xy = xy + np.asarray(offset)
            if lab is None:
                label_path = metadata.get("split_label_paths", {}).get(split)
                raster = self.to_scene(_read_tif_label(root / label_path), offset) if label_path else None
                lab = raster[xy[:, 0], xy[:, 1]] if raster is not None else np.zeros(len(xy), np.int64)
            coords[split], labels[split] = xy, lab.astype(np.int64)
            values, n = np.unique(lab, return_counts=True)
            counts[split] = {int(v): int(c) for v, c in zip(values, n)}
        self._cache[key] = SplitSamples(coords, labels, counts)
        return self._cache[key]

    # -- regions -------------------------------------------------------------
    @cached_property
    def valid_mask(self) -> np.ndarray:
        print(f"[{self.name}] reading the image validity mask ...")
        return _read_tif_valid_pixel_mask(self.train_image_path)

    @cached_property
    def dev_record(self) -> dict | None:
        for weak_type in ("incomplete_labels", "inaccurate_labels", "inexact_labels"):
            record = read_dev_region_record(self.dataset_dir / weak_type)
            if record:
                return record
        return None

    def annotation_dir(self, rep: Repeat) -> Path:
        return self.dataset_dir / ANNOTATION_DIR / repeat_dir_name(rep.index, rep.seed)

    def split_region_path(self, rep: Repeat) -> Path:
        return self.annotation_dir(rep) / f"{SPLIT_REGION_STEM}.tif"

    def annotated_set(self, rep: Repeat) -> np.ndarray:
        """Scene-frame mask of the repeat's annotated set A.

        Read from ``annotation/<repeat>/annotated_set.tif``; data without it (2026-11) fall back to
        the labelled dev pixels (official datasets: every training label).
        """
        key = ("annotated", rep.index)
        if key not in self._cache:
            path = self.annotation_dir(rep) / f"{ANNOTATED_SET_STEM}.tif"
            if path.is_file():
                mask = self.to_scene(_read_tif_label(path) != 0)
            else:
                mask = self.to_scene(self.clean_train) != 0
                if not self.official:
                    mask &= self.region_map(rep) == DEV
            self._cache[key] = mask
        return self._cache[key]

    def reference_labels(self, rep: Repeat) -> np.ndarray:
        """Clean labels on A, 0 elsewhere (scene frame).

        The fully supervised reference of the repeat: every weak label is made from it, and the
        generator measures noise against it (changed pixels anywhere over |A|).
        """
        key = ("reference", rep.index)
        if key not in self._cache:
            self._cache[key] = np.where(self.annotated_set(rep), self.to_scene(self.clean_train), 0)
        return self._cache[key]

    def region_map(self, rep: Repeat) -> np.ndarray:
        """Scene-frame map: 1 dev, 2 test, 3 buffer, 0 outside / unlabelled.

        Non-official datasets: the repeat's ``annotation/<repeat>/split_region.tif`` if present
        (December 2026 data), else the tile split of ``data/split/spatial.py`` recomputed from the
        ``dev_region`` record (2026-11 data).
        """
        key = ("region", rep.index)
        if key in self._cache:
            return self._cache[key]
        if self.official:
            region = np.zeros(self.scene_shape, dtype=np.uint8)
            region[self.to_scene(self.clean_train) != 0] = DEV
            region[self.test_label_scene != 0] = TEST
        elif self.split_region_path(rep).is_file():
            # December 2026 data: the class-wise block split of the repeat as written by
            # data/generate_weak_labels.py (1 dev, 2 test, 3 test pixel dropped by the buffer,
            # 0 unlabelled), the same codes as DEV / TEST / OTHER.
            split = self.to_scene(_read_tif_label(self.split_region_path(rep)))
            region = np.zeros(self.scene_shape, dtype=np.uint8)
            for code in (DEV, TEST, OTHER):
                region[split == code] = code
        else:
            record = self.dev_record
            if record is None:
                print(f"[{self.name}] no dev_region record in weak_metadata.json; using SplitConfig() defaults.")
                defaults = SplitConfig()
                record = {
                    "dev_ratio": defaults.train_ratio + defaults.val_ratio,
                    "test_ratio": defaults.test_ratio,
                    "bg_value": defaults.bg_value,
                    **{k: getattr(defaults, k) for k in ("spatial_tile_size", "spatial_min_objects", "spatial_buffer")},
                }
            dev, test = spatial_dev_test_masks(
                self.clean_train,
                self.valid_mask,
                dev_ratio=float(record["dev_ratio"]),
                test_ratio=float(record["test_ratio"]),
                bg_value=int(record.get("bg_value", 0)),
                seed=rep.seed,
                tile_size=int(record["spatial_tile_size"]),
                min_objects=int(record["spatial_min_objects"]),
                buffer=int(record["spatial_buffer"]),
            )
            expected = (record.get("repeat_dev_mask_hashes") or {}).get(str(rep.seed))
            if self.check_regions and expected and mask_sha256(dev) != expected:
                raise SystemExit(
                    f"[{self.name}] recomputed dev region of repeat {rep.index} does not match "
                    "weak_metadata.json; the code or parameters changed since generation "
                    "(pass --no-region-check to draw it anyway)."
                )
            region = np.zeros(self.scene_shape, dtype=np.uint8)
            region[self.valid_mask] = OTHER
            region[dev] = DEV
            region[test] = TEST
        self._cache[key] = region
        return region

    # -- RGB -----------------------------------------------------------------
    def rgb_bands(self, count: int) -> list[int]:
        wavelengths = self.metadata.get("wavelengths_nm") or []
        if len(wavelengths) == count:
            wl = np.asarray(wavelengths, dtype=float)
            return [int(np.argmin(np.abs(wl - target))) + 1 for target in (640.0, 550.0, 460.0)]
        return [max(1, round(count * f)) for f in (0.75, 0.5, 0.25)]

    @staticmethod
    def _stretch(bands: np.ndarray) -> np.ndarray:
        rgb = np.moveaxis(bands.astype(np.float32), 0, -1)
        valid = np.all(np.isfinite(rgb), axis=-1) & np.any(rgb != 0, axis=-1)
        out = np.zeros_like(rgb)
        for i in range(3):
            values = rgb[..., i][valid]
            if values.size == 0:
                continue
            lo, hi = np.percentile(values, (2, 98))
            out[..., i] = np.clip((rgb[..., i] - lo) / max(hi - lo, 1e-6), 0, 1)
        out[~valid] = np.nan  # outside the image: drawn white
        return out

    @cached_property
    def rgb(self) -> np.ndarray:
        """Display-resolution RGB composite of the scene."""
        import rasterio
        from rasterio.enums import Resampling

        with rasterio.open(self.scene_path) as src:
            bands = src.read(
                indexes=self.rgb_bands(src.count),
                out_shape=(3, *self.display_shape),
                resampling=Resampling.nearest,
            )
        return self._stretch(bands)

    def rgb_window(self, r0: int, c0: int, size: int) -> np.ndarray:
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(self.scene_path) as src:
            bands = src.read(indexes=self.rgb_bands(src.count), window=Window(c0, r0, size, size), boundless=True)
        return self._stretch(bands)


# -------------------------------------------------------------------- drawing
def _reduce(raster: np.ndarray, factor: int) -> np.ndarray:
    """Block max, so sparse labels survive the display downsampling."""
    if factor == 1:
        return raster
    h, w = raster.shape
    hh, ww = -(-h // factor) * factor, -(-w // factor) * factor
    padded = np.zeros((hh, ww), dtype=raster.dtype)
    padded[:h, :w] = raster
    return padded.reshape(hh // factor, factor, ww // factor, factor).max(axis=(1, 3))


def _base(ax, view: DatasetView, *, dim: float = 0.45, rgb: np.ndarray | None = None, mid: bool = False) -> None:
    """Grey copy of the RGB composite as background (``mid``: mid-grey, so the
    darkened dev region stands out from the unshaded test region; outside the image is white)."""
    image = view.rgb if rgb is None else rgb
    outside = np.isnan(image).any(axis=-1)
    image = np.nan_to_num(image, nan=1.0)
    grey = image.mean(axis=-1, keepdims=True)
    if mid:
        shown = np.repeat(0.25 + 0.5 * grey, 3, axis=-1)
    else:
        shown = np.repeat(1 - dim + dim * grey, 3, axis=-1) if dim else image.copy()
    shown[outside] = 1.0
    ax.imshow(shown, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_labels(ax, view: DatasetView, label: np.ndarray, *, factor: int | None = None, origin=(0, 0),
                 marker_size: float = 9.0, alpha: float = 1.0, raster: bool = False) -> None:
    """Class colours; sparse rasters as markers (unless ``raster``), dense ones as an overlay."""
    factor = view.factor if factor is None else factor
    cmap, norm = view.cmap
    labelled = np.argwhere(label != 0)
    sparse = not raster and len(labelled) <= min(SCATTER_LIMIT, 0.05 * label.size)
    if 0 < len(labelled) and sparse:
        values = label[labelled[:, 0], labelled[:, 1]]
        ax.scatter((labelled[:, 1] - origin[1]) / factor, (labelled[:, 0] - origin[0]) / factor,
                   c=values, cmap=cmap, norm=norm, s=marker_size, marker="o",
                   edgecolors="black", linewidths=0.3, alpha=alpha)
    elif len(labelled):
        ax.imshow(_reduce(label, factor), cmap=cmap, norm=norm, interpolation="nearest", alpha=alpha)


def _draw_samples(ax, view: DatasetView, coords: np.ndarray, color: str, *, factor: int | None = None,
                  origin=(0, 0), size: float = 6.0, alpha: float = 1.0, as_raster: bool | None = None) -> None:
    factor = view.factor if factor is None else factor
    if len(coords) == 0:
        return
    if as_raster is None:
        as_raster = len(coords) > SCATTER_LIMIT
    if as_raster:
        shape = (-(-view.scene_shape[0] // factor), -(-view.scene_shape[1] // factor))
        mask = np.zeros(shape, dtype=bool)
        mask[coords[:, 0] // factor, coords[:, 1] // factor] = True
        overlay = np.zeros((*shape, 4))
        overlay[mask] = (*matplotlib.colors.to_rgb(color), alpha)
        ax.imshow(overlay, interpolation="nearest")
    else:
        ax.scatter((coords[:, 1] - origin[1]) / factor, (coords[:, 0] - origin[0]) / factor,
                   s=size, c=color, marker="o", edgecolors="black", linewidths=0.25, alpha=alpha)


def _draw_split_mode(ax, view: DatasetView, samples: "SplitSamples", splits, alpha: float = 0.85,
                     grow: int = 0) -> None:
    """Colour each display cell by the split holding most of its pixels.

    Drawing dense splits one after another lets the last one cover every cell
    it touches at all (pixel-random train/val: val would hide train); the
    per-cell majority shows the real mix.
    """
    names = [s for s in splits if s in samples.coords and len(samples.coords[s])]
    if not names:
        return
    factor = view.factor
    codes = np.zeros(view.scene_shape, dtype=np.uint8)
    for code, split in enumerate(names, start=1):
        xy = samples.coords[split]
        codes[xy[:, 0], xy[:, 1]] = code
    if grow:
        # Widen one-pixel lines (scribbles) for print; only into unlabelled pixels.
        from scipy.ndimage import grey_dilation

        wide = grey_dilation(codes, size=2 * grow + 1)
        codes = np.where(codes == 0, wide, codes)
    h, w = codes.shape
    hh, ww = -(-h // factor), -(-w // factor)
    padded = np.zeros((hh * factor, ww * factor), dtype=np.uint8)
    padded[:h, :w] = codes
    cells = padded.reshape(hh, factor, ww, factor)
    counts = np.stack([(cells == code).sum(axis=(1, 3)) for code in range(1, len(names) + 1)])
    winner = np.argmax(counts, axis=0)
    overlay = np.zeros((hh, ww, 4))
    occupied = counts.max(axis=0) > 0
    for index, split in enumerate(names):
        overlay[occupied & (winner == index)] = (*matplotlib.colors.to_rgb(SPLIT_COLORS[split]), alpha)
    ax.imshow(overlay, interpolation="nearest")


def _few_tiles(view: DatasetView, limit: int = 40) -> bool:
    """True if the scene is at most ``limit`` spatial tiles across, so tile borders stay legible."""
    tile = int((view.dev_record or {}).get("spatial_tile_size", SplitConfig().spatial_tile_size))
    return max(view.scene_shape) / max(1, tile) <= limit


def _draw_regions(ax, view: DatasetView, region: np.ndarray, *, alpha: float = 0.35, factor: int | None = None) -> None:
    factor = view.factor if factor is None else factor
    # Block max keeps thin test areas visible (codes: dev 1 < test 2 < other 3,
    # so drop "other" first to not let it hide the others).
    shown = _reduce(np.where(region == OTHER, 0, region), factor)
    if np.any(region == OTHER):
        shown[(shown == 0) & (_reduce((region == OTHER).astype(np.uint8), factor) > 0)] = OTHER
    overlay = np.zeros((*shown.shape, 4))
    for code, color in REGION_COLORS.items():
        overlay[shown == code] = (*matplotlib.colors.to_rgb(color), min(1.0, REGION_ALPHA[code] * alpha / 0.35))
    ax.imshow(overlay, interpolation="nearest")
    if not view.official and _few_tiles(view):
        # Thin line along the dev/test border (official regions are scattered label pixels;
        # on large scenes the many tile borders would hide the fills).
        ax.contour(shown == DEV, levels=[0.5], colors=REGION_EDGE, linewidths=0.6)


def _train_crop_outline(ax, view: DatasetView, factor: int | None = None) -> None:
    """Houston2018: the training image is a crop of the test scene."""
    factor = view.factor if factor is None else factor
    if view.train_offset == (0, 0):
        return
    h, w = view.clean_train.shape
    r, c = view.train_offset
    ax.add_patch(Rectangle((c / factor - 0.5, r / factor - 0.5), w / factor, h / factor,
                           fill=False, edgecolor="black", linestyle="--", linewidth=1.0))


def _class_legend(fig, view: DatasetView, classes=None, ncol: int | None = None) -> None:
    classes = view.classes if classes is None else classes
    handles = [Patch(facecolor=view.class_color(c), edgecolor="black", label=view.class_name(c)) for c in classes]
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                        ncol=ncol or min(len(handles), 6), frameon=False, title="Classes")
    legend._viz_side = "bottom"


def _split_legend(fig, splits=("train", "val", "test", "unlabeled_train"), regions: bool = True, loc="upper center",
                  y: float = 1.0, extra: tuple = ()):
    handles = [Patch(facecolor=SPLIT_COLORS[s], label=s) for s in splits]
    handles += list(extra)
    if regions:
        handles += [Patch(facecolor=REGION_COLORS[DEV], edgecolor=REGION_EDGE, label="dev region"),
                    Patch(facecolor=REGION_COLORS[TEST], edgecolor=REGION_EDGE, label="test region"),
                    Patch(facecolor=REGION_COLORS[OTHER], edgecolor=REGION_EDGE, label="buffer / unassigned")]
    title = "Splits and regions" if splits and regions else "Splits" if splits else "Regions"
    legend = fig.legend(handles=handles, loc=loc, bbox_to_anchor=(0.5, y), ncol=len(handles) if len(handles) <= 8 else 4,
                        frameon=False, title=title)
    legend._viz_side = "top"


def _panel_grid(view: DatasetView, n: int, *, total_width: float = 22.0, extra_height: float = 1.6):
    panel_w = 5.5 if view.aspect < 1.5 else min(11.0, total_width / 2)
    ncols = max(1, min(n, int(total_width // panel_w)))
    nrows = math.ceil(n / ncols)
    # The image fills the panel width (minus spacing), so size rows by it.
    panel_h = 0.9 * panel_w / view.aspect + 0.6
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows + extra_height), squeeze=False,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.25})
    # Titles and legends sit outside the axes; bbox_inches="tight" keeps them.
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig._viz_grid = axes  # _arrange trims the slack between rows and columns
    return fig, axes.ravel()[:n]


def _scale_text(fig, scale: float) -> None:
    """One text size per figure: PRINT_FONT_PT once the figure is shrunk by ``scale`` for print."""
    size = PRINT_FONT_PT * scale
    cell_texts = {id(text) for ax in fig.axes for text in ax.texts}
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_text():
            continue
        if text is fig._suptitle:
            text.set_fontsize(size * SUPTITLE_RATIO)
        elif id(text) in cell_texts:
            text.set_fontsize(size * CELL_TEXT_RATIO)
        else:
            text.set_fontsize(size)
    # Tick labels are rebuilt at draw time (e.g. log ticks), so size them on the axes too.
    for ax in fig.axes:
        ax.tick_params(labelsize=size)


def _tight(fig, rect=(0, 0, 1, 1)) -> None:
    """Mark the figure for tight_layout; _save runs it after the text is scaled."""
    fig._viz_tight_rect = rect


def _figure_box(fig, artist):
    renderer = fig.canvas.get_renderer()
    return artist.get_tightbbox(renderer).transformed(fig.transFigure.inverted())


def _trim_grid(fig, grid, target: float) -> None:
    """Shrink the canvas until neighbouring rows / columns are ``target`` inches apart.

    Images keep their aspect, so a grid cell is usually taller (or wider) than
    its image; that slack shows as wide gaps between panels.
    """
    nrows, ncols = grid.shape
    for _ in range(6):
        fig.canvas.draw()
        width, height = fig.get_size_inches()
        box = {}
        for (r, c), ax in np.ndenumerate(grid):
            if ax.axison:
                box[(r, c)] = _figure_box(fig, ax)
        excess_h = 0.0
        for r in range(nrows - 1):
            upper = [b for (rr, _), b in box.items() if rr == r]
            lower = [b for (rr, _), b in box.items() if rr == r + 1]
            if upper and lower:
                excess_h += max(0.0, (min(b.y0 for b in upper) - max(b.y1 for b in lower)) * height - target)
        excess_w = 0.0
        for c in range(ncols - 1):
            left = [b for (_, cc), b in box.items() if cc == c]
            right = [b for (_, cc), b in box.items() if cc == c + 1]
            if left and right:
                excess_w += max(0.0, (min(b.x0 for b in right) - max(b.x1 for b in left)) * width - target)
        if excess_h < 0.02 and excess_w < 0.02:
            break
        fig.set_size_inches(width - 0.9 * excess_w, height - 0.9 * excess_h)


def _wrap_titles(fig, panels) -> None:
    """Re-wrap every panel title at spaces so no line is wider than its panel."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in panels:
        title = ax.title
        text = title.get_text()
        if not text:
            continue
        limit = ax.get_window_extent(renderer).width * 1.05
        if title.get_window_extent(renderer).width <= limit:
            continue
        words = text.replace("\n", " \n ").split(" ")
        lines, line = [], ""
        for word in words:
            if word == "\n":
                lines.append(line)
                line = ""
                continue
            trial = f"{line} {word}".strip()
            title.set_text(trial)
            if line and title.get_window_extent(renderer).width > limit:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
        title.set_text("\n".join(l for l in lines if l))


def _arrange(fig, scale: float) -> None:
    """Remove overlaps after the text was scaled.

    Panels of a grid get more room until no two panels (titles included)
    overlap; then legends tagged "top" and the suptitle are stacked above the
    panels and legends tagged "bottom" below them, measured, not guessed.
    """
    panels = [ax for ax in fig.axes if ax.axison and ax.get_label() != "<colorbar>"]
    if not panels:
        return
    _wrap_titles(fig, panels)
    gridded = any(ax.get_subplotspec() is not None for ax in panels)
    for _ in range(12):
        fig.canvas.draw()
        boxes = [_figure_box(fig, ax) for ax in panels]
        clash_v = clash_h = False
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                    overlap_w = min(a.x1, b.x1) - max(a.x0, b.x0)
                    overlap_h = min(a.y1, b.y1) - max(a.y0, b.y0)
                    if overlap_w > overlap_h:
                        clash_v = True
                    else:
                        clash_h = True
        if not (gridded and (clash_v or clash_h)):
            break
        params = fig.subplotpars
        fig.subplots_adjust(hspace=params.hspace + (0.08 if clash_v else 0),
                            wspace=params.wspace + (0.04 if clash_h else 0))
    grid = getattr(fig, "_viz_grid", None)
    if grid is not None:
        _trim_grid(fig, grid, target=PRINT_PANEL_GAP_IN * scale)
    fig.canvas.draw()
    boxes = [_figure_box(fig, ax) for ax in panels]
    gap = PRINT_LEGEND_GAP_IN * scale / fig.get_figheight()
    top = max(b.y1 for b in boxes) + gap
    bottom = min(b.y0 for b in boxes) - gap
    for legend in fig.legends:
        side = getattr(legend, "_viz_side", None)
        if side == "top":
            legend.set_loc("lower center")
            legend.set_bbox_to_anchor((0.5, top), transform=fig.transFigure)
            fig.canvas.draw()
            top = _figure_box(fig, legend).y1 + gap
        elif side == "bottom":
            legend.set_loc("upper center")
            legend.set_bbox_to_anchor((0.5, bottom), transform=fig.transFigure)
            fig.canvas.draw()
            bottom = _figure_box(fig, legend).y0 - gap
    if fig._suptitle is not None:
        fig._suptitle.set_y(top)
        fig._suptitle.set_verticalalignment("bottom")


def _print_scale(fig, scale: float) -> float:
    """Canvas inches per printed inch of the figure as savefig(bbox_inches="tight") writes it.

    The figure is printed PRINT_WIDTH_IN wide, unless it would then be taller
    than PRINT_MAX_HEIGHT_IN: then it is printed that tall (and narrower).
    """
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    pad = 2 * PRINT_PAD_IN * scale
    return max((box.width + pad) / PRINT_WIDTH_IN, (box.height + pad) / PRINT_MAX_HEIGHT_IN)


def _save(fig, path: Path, dpi: int) -> None:
    """Lay out for print: text and gaps are sized for the figure shrunk to PRINT_WIDTH_IN
    wide (or PRINT_MAX_HEIGHT_IN tall, whichever binds).

    The saved width depends on the text (titles, legends), so size, lay out and
    measure again until the print scale settles.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = fig.get_figwidth() / PRINT_WIDTH_IN
    rect = getattr(fig, "_viz_tight_rect", None)
    for _ in range(6):
        _scale_text(fig, scale)
        if rect is not None:
            fig.tight_layout(rect=rect)
        _arrange(fig, scale)
        measured = _print_scale(fig, scale)
        if abs(measured - scale) <= 0.02 * scale:
            break
        scale = measured
    # ``dpi`` is per printed inch: every figure has the same pixel density in the paper.
    fig.savefig(path, dpi=dpi / scale, bbox_inches="tight", pad_inches=PRINT_PAD_IN * scale)
    plt.close(fig)
    print(f"Saved {path}")


def _cell_text_color(value, table) -> str:
    """Red for a zero count, white on dark cells (log scale of ``table``), black otherwise."""
    if value == 0:
        return "red"
    # Same normalisation as imshow(np.log1p(table)): the cell's shade within the table's range.
    low, high = np.log1p(np.min(table)), np.log1p(np.max(table))
    shade = (np.log1p(value) - low) / (high - low) if high > low else 0.5
    return "white" if shade > 0.55 else "black"


def _short(name: str) -> str:
    return (name.replace("incomplete_labels_", "incomplete ").replace("_noise_labels", " noise")
            .replace("_labels", "").replace("percent", "%"))


def _noise_rate(weak: np.ndarray, reference: np.ndarray) -> float | None:
    """Noise rate: pixels changed vs the reference labels of A (flipped, extended beyond A or cut
    back to background) over |A|, as the generator counts it. Pass whole scenes."""
    labelled = int(np.count_nonzero(reference))
    return float(np.count_nonzero(weak != reference)) / labelled if labelled else None


# Outline of A: thin and saturated red, so it stands out on the grey base, the class colours and the
# white noise-type panel while covering only a sliver of the edge pixels.
A_EDGE = "#ff0000"
A_EDGE_WIDTH = 0.4
# Above the label rasters (images draw at zorder 0), below point markers (collections at 1).
A_EDGE_ZORDER = 0.5


def _annotated_outline(ax, mask: np.ndarray, linewidth: float = A_EDGE_WIDTH) -> None:
    """Solid outline of the annotated set A along pixel edges, so labels moved across it
    (boundary noise) show. Drawn over the label rasters but under point markers, so it hides
    no point label. ``mask`` is in the panel's pixel frame."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or mask.all():
        return
    k = 4  # sub-pixel grid: the 0.5 level then runs along the pixel edges, not the centres
    up = np.kron(mask.astype(np.uint8), np.ones((k, k), dtype=np.uint8))
    h, w = mask.shape
    ys = (np.arange(h * k) + 0.5) / k - 0.5
    xs = (np.arange(w * k) + 0.5) / k - 0.5
    ax.contour(xs, ys, up, levels=[0.5], colors=A_EDGE, linewidths=linewidth, zorder=A_EDGE_ZORDER)


def _annotated_handle() -> matplotlib.lines.Line2D:
    return matplotlib.lines.Line2D([], [], color=A_EDGE, linewidth=A_EDGE_WIDTH, label="Boundary of A")


# ---------------------------------------------------------------------- plots
def plot_overview(view: DatasetView, rep: Repeat, out: Path, dpi: int) -> None:
    clean = view.to_scene(view.clean_train)
    region = view.region_map(rep)
    reference = view.sources[0]
    test = view.samples(reference, rep)
    test_raster = np.zeros(view.scene_shape, dtype=np.int64)
    test_raster[test.coords["test"][:, 0], test.coords["test"][:, 1]] = test.labels["test"]
    fig, axes = _panel_grid(view, 4, extra_height=2.2)
    _base(axes[0], view, dim=0)
    axes[0].set_title(f"RGB composite\n(bands {view.rgb_bands(len(view.metadata.get('wavelengths_nm') or [0]))})")
    _base(axes[1], view)
    _draw_labels(axes[1], view, clean, marker_size=2)
    _train_crop_outline(axes[1], view)
    axes[1].set_title("official training labels" if view.official else "clean labels")
    _base(axes[2], view)
    _draw_regions(axes[2], view, region)
    _train_crop_outline(axes[2], view)
    n_dev = int(np.sum((region == DEV) & (clean != 0)))
    n_a = int(np.count_nonzero(view.annotated_set(rep)))
    n_test = int(np.sum(test_raster != 0))
    axes[2].set_title(
        ("dev = official training labels\ntest = official test labels" if view.official
         else f"dev / test regions (repeat {rep.index})") + f"\nlabelled px: dev {n_dev} (A {n_a}), test {n_test}"
    )
    _base(axes[3], view)
    _draw_labels(axes[3], view, test_raster, marker_size=2)
    axes[3].set_title(f"test samples (repeat {rep.index})\nshared by every weak label")
    _class_legend(fig, view)
    _split_legend(fig, splits=(), loc="upper center")
    fig.suptitle(f"{view.name}: overview", y=1.03)
    _save(fig, out / f"overview_r{rep.index}.png", dpi)


def plot_weak(view: DatasetView, rep: Repeat, out: Path, dpi: int) -> None:
    reference = view.reference_labels(rep)
    panels = [("clean labels of A", reference, None)] + [(s.name, view.weak_label_scene(s, rep), s)
                                                       for s in view.sources]
    fig, axes = _panel_grid(view, len(panels), extra_height=2.2)
    for ax, (name, label, source) in zip(axes, panels):
        _base(ax, view)
        n = int(np.count_nonzero(label))
        _draw_labels(ax, view, label, marker_size=10 if n < 2000 else 3)
        _train_crop_outline(ax, view)
        title = f"{_short(name)}\n{n} labelled px"
        if source is not None and source.weak_type == "inaccurate_labels":
            rate = _noise_rate(label, reference)
            title += f"\nnoise rate: {rate:.1%}" if rate is not None else ""
        ax.set_title(title, fontsize=10)
    _class_legend(fig, view)
    fig.suptitle(f"{view.name}: weak labels of repeat {rep.index} (seed {rep.seed})", y=1.01)
    _save(fig, out / f"weak_labels_r{rep.index}.png", dpi)


def _count_bars(ax, view: DatasetView, samples: SplitSamples, classes: list[int]) -> None:
    splits = [s for s in ("train", "val", "test") if s in samples.counts]
    width = 0.8 / len(splits)
    x = np.arange(len(classes))
    for i, split in enumerate(splits):
        values = np.asarray([samples.counts[split].get(c, 0) for c in classes])
        ax.bar(x + (i - (len(splits) - 1) / 2) * width, np.maximum(values, 0.8), width,
               color=SPLIT_COLORS[split], label=split)
        for xi, v in zip(x, values):
            if v == 0:
                ax.text(xi + (i - (len(splits) - 1) / 2) * width, 1.0, "0", color="red",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x, [view.class_name(c) for c in classes], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("samples (log)")
    ax.legend(fontsize=8)


UNCOVERED_COLOR = "#ff0000"


def _split_membership(view: DatasetView, samples: SplitSamples) -> np.ndarray:
    """Scene map of split codes: 1 train, 2 val, 3 test, 4 unlabeled_train."""
    codes = np.zeros(view.scene_shape, dtype=np.uint8)
    for code, split in enumerate(("train", "val", "test", "unlabeled_train"), start=1):
        if split in samples.coords:
            xy = samples.coords[split]
            codes[xy[:, 0], xy[:, 1]] = code
    return codes


def _uncovered_annotated(view: DatasetView, source: WeakLabelSource, rep: Repeat,
                         membership: np.ndarray) -> np.ndarray | None:
    """Incomplete labels: pixels of A in no split (should be none: A = train + val + unlabeled_train)."""
    if source.weak_type != "incomplete_labels":
        return None
    return view.annotated_set(rep) & (membership == 0)


def _uncovered_handle() -> Patch:
    return Patch(facecolor=UNCOVERED_COLOR, label="A px in no split")


def plot_split(view: DatasetView, source: WeakLabelSource, rep: Repeat, out: Path, dpi: int) -> None:
    samples = view.samples(source, rep)
    region = view.region_map(rep)
    wide = view.aspect >= 1.5
    fig = plt.figure(figsize=(18, 18 / view.aspect * (1 if wide else 0.55) + 5) if wide else (18, 9))
    grid = fig.add_gridspec(2, 1, height_ratios=[3, 1.2]) if wide else fig.add_gridspec(1, 2, width_ratios=[1, 1.4])
    ax_map, ax_bar = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    _base(ax_map, view)
    _draw_regions(ax_map, view, region)
    _train_crop_outline(ax_map, view)
    sparse = len(samples.coords["train"]) < 3000
    dense = ("test", "unlabeled_train") if sparse else ("train", "val", "test", "unlabeled_train")
    _draw_split_mode(ax_map, view, samples, dense)
    if sparse:
        for split in ("train", "val"):
            _draw_samples(ax_map, view, samples.coords[split], SPLIT_COLORS[split], size=14)
    uncovered = _uncovered_annotated(view, source, rep, _split_membership(view, samples))
    short = {"unlabeled_train": "U"}
    counts = [f"{short.get(s, s)} {len(c)}" for s, c in samples.coords.items()]
    title = f"{_short(source.name)}, repeat {rep.index}\n" + ", ".join(counts[:2]) + "\n" + ", ".join(counts[2:])
    if uncovered is not None:
        n_uncovered = int(uncovered.sum())
        _draw_samples(ax_map, view, np.argwhere(uncovered), UNCOVERED_COLOR, size=6, as_raster=n_uncovered > 3000)
        title += f"\nA px in no split: {n_uncovered}"
    ax_map.set_title(title, fontsize=10, color="red" if uncovered is not None and uncovered.any() else "black")
    classes = view.classes
    _count_bars(ax_bar, view, samples, classes)
    missing = [view.class_name(c) for c in classes
               if samples.counts.get("train", {}).get(c, 0) == 0 or samples.counts.get("val", {}).get(c, 0) == 0]
    ax_bar.set_title("per-class samples" + (f"; missing in train/val: {', '.join(missing)}" if missing else ""),
                     fontsize=10, color="red" if missing else "black")
    _split_legend(fig, extra=(_uncovered_handle(),))
    _tight(fig, rect=(0, 0, 1, 0.96))
    _save(fig, out / f"split_{source.name}_r{rep.index}.png", dpi)


def plot_repeats(view: DatasetView, source: WeakLabelSource, out: Path, dpi: int) -> None:
    reps = view.repeats
    fig, axes = _panel_grid(view, len(reps) + 1, extra_height=1.0)
    dev_frequency = np.zeros(view.scene_shape, dtype=np.int16)
    train_sets = []
    for ax, rep in zip(axes, reps):
        samples = view.samples(source, rep)
        region = view.region_map(rep)
        dev_frequency += region == DEV
        _base(ax, view)
        _draw_regions(ax, view, region)
        _train_crop_outline(ax, view)
        if len(samples.coords["train"]) < 3000:
            for split in ("train", "val"):
                _draw_samples(ax, view, samples.coords[split], SPLIT_COLORS[split], size=12)
        else:
            _draw_split_mode(ax, view, samples, ("train", "val"))
        missing = sum(1 for c in view.classes
                      if samples.counts["train"].get(c, 0) == 0 or samples.counts["val"].get(c, 0) == 0)
        ax.set_title(f"repeat {rep.index} (seed {rep.seed})\ntrain {len(samples.coords['train'])}, "
                     f"val {len(samples.coords['val'])}" + (f", {missing} class(es) missing" if missing else ""),
                     fontsize=9, color="red" if missing else "black")
        train_sets.append(set(map(tuple, samples.coords["train"].tolist())))
    ax = axes[len(reps)]
    _base(ax, view)
    shown = _reduce(dev_frequency, view.factor).astype(float)
    shown[shown == 0] = np.nan
    image = ax.imshow(shown, cmap="viridis", vmin=1, vmax=len(reps), interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.03, label="repeats in dev", ticks=range(1, len(reps) + 1))
    ax.set_title("how many repeats put each pixel in the dev region", fontsize=9)
    _split_legend(fig, splits=("train", "val"))
    fig.suptitle(f"{view.name}: {_short(source.name)} across repeats", y=1.03)
    _save(fig, out / f"repeats_{source.name}_maps.png", dpi)

    # Counts per class and repeat, and overlap of the train sets.
    classes = view.classes
    fig, axes = plt.subplots(1, 3, figsize=(8 + len(classes) * 0.9, 1.5 + 0.45 * max(len(classes), len(reps)) + 3),
                             gridspec_kw={"width_ratios": [len(reps), len(reps), len(reps)]})
    for ax, split in zip(axes[:2], ("train", "val")):
        table = np.asarray([[view.samples(source, rep).counts[split].get(c, 0) for rep in reps] for c in classes])
        ax.imshow(np.log1p(table), cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(table):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                    color=_cell_text_color(v, table), fontweight="bold" if v == 0 else "normal")
        ax.set_xticks(range(len(reps)), [f"r{rep.index}" for rep in reps])
        ax.set_yticks(range(len(classes)), [view.class_name(c) for c in classes], fontsize=8)
        ax.set_title(f"{split} samples per class")
    jaccard = np.asarray([[len(a & b) / max(1, len(a | b)) for b in train_sets] for a in train_sets])
    ax = axes[2]
    ax.imshow(jaccard, cmap="magma", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(jaccard):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v < 0.6 else "black")
    ax.set_xticks(range(len(reps)), [f"r{rep.index}" for rep in reps])
    ax.set_yticks(range(len(reps)), [f"r{rep.index}" for rep in reps])
    ax.set_title("train-set overlap (Jaccard)")
    fig.suptitle(f"{view.name}: {_short(source.name)} per repeat")
    _tight(fig)
    _save(fig, out / f"repeats_{source.name}_counts.png", dpi)


def _auto_window(view: DatasetView, coords: np.ndarray, size: int) -> tuple[int, int]:
    h, w = view.scene_shape
    if len(coords) == 0:
        return max(0, h // 2 - size // 2), max(0, w // 2 - size // 2)
    step = max(1, size // 2)
    hist = np.zeros((-(-h // step), -(-w // step)), dtype=np.int64)
    np.add.at(hist, (coords[:, 0] // step, coords[:, 1] // step), 1)
    # Sum over 2x2 cells = one window of ``size``.
    padded = np.pad(hist, ((0, 1), (0, 1)))
    window = padded[:-1, :-1] + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:]
    i, j = np.unravel_index(int(np.argmax(window)), window.shape)
    return min(i * step, max(0, h - size)), min(j * step, max(0, w - size))


def _block_sum(mask: np.ndarray, step: int) -> np.ndarray:
    h, w = mask.shape
    hh, ww = -(-h // step), -(-w // step)
    padded = np.zeros((hh * step, ww * step), dtype=np.int64)
    padded[:h, :w] = mask
    return padded.reshape(hh, step, ww, step).sum(axis=(1, 3))


def _candidate_windows(view: DatasetView, class_map: np.ndarray, weight: np.ndarray, size: int,
                       k: int = 3, min_px: int = 20) -> list[tuple[int, int]]:
    """Up to ``k`` non-overlapping ``size`` windows, best first.

    Score: the number of classes with at least ``min_px`` pixels of ``class_map``
    in the window, ties broken by the window sum of ``weight`` (e.g. labelled
    samples or noisy pixels). Windows start on a half-window grid.
    """
    h, w = view.scene_shape
    step = max(1, size // 2)

    def windows(cells: np.ndarray) -> np.ndarray:
        padded = np.pad(cells, ((0, 1), (0, 1)))
        return padded[:-1, :-1] + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:]

    distinct = None
    for cls in np.unique(class_map):
        if cls == 0:
            continue
        hit = (windows(_block_sum(class_map == cls, step)) >= min_px).astype(np.int64)
        distinct = hit if distinct is None else distinct + hit
    secondary = windows(_block_sum(weight, step))
    score = secondary.astype(np.float64) if distinct is None else distinct * 1e7 + secondary
    picked: list[tuple[int, int]] = []
    for _ in range(k):
        if not np.isfinite(score).any() or np.nanmax(score) <= 0:
            break
        i, j = np.unravel_index(int(np.nanargmax(score)), score.shape)
        picked.append((int(min(i * step, max(0, h - size))), int(min(j * step, max(0, w - size)))))
        score[max(0, i - 1):i + 2, max(0, j - 1):j + 2] = -np.inf  # windows overlapping this one
    if not picked:
        picked.append(tuple(int(v) for v in _auto_window(view, np.argwhere(weight > 0), size)))
    return picked


def _weak_label_windows(view: DatasetView, rep: Repeat, size: int = 96) -> list[tuple[int, int]]:
    """Crops with many classes of A (the area that carries weak labels), then many pixels of A,
    so the parts are large enough for the labels inside and the moves of A's boundary to show."""
    return _candidate_windows(view, view.reference_labels(rep), view.annotated_set(rep).astype(np.int64), size)


def _noise_windows(view: DatasetView, rep: Repeat, mixed: WeakLabelSource, size: int = 128) -> list[tuple[int, int]]:
    """Crops with many classes of A, then many pixels relabelled against A."""
    reference = view.reference_labels(rep)
    changed = view.weak_label_scene(mixed, rep) != reference
    return _candidate_windows(view, reference, changed.astype(np.int64), size)


def plot_zoom(view: DatasetView, source: WeakLabelSource, rep: Repeat, out: Path, dpi: int,
              window: tuple[int, int, int] | None) -> None:
    samples = view.samples(source, rep)
    if window is None:
        size = 96
        r0, c0 = _auto_window(view, np.concatenate([samples.coords["train"], samples.coords["val"]]), size)
    else:
        r0, c0, size = window
    # Keep the window inside the scene so every panel has the same shape.
    size = min(size, *view.scene_shape)
    r0 = min(max(0, r0), view.scene_shape[0] - size)
    c0 = min(max(0, c0), view.scene_shape[1] - size)
    crop = (slice(r0, r0 + size), slice(c0, c0 + size))
    rgb = view.rgb_window(r0, c0, size)
    reference = view.reference_labels(rep)[crop]
    annotated = view.annotated_set(rep)[crop]
    region = view.region_map(rep)[crop]
    weak_panels = [(s.name, view.weak_label_scene(s, rep)[crop]) for s in view.sources]
    n = 4 + len(weak_panels)
    ncols = min(n, 6)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows + 1.5), squeeze=False)
    fig._viz_grid = axes  # _arrange trims the slack between rows and columns
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    cmap, norm = view.cmap
    _base(axes[0], view, dim=0, rgb=rgb)
    axes[0].set_title(f"RGB, rows {r0}-{r0 + size}\ncols {c0}-{c0 + size}", fontsize=8)
    _base(axes[1], view, rgb=rgb)
    axes[1].imshow(reference, cmap=cmap, norm=norm, interpolation="nearest")
    _annotated_outline(axes[1], annotated)
    axes[1].set_title("clean labels of A", fontsize=8)
    _base(axes[2], view, rgb=rgb)
    _draw_regions(axes[2], view, region, factor=1)
    axes[2].set_title(f"regions (repeat {rep.index})", fontsize=8)
    # Every pixel coloured by its split; red = labelled dev pixel in no split.
    ax = axes[3]
    _base(ax, view, rgb=rgb)
    membership = _split_membership(view, samples)
    uncovered = _uncovered_annotated(view, source, rep, membership)
    member_crop = membership[crop]
    overlay = np.zeros((*member_crop.shape, 4))
    for code, split in enumerate(("train", "val", "test", "unlabeled_train"), start=1):
        alpha = 1.0 if split in ("train", "val") else 0.6
        overlay[member_crop == code] = (*matplotlib.colors.to_rgb(SPLIT_COLORS[split]), alpha)
    title = f"{_short(source.name)}\nsplit of every pixel"
    if uncovered is not None:
        overlay[uncovered[crop]] = (*matplotlib.colors.to_rgb(UNCOVERED_COLOR), 1.0)
        title += f"\nA px in no split: {int(uncovered[crop].sum())} here, {int(uncovered.sum())} total"
    ax.imshow(overlay, interpolation="nearest")
    ax.set_title(title, fontsize=8, color="red" if uncovered is not None and uncovered.any() else "black")
    for ax, (name, label) in zip(axes[4:], weak_panels):
        _base(ax, view, rgb=rgb)
        ax.imshow(label, cmap=cmap, norm=norm, interpolation="nearest")
        if np.count_nonzero(label) < 200:
            ys, xs = np.nonzero(label)
            ax.scatter(xs, ys, c=label[ys, xs], cmap=cmap, norm=norm, s=30, edgecolors="black", linewidths=0.6)
        _annotated_outline(ax, annotated)
        ax.set_title(f"{_short(name)}\n{np.count_nonzero(label)} px", fontsize=8)
    shown = set(np.unique(reference).tolist())
    for _, label in weak_panels:
        shown |= set(np.unique(label).tolist())
    _class_legend(fig, view, classes=sorted(int(c) for c in shown - {0}) or None)
    _split_legend(fig, extra=(_uncovered_handle(), _annotated_handle()))
    fig.suptitle(f"{view.name}: zoom, repeat {rep.index}", y=1.03)
    _tight(fig, rect=(0, 0.05, 1, 0.95))
    _save(fig, out / f"zoom_{source.name}_r{rep.index}_{r0}_{c0}_{size}.png", dpi)


def plot_noise(view: DatasetView, rep: Repeat, out: Path, dpi: int) -> None:
    noisy_sources = [s for s in view.sources if s.weak_type == "inaccurate_labels"]
    if not noisy_sources:
        print(f"[{view.name}] no inaccurate labels; skipping noise plot.")
        return
    reference = view.reference_labels(rep)
    classes = view.classes
    names = ["bg"] + [str(c) for c in classes]
    fig, axes = plt.subplots(1, len(noisy_sources), figsize=(4.6 * len(noisy_sources), 5.2), squeeze=False)
    for ax, source in zip(axes[0], noisy_sources):
        noisy = view.weak_label_scene(source, rep)
        inside = (noisy != 0) | (reference != 0)
        lut = np.zeros(int(max(reference.max(), noisy.max(), max(classes))) + 1, dtype=np.int64)
        lut[classes] = np.arange(1, len(classes) + 1)
        matrix = np.zeros((len(names), len(names)))
        np.add.at(matrix, (lut[reference[inside]], lut[noisy[inside]]), 1)
        rows = matrix.sum(axis=1, keepdims=True)
        shown = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)
        image = ax.imshow(shown, cmap="viridis", vmin=0, vmax=1)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
        ax.set_xticks(range(len(names)), names, fontsize=7, rotation=90)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_xlabel("noisy label")
        ax.set_ylabel("clean label of A")
        rate = _noise_rate(noisy, reference)
        ax.set_title(f"{_short(source.name)}\nnoise rate: {rate:.1%}" if rate is not None
                     else _short(source.name), fontsize=9)
    fig.suptitle(f"{view.name}: A -> noisy transitions, repeat {rep.index} "
                 "(row-normalised; bg = outside A)")
    _tight(fig)
    _save(fig, out / f"noise_matrix_r{rep.index}.png", dpi)

    mask_path = view.repeat_dir(view.source("inaccurate_labels"), rep) / "noise_type_mask.tif"
    if not mask_path.is_file():
        return
    noise_type = view.to_scene(_read_tif_label(mask_path))
    fig, axes = _panel_grid(view, 1, extra_height=1.0)
    _base(axes[0], view)
    for code, name in NOISE_TYPES.items():
        coords = np.argwhere(noise_type == code)
        _draw_samples(axes[0], view, coords, NOISE_COLORS[code], size=2, as_raster=True)
    _train_crop_outline(axes[0], view)
    counts = {name: int(np.sum(noise_type == code)) for code, name in NOISE_TYPES.items()}
    axes[0].set_title(f"noise type of the mixed noisy labels, repeat {rep.index}: {counts}", fontsize=10)
    legend = fig.legend(handles=[Patch(facecolor=NOISE_COLORS[c], label=n) for c, n in NOISE_TYPES.items()],
                        loc="lower center", ncol=3, frameon=False, title="Noise type")
    legend._viz_side = "bottom"
    _save(fig, out / f"noise_types_r{rep.index}.png", dpi)


def plot_coverage(view: DatasetView, out: Path, dpi: int) -> None:
    classes = view.classes
    names = [s.name for s in view.sources]
    tables = {split: np.zeros((len(names), len(classes)), dtype=np.int64) for split in ("train", "val")}
    for i, source in enumerate(view.sources):
        for split in ("train", "val"):
            per_repeat = []
            for rep in view.repeats:
                counts = view.split_metadata(source, rep)["split_counts"][split]["by_class"]
                per_repeat.append([int(counts.get(str(c), 0)) for c in classes])
            tables[split][i] = np.min(per_repeat, axis=0)
    fig, axes = plt.subplots(2, 1, figsize=(3 + 0.75 * len(classes), 2 + 0.85 * len(names)))
    for ax, (split, table) in zip(axes, tables.items()):
        ax.imshow(np.log1p(table), cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(table):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                    color=_cell_text_color(v, table), fontweight="bold" if v == 0 else "normal")
        ax.set_xticks(range(len(classes)), [view.class_name(c) for c in classes], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), [_short(n) for n in names], fontsize=8)
        ax.set_title(f"smallest {split} count over {len(view.repeats)} repeats (red 0 = a repeat misses the class)")
    _tight(fig)
    _save(fig, out / "coverage.png", dpi)


# ------------------------------------------------------------- paper figures
# Captions in the paper carry the explanations, so these figures have no
# suptitle, only lettered panel titles, plain class names and short legends.
# They are drawn at the printed width, so marker sizes and line widths are
# printed points.
PAPER_PLOTS = ("scene", "weak_labels", "splits", "noise_labels", "repeat_maps", "statistics")
SPLIT_NAMES = {"train": "Training", "val": "Validation", "unlabeled_train": "Unlabeled", "test": "Test"}
REGION_NAMES = {DEV: "Development region", TEST: "Test region", OTHER: "Buffer"}
NOISE_NAMES = {1: "Symmetric noise", 2: "Asymmetric noise", 3: "Boundary noise"}
# Greys on a white background, so noise types never read as classes.
NOISE_GREYS = {1: "#000000", 2: "#7a7a7a", 3: "#c4c4c4"}
SETTING_NAMES = {
    "inaccurate_labels": "Inaccurate (mixed)",
    "symmetric_noise_labels": "Inaccurate (symmetric)",
    "asymmetric_noise_labels": "Inaccurate (asymmetric)",
    "boundary_noise_labels": "Inaccurate (boundary)",
    "point_labels": "Inexact (points)",
    "scribble_labels": "Inexact (scribbles)",
}


def _rate(name: str) -> str | None:
    if name.startswith("incomplete_labels_") and name.endswith("percent"):
        return name[len("incomplete_labels_"):-len("percent")].replace("p", ".") + "%"
    return None


def _setting(name: str) -> str:
    rate = _rate(name)
    return f"Incomplete ({rate})" if rate else SETTING_NAMES.get(name, _short(name))


def _class_label(view: DatasetView, cls: int) -> str:
    name = view.class_names.get(cls, str(cls))
    return name[:1].upper() + name[1:]


def _letter(ax, index: int, text: str) -> None:
    ax.set_title(f"({chr(ord('a') + index)}) {text}")


def _legend(fig, handles, side: str = "bottom") -> None:
    """Legend without title; columns chosen so a row fits the printed width."""
    longest = max(len(h.get_label()) for h in handles)
    per_entry = 0.3 + 0.055 * longest * PRINT_FONT_PT / 8.0  # printed inches
    ncol = max(1, min(len(handles), int(0.95 * PRINT_WIDTH_IN / per_entry)))
    rows = math.ceil(len(handles) / ncol)
    ncol = math.ceil(len(handles) / rows)  # balanced rows
    legend = fig.legend(handles=handles, loc="upper center" if side == "bottom" else "lower center",
                        bbox_to_anchor=(0.5, 0.0 if side == "bottom" else 1.0), ncol=ncol, frameon=False,
                        prop={"size": PRINT_FONT_PT}, handlelength=1.2, handleheight=0.9,
                        borderpad=0.1, borderaxespad=0.0, labelspacing=0.3,
                        columnspacing=1.0, handletextpad=0.4)
    legend._viz_side = side


def _class_handles(view: DatasetView, classes=None) -> list:
    classes = view.classes if classes is None else classes
    return [Patch(facecolor=view.class_color(c), edgecolor="0.3", linewidth=0.4, label=_class_label(view, c))
            for c in classes]


def _region_handles(view: DatasetView, codes=(DEV, TEST, OTHER)) -> list:
    if view.official:
        return [Patch(facecolor=REGION_COLORS[DEV], edgecolor=REGION_EDGE, linewidth=0.4, label="Training set"),
                Patch(facecolor=REGION_COLORS[TEST], edgecolor=REGION_EDGE, linewidth=0.4, label="Test set")]
    return [Patch(facecolor=REGION_COLORS[code], edgecolor=REGION_EDGE, linewidth=0.4, label=name)
            for code, name in REGION_NAMES.items() if code in codes]


def _split_handles(splits) -> list:
    return [Patch(facecolor=SPLIT_COLORS[s], label=SPLIT_NAMES[s]) for s in splits]


def _scene_grid(view: DatasetView, n: int):
    """Panels of the whole scene: one column for very wide scenes, else up to four per row."""
    ncols = 1 if view.aspect >= 2.2 else 2 if view.aspect >= 1.2 else min(n, 5 if view.aspect < 0.8 else 4)
    if ncols == 4 and n == 5:
        ncols = 5  # one row of five instead of four plus one
    nrows = math.ceil(n / ncols)
    panel_w = PRINT_WIDTH_IN / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(PRINT_WIDTH_IN, (panel_w / view.aspect + 0.25) * nrows),
                             squeeze=False, gridspec_kw={"wspace": 0.05, "hspace": 0.15})
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig._viz_grid = axes
    return fig, axes.ravel()[:n]


def _full_ground_truth(view: DatasetView) -> np.ndarray:
    clean = view.to_scene(view.clean_train)
    if view.test_label_scene is not None:
        clean = np.where(clean != 0, clean, view.test_label_scene)
    return clean


def paper_scene(view: DatasetView, rep: Repeat, out: Path, dpi: int) -> None:
    """(a) image, (b) ground truth; Houston also (c) the official training / test sets.

    The spatial development / test regions of the other datasets change with the
    repeat, so they are drawn only in fig_repeats.
    """
    n = 3 if view.official else 2
    fig, axes = _scene_grid(view, n)
    _base(axes[0], view, dim=0)
    _letter(axes[0], 0, "RGB composite")
    _base(axes[1], view)
    _draw_labels(axes[1], view, _full_ground_truth(view), raster=True)
    _train_crop_outline(axes[1], view)
    _letter(axes[1], 1, "Ground truth")
    if view.official:
        _base(axes[2], view)
        _draw_regions(axes[2], view, view.region_map(rep))
        _train_crop_outline(axes[2], view)
        _letter(axes[2], 2, "Training / test sets")
    _legend(fig, _class_handles(view))
    if view.official:
        _legend(fig, _region_handles(view))
    _save(fig, out / "fig_scene.png", dpi)


def _first_source(view: DatasetView, *names: str) -> WeakLabelSource | None:
    have = {s.name: s for s in view.sources}
    for name in names:
        if name in have:
            return have[name]
    return None


def paper_weak_labels(view: DatasetView, rep: Repeat, out: Path, dpi: int,
                      window: tuple[int, int, int], filename: str = "fig_weak_labels.png") -> None:
    """One crop: image, the clean labels of A and one example of every kind of weak label.

    A is the fully supervised reference of the weak labels (the dev labels outside A carry
    none), so the reference panel shows A, not the full ground truth; the solid line is A's
    boundary, against which boundary noise shows.
    """
    r0, c0, size = window
    size = min(size, *view.scene_shape)
    r0 = min(max(0, r0), view.scene_shape[0] - size)
    c0 = min(max(0, c0), view.scene_shape[1] - size)
    crop = (slice(r0, r0 + size), slice(c0, c0 + size))
    rgb = view.rgb_window(r0, c0, size)
    annotated = view.annotated_set(rep)[crop]
    panels = [("RGB composite", None), ("Clean labels of A", view.reference_labels(rep)[crop])]
    for name in ("incomplete_labels_1percent", "incomplete_labels_10percent", "inaccurate_labels"):
        source = _first_source(view, name)
        if source is not None:
            panels.append((_setting(name), view.weak_label_scene(source, rep)[crop]))
    noise_type = None
    noisy = _first_source(view, "inaccurate_labels")
    if noisy is not None:
        mask_path = view.repeat_dir(noisy, rep) / "noise_type_mask.tif"
        if mask_path.is_file():
            noise_type = view.to_scene(_read_tif_label(mask_path))[crop]
            panels.append(("Noise type", noise_type))
    for name in ("point_labels", "scribble_labels"):
        source = _first_source(view, name)
        if source is not None:
            panels.append((_setting(name), view.weak_label_scene(source, rep)[crop]))
    ncols = 4 if len(panels) > 4 else len(panels)
    nrows = math.ceil(len(panels) / ncols)
    panel_w = PRINT_WIDTH_IN / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(PRINT_WIDTH_IN, (panel_w + 0.3) * nrows), squeeze=False,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.2})
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig._viz_grid = axes
    axes = axes.ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")
    cmap, norm = view.cmap
    outline = annotated.any() and not annotated.all()
    shown = set()
    for index, (ax, (title, label)) in enumerate(zip(axes, panels)):
        if label is None:
            _base(ax, view, dim=0, rgb=rgb)
        elif label is noise_type:
            overlay = np.ones((*label.shape, 3))
            for code in NOISE_NAMES:
                overlay[label == code] = matplotlib.colors.to_rgb(NOISE_GREYS[code])
            ax.imshow(overlay, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            _base(ax, view, rgb=rgb)
            shown |= set(np.unique(label).tolist())
            # Isolated labels (points, sparse incomplete pixels) as markers; scribbles as lines.
            if np.count_nonzero(label) < 200 and "scribble" not in title:
                ys, xs = np.nonzero(label)
                ax.scatter(xs, ys, c=label[ys, xs], cmap=cmap, norm=norm, s=9, edgecolors="black", linewidths=0.3)
            else:
                ax.imshow(label, cmap=cmap, norm=norm, interpolation="nearest")
        if outline and index > 0:
            _annotated_outline(ax, annotated)
        _letter(ax, index, title)
    _legend(fig, _class_handles(view, sorted(int(c) for c in shown - {0}) or None))
    handles = []
    if noise_type is not None:
        handles += [Patch(facecolor=NOISE_GREYS[c], edgecolor="0.3", linewidth=0.4, label=n)
                    for c, n in NOISE_NAMES.items()]
    if outline:
        handles.append(_annotated_handle())
    if handles:
        _legend(fig, handles)
    _save(fig, out / filename, dpi)


def _region_boundary(ax, view: DatasetView, rep: Repeat) -> None:
    """Dashed development / test border (non-official datasets; the fills are in fig_repeats)."""
    if view.official or not _few_tiles(view):
        return
    dev = _reduce((view.region_map(rep) == DEV).astype(np.uint8), view.factor)
    ax.contour(dev, levels=[0.5], colors=REGION_EDGE, linewidths=0.5, linestyles="--")


def _boundary_handle() -> matplotlib.lines.Line2D:
    return matplotlib.lines.Line2D([], [], color=REGION_EDGE, linestyle="--", linewidth=0.5,
                                   label="Development / test border")


def _draw_split_map(ax, view: DatasetView, source: WeakLabelSource, rep: Repeat) -> None:
    samples = view.samples(source, rep)
    _base(ax, view)
    _region_boundary(ax, view, rep)
    _train_crop_outline(ax, view)
    # Isolated labels (points, sparse incomplete pixels) as markers; lines and areas as pixels.
    lines = source.name.startswith("scribble")
    sparse = len(samples.coords["train"]) < 3000 and not lines
    if lines:
        _draw_split_mode(ax, view, samples, ("test", "unlabeled_train"))
        _draw_split_mode(ax, view, samples, ("train", "val"), alpha=1.0, grow=1 if view.factor == 1 else 0)
        return
    dense = ("test", "unlabeled_train") if sparse else ("train", "val", "test", "unlabeled_train")
    _draw_split_mode(ax, view, samples, dense)
    if sparse:
        for split in ("train", "val"):
            _draw_samples(ax, view, samples.coords[split], SPLIT_COLORS[split], size=4)


def paper_splits(view: DatasetView, sources: list[WeakLabelSource], rep: Repeat, out: Path, dpi: int) -> None:
    """Where the training / validation / unlabeled / test samples of each weak setting lie."""
    fig, axes = _scene_grid(view, len(sources))
    for index, (ax, source) in enumerate(zip(axes, sources)):
        _draw_split_map(ax, view, source, rep)
        _letter(ax, index, _setting(source.name))
    present = [s for s in SPLITS if any(s in view.samples(src, rep).coords and len(view.samples(src, rep).coords[s])
                                        for src in sources)]
    # Official datasets: the "regions" are the label pixels themselves, already shown by the splits.
    _legend(fig, _split_handles(present) + ([] if view.official or not _few_tiles(view) else [_boundary_handle()]))
    _save(fig, out / "fig_splits.png", dpi)


def paper_repeats(view: DatasetView, out: Path, dpi: int) -> None:
    """Development / test regions of every repeat.

    Official datasets keep one training / test split, so their repeats differ
    only in the sampled labels: shown with the point labels' training /
    validation samples instead.
    """
    fig, axes = _scene_grid(view, len(view.repeats))
    source = _first_source(view, "point_labels", *(s.name for s in view.sources))
    codes = set()
    for index, (ax, rep) in enumerate(zip(axes, view.repeats)):
        _base(ax, view)
        if view.official:
            samples = view.samples(source, rep)
            for split in ("train", "val"):
                _draw_samples(ax, view, samples.coords[split], SPLIT_COLORS[split], size=4,
                              as_raster=len(samples.coords[split]) > 3000)
        else:
            _draw_regions(ax, view, view.region_map(rep))
            codes |= set(np.unique(view.region_map(rep)).tolist())
        _train_crop_outline(ax, view)
        _letter(ax, index, f"Repeat {index + 1}")
    _legend(fig, _split_handles(("train", "val")) if view.official else _region_handles(view, codes))
    _save(fig, out / "fig_repeats.png", dpi)


def _transitions(view: DatasetView, source: WeakLabelSource, rep: Repeat) -> np.ndarray:
    """Row-normalised A -> noisy matrix over the pixels of A; rows: classes of A, columns: unlabelled + classes."""
    classes = view.classes
    reference = view.reference_labels(rep)
    label = view.weak_label_scene(source, rep)
    inside = reference != 0
    lut = np.zeros(int(max(reference.max(), label.max(), max(classes))) + 1, dtype=np.int64)
    lut[classes] = np.arange(1, len(classes) + 1)
    matrix = np.zeros((len(classes) + 1, len(classes) + 1))
    np.add.at(matrix, (lut[reference[inside]], lut[label[inside]]), 1)
    matrix = matrix[1:]
    rows = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)


NOISE_SOURCES = (("symmetric_noise_labels", "Symmetric"), ("asymmetric_noise_labels", "Asymmetric"),
                 ("boundary_noise_labels", "Boundary"), ("inaccurate_labels", "Mixed"))


def paper_noise(view: DatasetView, rep: Repeat, out: Path, dpi: int,
                window: tuple[int, int, int], filename: str = "fig_noise.png") -> None:
    """Top: one crop of the clean labels of A and of every noise type, with A's boundary;
    bottom: their label transitions over A."""
    sources = [(view.source(name), title) for name, title in NOISE_SOURCES
               if name in {s.name for s in view.sources}]
    if not sources:
        print(f"[{view.name}] no inaccurate labels; skipping fig_noise.")
        return
    r0, c0, size = window
    size = min(size, *view.scene_shape)
    r0 = min(max(0, r0), view.scene_shape[0] - size)
    c0 = min(max(0, c0), view.scene_shape[1] - size)
    crop = (slice(r0, r0 + size), slice(c0, c0 + size))
    rgb = view.rgb_window(r0, c0, size)
    annotated = view.annotated_set(rep)[crop]
    ncols = len(sources) + 1
    panel_w = PRINT_WIDTH_IN / ncols
    fig, axes = plt.subplots(2, ncols, figsize=(PRINT_WIDTH_IN, 2 * (panel_w + 0.3)), squeeze=False,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.2})
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig._viz_grid = axes
    cmap, norm = view.cmap
    shown = set()
    # The noisy labels are made from the clean labels of A: that is the reference panel, and
    # A's boundary on every panel shows where the boundary noise grew or receded.
    panels = [("Clean labels of A", view.reference_labels(rep)[crop])] + [
        (title, view.weak_label_scene(s, rep)[crop]) for s, title in sources]
    for index, (ax, (title, label)) in enumerate(zip(axes[0], panels)):
        _base(ax, view, rgb=rgb)
        ax.imshow(label, cmap=cmap, norm=norm, interpolation="nearest")
        _annotated_outline(ax, annotated)
        shown |= set(np.unique(label).tolist())
        _letter(ax, index, title)
    classes = view.classes
    step = max(1, math.ceil(len(classes) / 8))
    ticks = [i for i, c in enumerate(classes) if i % step == 0]
    # Only the errors are coloured: the diagonal (labels kept) is grey and the shared,
    # square-root colour scale spans the off-diagonal entries, so small confusions show.
    matrices = []
    for source, _ in sources:
        matrix = _transitions(view, source, rep)
        rows = np.arange(len(classes))
        matrix[rows, rows + 1] = np.nan
        matrices.append(matrix)
    top = max(float(np.nanmax(m)) for m in matrices) or 1.0
    norm_off = matplotlib.colors.PowerNorm(gamma=0.5, vmin=0, vmax=top)
    cmap_off = plt.get_cmap("viridis").copy()
    cmap_off.set_bad("0.85")
    image = None
    for index, (ax, (source, title), matrix) in enumerate(zip(axes[1, 1:], sources, matrices), start=len(panels)):
        image = ax.imshow(matrix, cmap=cmap_off, norm=norm_off)
        ax.set_xticks([0] + [i + 1 for i in ticks], ["U"] + [str(classes[i]) for i in ticks])
        ax.set_yticks(ticks, [str(classes[i]) for i in ticks] if index == len(panels) else [])
        ax.tick_params(length=0, pad=1)
        ax.set_xlabel("Noisy label")
        if index == len(panels):
            ax.set_ylabel("Clean label of A")
        _letter(ax, index, f"{title} transitions")
    # Colour bar in the free first cell of the bottom row.
    holder = axes[1, 0]
    holder.axis("off")
    cax = holder.inset_axes([0.45, 0.08, 0.1, 0.84])
    fig.colorbar(image, cax=cax, label="Fraction relabelled")
    cax.yaxis.set_ticks_position("left")
    cax.yaxis.set_label_position("left")
    _legend(fig, _class_handles(view, sorted(int(c) for c in shown - {0}) or None))
    if annotated.any() and not annotated.all():
        _legend(fig, [_annotated_handle()])
    _save(fig, out / filename, dpi)


def _compact(value: float) -> str:
    return f"{value / 1000:.0f}k" if value >= 10000 else f"{value / 1000:.1f}k" if value >= 1000 else f"{value:.0f}"


def paper_statistics(view: DatasetView, out: Path, dpi: int) -> None:
    """Training labels per class and setting (mean over repeats)."""
    classes = view.classes
    columns = [s for s in view.sources if s.weak_type != "inaccurate_labels" or s.name == "inaccurate_labels"]
    ticks = [_rate(s.name) or {"inaccurate_labels": "Noisy", "point_labels": "Points",
                               "scribble_labels": "Scribbles"}.get(s.name, _short(s.name)) for s in columns]
    table = np.zeros((len(classes), len(columns)))
    for j, source in enumerate(columns):
        per_repeat = [[int(view.split_metadata(source, rep)["split_counts"]["train"]["by_class"].get(str(c), 0))
                       for c in classes] for rep in view.repeats]
        table[:, j] = np.mean(per_repeat, axis=0)
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH_IN * min(1.0, 0.35 + 0.06 * len(columns)),
                                    0.8 + 0.17 * len(classes)))
    axes = np.array([[ax]])
    ax = axes[0, 0]
    ax.imshow(np.log1p(table), cmap="Blues", aspect="auto")
    for (i, j), v in np.ndenumerate(table):
        ax.text(j, i, _compact(v), ha="center", va="center", color=_cell_text_color(v, table) if v else "red")
    ax.set_xticks(range(len(columns)), ticks, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), [f"{c} {_class_label(view, c)}" for c in classes])
    n_incomplete = sum(1 for s in columns if _rate(s.name))
    if n_incomplete:
        ax.axvline(n_incomplete - 0.5, color="white", linewidth=1.5)
    ax.tick_params(length=0)
    ax.set_title("Training labels per class")
    _tight(fig)
    _save(fig, out / "fig_statistics.png", dpi)


# ------------------------------------------------------------------------ CLI
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=None, help="Hyper_Weak root (default: data.dataset_root).")
    parser.add_argument("--dataset", nargs="+", default=["Pavia_University"],
                        help=f"Dataset(s), or 'all' for {', '.join(DEFAULT_DATASETS)}.")
    parser.add_argument("--plots", nargs="+", default=list(PAPER_PLOTS),
                        choices=list(PAPER_PLOTS) + list(PLOTS) + ["paper", "check"],
                        help="Paper figures (default, 'paper' = all of them) and/or check figures "
                             "('check' = all of them, written to <output>/<dataset>/check/).")
    parser.add_argument("--weak-label", nargs="+", default=["incomplete_labels_1percent", "inaccurate_labels", "point_labels", "scribble_labels"],
                        help="Weak label(s) for splits (paper) and split/repeats/zoom (check), or 'all'.")
    parser.add_argument("--repeat", type=int, default=0, help="Repeat index for overview/weak/split/zoom/noise.")
    parser.add_argument("--zoom", type=int, nargs=3, metavar=("ROW", "COL", "SIZE"), default=None,
                        help="Zoom window in test-scene pixels (default: densest window of the samples).")
    parser.add_argument("--max-display", type=int, default=1600, help="Longest displayed side of whole-scene maps.")
    parser.add_argument("--dpi", type=int, default=300, help="Pixels per printed inch (at --print-width).")
    parser.add_argument("--print-width", type=float, default=PRINT_WIDTH_IN,
                        help="Width in inches each figure gets in the paper (7.16 double column, 3.5 single).")
    parser.add_argument("--print-font-pt", type=float, default=PRINT_FONT_PT,
                        help="Text size in points as printed at --print-width.")
    parser.add_argument("--print-max-height", type=float, default=PRINT_MAX_HEIGHT_IN,
                        help="Printed height cap in inches; taller figures are printed narrower.")
    parser.add_argument("--no-region-check", action="store_true",
                        help="Draw recomputed dev regions even if their hash differs from weak_metadata.json.")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    global PRINT_WIDTH_IN, PRINT_FONT_PT, PRINT_MAX_HEIGHT_IN
    PRINT_WIDTH_IN, PRINT_FONT_PT, PRINT_MAX_HEIGHT_IN = args.print_width, args.print_font_pt, args.print_max_height
    if args.root:
        set_data_roots(dataset_root=args.root)
    root = get_dataset_root()
    datasets = list(DEFAULT_DATASETS) if args.dataset == ["all"] else args.dataset
    for name in datasets:
        view = DatasetView(name, root / name, args.max_display, check_regions=not args.no_region_check)
        if not view.dataset_dir.is_dir():
            print(f"Skipping {name}: {view.dataset_dir} does not exist.")
            continue
        out = Path(args.output_dir) / name
        rep = view.repeat(args.repeat)
        weak_names = [s.name for s in view.sources] if args.weak_label == ["all"] else args.weak_label
        selected = [view.source(n) for n in weak_names if n in {s.name for s in view.sources}]
        for n in set(weak_names) - {s.name for s in selected}:
            print(f"[{name}] no weak label {n!r}; skipped.")
        plots = set(args.plots)
        if "paper" in plots:
            plots |= set(PAPER_PLOTS)
        if "check" in plots:
            plots |= set(PLOTS)
        window = tuple(args.zoom) if args.zoom else None
        if "scene" in plots:
            paper_scene(view, rep, out, args.dpi)
        candidates = {}
        if "weak_labels" in plots:
            if window:
                paper_weak_labels(view, rep, out, args.dpi, window)
            else:
                # Three candidate crops; pick one and pass it back with --zoom ROW COL SIZE.
                wins = [(r, c, 96) for r, c in _weak_label_windows(view, rep)]
                candidates["fig_weak_labels"] = wins
                for i, win in enumerate(wins, start=1):
                    paper_weak_labels(view, rep, out, args.dpi, win, f"fig_weak_labels_c{i}.png")
        if "splits" in plots and selected:
            paper_splits(view, selected, rep, out, args.dpi)
        mixed = _first_source(view, "inaccurate_labels")
        if "noise_labels" in plots and mixed is not None:
            if window:
                paper_noise(view, rep, out, args.dpi, window)
            else:
                wins = [(r, c, 128) for r, c in _noise_windows(view, rep, mixed)]
                candidates["fig_noise"] = wins
                for i, win in enumerate(wins, start=1):
                    paper_noise(view, rep, out, args.dpi, win, f"fig_noise_c{i}.png")
        if candidates:
            out.mkdir(parents=True, exist_ok=True)
            (out / "crop_candidates.json").write_text(json.dumps(
                {fig: {f"c{i}": {"row": r, "col": c, "size": s} for i, (r, c, s) in enumerate(wins, start=1)}
                 for fig, wins in candidates.items()}, indent=2), encoding="utf-8")
        if "repeat_maps" in plots:
            paper_repeats(view, out, args.dpi)
        if "statistics" in plots:
            paper_statistics(view, out, args.dpi)
        out = out / "check"
        if "overview" in plots:
            plot_overview(view, rep, out, args.dpi)
        if "weak" in plots:
            plot_weak(view, rep, out, args.dpi)
        for source in selected:
            if "split" in plots:
                plot_split(view, source, rep, out, args.dpi)
            if "repeats" in plots:
                plot_repeats(view, source, out, args.dpi)
            if "zoom" in plots:
                plot_zoom(view, source, rep, out, args.dpi, window)
        if "noise" in plots:
            plot_noise(view, rep, out, args.dpi)
        if "coverage" in plots:
            plot_coverage(view, out, args.dpi)


if __name__ == "__main__":
    main()
