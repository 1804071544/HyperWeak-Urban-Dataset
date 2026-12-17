"""Dataset root and raw-data folder of the generators.

The dataset root (where the generated datasets are written and read) comes from,
in order: ``set_data_roots`` (the ``--dataset-root`` / ``--root`` options), the
``HYPERWEAK_DATASET_ROOT`` environment variable, ``data.dataset_root`` in
``configs/paths.yaml``. The raw data (one folder per source dataset) is
``<dataset root>/Raw_Data`` unless ``--raw-root`` / ``HYPERWEAK_RAW_ROOT`` says otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
RAW_DATA_DIRNAME = "Raw_Data"
DATASET_ROOT_ENV_VAR = "HYPERWEAK_DATASET_ROOT"
RAW_ROOT_ENV_VAR = "HYPERWEAK_RAW_ROOT"

_DATASET_ROOT_OVERRIDE: Path | None = None
_RAW_DATA_ROOT_OVERRIDE: Path | None = None


def set_data_roots(
    *,
    dataset_root: str | Path | None = None,
    raw_data_root: str | Path | None = None,
) -> None:
    """Override the configured roots for this process (e.g. from a CLI); ``None`` clears an override."""
    global _DATASET_ROOT_OVERRIDE, _RAW_DATA_ROOT_OVERRIDE
    _DATASET_ROOT_OVERRIDE = Path(dataset_root) if dataset_root is not None else None
    _RAW_DATA_ROOT_OVERRIDE = Path(raw_data_root) if raw_data_root is not None else None


def _configured_dataset_root() -> Path:
    env = os.environ.get(DATASET_ROOT_ENV_VAR)
    if env:
        return Path(env)
    if PATHS_CONFIG.is_file():
        import yaml

        config = yaml.safe_load(PATHS_CONFIG.read_text(encoding="utf-8")) or {}
        root = (config.get("data") or {}).get("dataset_root")
        if root:
            return Path(root)
    raise ValueError(
        f"No dataset root: pass --dataset-root, set {DATASET_ROOT_ENV_VAR} or data.dataset_root in {PATHS_CONFIG}."
    )


def get_dataset_root() -> Path:
    """Root holding one folder per generated dataset."""
    if _DATASET_ROOT_OVERRIDE is not None:
        return _DATASET_ROOT_OVERRIDE
    return _configured_dataset_root()


def get_raw_data_dir() -> Path:
    """Folder holding one raw folder per source dataset (``<dataset root>/Raw_Data`` by default)."""
    if _RAW_DATA_ROOT_OVERRIDE is not None:
        return _RAW_DATA_ROOT_OVERRIDE
    env = os.environ.get(RAW_ROOT_ENV_VAR)
    if env:
        return Path(env)
    return get_dataset_root() / RAW_DATA_DIRNAME
