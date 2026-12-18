"""Paths and configuration loading."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RASTERS = DATA / "features" / "rasters"
VECTORS = DATA / "features" / "vectors"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
MODELS = OUTPUTS / "models"
PREDICTIONS = OUTPUTS / "predictions"
UPLOADS = DATA / "uploads"

for _p in (PROCESSED, FIGURES, MODELS, PREDICTIONS, UPLOADS):
    _p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def listings_path() -> Path:
    cfg = load_config()["data"]
    return ROOT / (cfg["demo_listings"] if cfg["demo_mode"] else cfg["raw_listings"])
