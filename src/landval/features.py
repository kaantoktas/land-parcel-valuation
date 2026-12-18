"""Offline feature computation for any location.

All feature layers live in data/features (rasters exported once from Google Earth
Engine, vectors downloaded once from OpenStreetMap). Nothing here calls an external
service, so the web application can compute features for any clicked point.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol
from scipy.signal import fftconvolve
from shapely import STRtree, points as shp_points

from .config import RASTERS, UPLOADS, VECTORS, load_config

SPATIAL_FEATURES = [
    "ndvi", "ndbi", "mndwi", "viirs", "elevation", "slope", "builtup_share", "builtup_change",
    "landcover",
    "dist_center_m", "dist_main_road_m", "dist_transit_m", "dist_school_m",
    "dist_hospital_m", "dist_park_m", "dist_river_m",
]


def _disk(radius_px: float) -> np.ndarray:
    r = max(1, int(np.ceil(radius_px)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= radius_px * radius_px + 1e-9).astype(float)


@dataclass
class _Raster:
    arr: np.ndarray          # focal (buffer) mean or raw values
    transform: object
    crs: object
    to_raster: Transformer = field(repr=False)


class FeatureStore:
    """Loads every feature layer once and samples features for arrays of lon/lat."""

    def __init__(self):
        cfg = load_config()
        self.cfg = cfg
        self.crs = cfg["study_area"]["projected_crs"]
        self.to_proj = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self.buffer_m = cfg["features"]["buffer_m"]
        self.rasters: dict[str, _Raster] = {}
        for name, fn in cfg["features"]["rasters"].items():
            self.rasters[name] = self._load_raster(RASTERS / fn, focal=True)
        self.rasters["landcover"] = self._load_raster(RASTERS / cfg["features"]["landcover_raster"], focal=False)
        cx, cy = self.to_proj.transform(*cfg["study_area"]["city_centre"])
        self.centre = np.array([cx, cy])
        self.vectors: dict[str, gpd.GeoSeries] = {}
        self.trees: dict[str, STRtree] = {}
        for name in cfg["features"]["vectors"]:
            self.reload_vector(name)

    # ------------------------------------------------------------------ loading
    def _load_raster(self, path, focal: bool) -> _Raster:
        with rasterio.open(path) as src:
            arr = src.read(1).astype("float64")
            nod = src.nodata
            transform, crs = src.transform, src.crs
        valid = np.isfinite(arr) if nod is None else (np.isfinite(arr) & (arr != nod))
        if focal:
            px = abs(transform.a)
            if crs.is_geographic:          # degrees -> metres (approx.)
                px = px * 111_320 * np.cos(np.radians(transform.f))
            k = _disk(self.buffer_m / px)
            num = fftconvolve(np.where(valid, arr, 0.0), k, mode="same")
            den = fftconvolve(valid.astype(float), k, mode="same")
            with np.errstate(invalid="ignore", divide="ignore"):
                arr = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
        else:
            arr = np.where(valid, arr, np.nan)
        return _Raster(arr.astype("float32"), transform, crs, Transformer.from_crs("EPSG:4326", crs, always_xy=True))

    def vector_files(self, name: str) -> list:
        base = VECTORS / self.cfg["features"]["vectors"][name]
        extra = sorted((UPLOADS / "vectors").glob(f"{name}__*.geojson")) if (UPLOADS / "vectors").exists() else []
        return [base, *extra]

    def reload_vector(self, name: str):
        parts = []
        for p in self.vector_files(name):
            if p.exists():
                g = gpd.read_file(p)
                if g.crs is None:
                    g = g.set_crs("EPSG:4326")
                parts.append(g.to_crs(self.crs).geometry)
        geoms = pd.concat(parts, ignore_index=True) if parts else gpd.GeoSeries([], crs=self.crs)
        geoms = geoms[~geoms.is_empty & geoms.notna()]
        self.vectors[name] = gpd.GeoSeries(geoms.values, crs=self.crs)
        self.trees[name] = STRtree(self.vectors[name].values)

    # ------------------------------------------------------------------ sampling
    def _sample(self, r: _Raster, lon, lat) -> np.ndarray:
        x, y = r.to_raster.transform(lon, lat)
        rows, cols = rowcol(r.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        out = np.full(len(rows), np.nan)
        ok = (rows >= 0) & (rows < r.arr.shape[0]) & (cols >= 0) & (cols < r.arr.shape[1])
        out[ok] = r.arr[rows[ok], cols[ok]]
        return out

    def _nearest_distance(self, name: str, pts, extra=None) -> np.ndarray:
        d = np.full(len(pts), np.inf)
        trees = [self.trees[name]] if len(self.vectors[name]) else []
        if extra is not None and len(extra):
            trees.append(STRtree(np.asarray(extra)))
        for tree in trees:
            # results are (input index, tree index) pairs; place them by input index (an input can be
            # missing, e.g. a point lying exactly on a feature boundary in some GEOS versions, or repeated on ties)
            idx, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
            np.minimum.at(d, idx[0], np.asarray(dist, dtype=float))
            missing = np.isinf(d)
            if missing.any():   # fall back to an exact distance computation for those points
                geoms = tree.geometries
                d[missing] = [min(p.distance(g) for g in geoms) for p in pts[missing]]
        d[np.isinf(d)] = np.nan
        return d

    def compute(self, lon, lat, extra_geoms: dict | None = None) -> pd.DataFrame:
        """Spatial features for points. extra_geoms = {layer: [shapely geoms in projected CRS]} for scenarios."""
        lon = np.atleast_1d(np.asarray(lon, dtype=float))
        lat = np.atleast_1d(np.asarray(lat, dtype=float))
        extra_geoms = extra_geoms or {}
        x, y = self.to_proj.transform(lon, lat)
        pts = shp_points(np.c_[x, y])
        f = {name: self._sample(r, lon, lat) for name, r in self.rasters.items()}
        f["dist_center_m"] = np.hypot(x - self.centre[0], y - self.centre[1])
        for name in self.vectors:
            f[f"dist_{name}_m"] = self._nearest_distance(name, pts, extra_geoms.get(name))
        df = pd.DataFrame(f)
        return df[SPATIAL_FEATURES]

    def project(self, lon, lat):
        return self.to_proj.transform(np.asarray(lon, float), np.asarray(lat, float))
