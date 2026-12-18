"""End-to-end steps shared by the scripts and the web application."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely import contains_xy
from shapely.geometry import box

from .config import PREDICTIONS, PROCESSED, VECTORS, load_config
from .features import SPATIAL_FEATURES, FeatureStore
from .model import build_X, predict_unit
from .schema import clean_listings

PUBLIC_COLS = ["ilan_no", "ilan_tarihi", "mahalle", "latitude", "longitude", "x", "y", "fiyat_tl", "m2",
               "imar_durumu", "emsal", "gabari", "tapu_durumu", "kimden", "unit_tl_m2"]


def study_area(crs=None) -> gpd.GeoDataFrame:
    p = VECTORS / "study_area.geojson"
    if p.exists():
        g = gpd.read_file(p)
    else:
        g = gpd.GeoDataFrame(geometry=[box(*load_config()["study_area"]["bbox"])], crs="EPSG:4326")
    return g.to_crs(crs) if crs else g


def pseudonymise(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the real İlan No with a stable pseudonymous id (L0001…) and drop URLs.

    The mapping real İlan No + URL -> id is written to data/private/ (git-ignored) for the
    private report appendix."""
    df = df.reset_index(drop=True).copy()
    if "url" in df or df["ilan_no"].notna().any():
        mapping = pd.DataFrame({"ilan_no": [f"L{i + 1:04d}" for i in range(len(df))],
                                "real_ilan_no": df.get("ilan_no"), "url": df.get("url")})
        (PROCESSED.parent / "private").mkdir(exist_ok=True)
        mapping.to_csv(PROCESSED.parent / "private" / "listing_id_mapping_PRIVATE.csv", index=False)
    df["ilan_no"] = [f"L{i + 1:04d}" for i in range(len(df))]
    return df.drop(columns=[c for c in ("url",) if c in df])


def build_dataset(raw: pd.DataFrame, store: FeatureStore, pseudonymise_ids: bool = True) -> gpd.GeoDataFrame:
    """Clean listings, drop invalid rows and outliers, join all features. One row = one parcel."""
    df = clean_listings(raw)
    n0 = len(df)
    df = df.dropna(subset=["latitude", "longitude", "fiyat_tl", "m2"])
    df = df[(df.fiyat_tl > 0) & (df.m2 > 0)]
    lon0, lat0, lon1, lat1 = load_config()["study_area"]["bbox"]
    out = ~(df.longitude.between(lon0, lon1) & df.latitude.between(lat0, lat1))
    if out.any():
        print(f"[dataset] WARNING {int(out.sum())} listing(s) outside the study area dropped: "
              f"{df.loc[out, 'ilan_no'].astype(str).tolist()[:20]} (check coordinates / lat-lon order)")
        df = df[~out]
    # remove gross price outliers (likely typing errors) with a log-IQR rule
    lu = np.log(df.unit_tl_m2)
    q1, q3 = lu.quantile([0.25, 0.75])
    df = df[(lu >= q1 - 3 * (q3 - q1)) & (lu <= q3 + 3 * (q3 - q1))]
    df = df.drop_duplicates(subset=["latitude", "longitude", "fiyat_tl", "m2"])
    print(f"[dataset] {n0} raw listings -> {len(df)} after cleaning")
    if pseudonymise_ids:
        df = pseudonymise(df)
    x, y = store.project(df.longitude.values, df.latitude.values)
    df["x"], df["y"] = np.round(x, 2), np.round(y, 2)
    spatial = store.compute(df.longitude.values, df.latitude.values)
    out = pd.concat([df.reset_index(drop=True)[[c for c in PUBLIC_COLS if c in df]], spatial], axis=1)
    return gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out.longitude, out.latitude), crs="EPSG:4326")


def model_matrix(gdf: pd.DataFrame) -> pd.DataFrame:
    return build_X(gdf, gdf[SPATIAL_FEATURES])


# ------------------------------------------------------------------ grid mapping
def _to_lonlat(x, y):
    from pyproj import Transformer
    t = Transformer.from_crs(load_config()["study_area"]["projected_crs"], "EPSG:4326", always_xy=True)
    lon, lat = t.transform(x, y)
    return np.asarray(lon), np.asarray(lat)


def make_grid(res_m: float | None = None):
    cfg = load_config()
    res_m = res_m or cfg["model"]["grid_resolution_m"]
    sa = study_area(cfg["study_area"]["projected_crs"])
    geom = sa.union_all()
    minx, miny, maxx, maxy = geom.bounds
    minx, miny = np.floor(minx / res_m) * res_m, np.floor(miny / res_m) * res_m
    nx, ny = int(np.ceil((maxx - minx) / res_m)), int(np.ceil((maxy - miny) / res_m))
    xs = minx + (np.arange(nx) + 0.5) * res_m
    ys = miny + ny * res_m - (np.arange(ny) + 0.5) * res_m   # top -> bottom
    X, Y = np.meshgrid(xs, ys)
    inside = contains_xy(geom, X, Y)
    transform = from_origin(minx, miny + ny * res_m, res_m, res_m)
    return X, Y, inside, transform


def reference_rows(n: int, overrides: dict | None = None) -> pd.DataFrame:
    ref = dict(load_config()["model"]["reference_parcel"])
    ref.update(overrides or {})
    d = pd.DataFrame({"m2": [ref["area_m2"]] * n, "emsal": ref["emsal"], "gabari": ref["gabari"],
                      "imar_durumu": ref["imar_durumu"], "tapu_durumu": ref["tapu_durumu"],
                      "kimden": "Emlak Ofisinden"})
    return d


def predict_grid(bundle, store: FeatureStore, overrides: dict | None = None, extra_geoms=None,
                 res_m: float | None = None, tag: str | None = None, chunk: int = 150_000):
    """Predict TL/m² for a reference parcel on every grid cell; index = 100 * value / median."""
    cfg = load_config()
    X, Y, inside, transform = make_grid(res_m)
    lon, lat = _to_lonlat(X[inside], Y[inside])
    pred = np.empty(len(lon), dtype="float64")
    for i in range(0, len(lon), chunk):   # chunks keep memory low enough for small hosted servers
        sl = slice(i, i + chunk)
        spatial = store.compute(lon[sl], lat[sl], extra_geoms)
        pred[sl] = predict_unit(bundle, build_X(reference_rows(len(spatial), overrides), spatial))
    value = np.full(X.shape, np.nan, dtype="float32")
    value[inside] = pred
    median = float(np.nanmedian(pred))
    index = (value / median * 100).astype("float32")
    cells = pd.DataFrame({"x": X[inside], "y": Y[inside], "longitude": lon, "latitude": lat,
                          "pred_tl_m2": pred, "price_index": pred / median * 100}).astype("float32")
    if tag:
        write_grid_tif(value, transform, PREDICTIONS / f"value_grid_{tag}.tif")
        write_grid_tif(index, transform, PREDICTIONS / f"price_index_{tag}.tif")
        cells.round(3).to_csv(PREDICTIONS / f"grid_predictions_{tag}.csv", index=False)
    return {"value": value, "index": index, "transform": transform, "median": median, "cells": cells}


def load_grid(version: str):
    """Load a stored grid prediction (written by predict_grid(tag=version)); None if missing or stale."""
    pv, pi = PREDICTIONS / f"value_grid_{version}.tif", PREDICTIONS / f"price_index_{version}.tif"
    if not (pv.exists() and pi.exists()):
        return None
    X, Y, inside, transform = make_grid()
    with rasterio.open(pv) as a, rasterio.open(pi) as b:
        value, index = a.read(1), b.read(1)
        if value.shape != X.shape or a.transform != transform:
            return None
    cfg = load_config()
    lon, lat = _to_lonlat(X[inside], Y[inside])
    pred = value[inside].astype(float)
    median = float(np.nanmedian(pred))
    cells = pd.DataFrame({"x": X[inside], "y": Y[inside], "longitude": lon, "latitude": lat,
                          "pred_tl_m2": pred, "price_index": pred / median * 100}).astype("float32")
    return {"value": value, "index": index, "transform": transform, "median": median, "cells": cells}


def write_grid_tif(arr, transform, path):
    crs = load_config()["study_area"]["projected_crs"]
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=np.nan, compress="deflate") as dst:
        dst.write(arr.astype("float32"), 1)


def mahalle_index(grid: dict) -> gpd.GeoDataFrame | None:
    """Median predicted TL/m² per mahalle (data/features/vectors/mahalle.geojson), by rasterising the
    mahalle polygons onto the prediction grid (light on memory)."""
    from rasterio.features import rasterize
    p = VECTORS / "mahalle.geojson"
    if not p.exists():
        return None
    mh = gpd.read_file(p)
    name_col = next((c for c in ("name", "ad", "mahalle", "NAME") if c in mh), mh.columns[0])
    mh = mh[[name_col, "geometry"]].rename(columns={name_col: "mahalle"}).reset_index(drop=True)
    value = grid["value"]
    ids = rasterize(((g, i + 1) for i, g in enumerate(mh.to_crs(load_config()["study_area"]["projected_crs"]).geometry)),
                    out_shape=value.shape, transform=grid["transform"], fill=0, dtype="int32")
    ok = (ids > 0) & np.isfinite(value)
    s = pd.Series(value[ok]).groupby(ids[ok]).median()
    mh["pred_tl_m2"] = (mh.index + 1).map(s)
    mh["price_index"] = mh.pred_tl_m2 / grid["median"] * 100
    return mh.dropna(subset=["pred_tl_m2"]).to_crs(4326)


# log-spaced classes: land values span two orders of magnitude between farmland and the town centre
INDEX_BINS = [50, 100, 200, 400, 800, 1600, 3200]
INDEX_LABELS = ["< 50", "50–100", "100–200", "200–400", "400–800", "800–1,600", "1,600–3,200", "> 3,200"]
INDEX_COLORS = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#99000d"]


def value_class(pred_index) -> np.ndarray:
    """Value class from the price index (study-area median = 100)."""
    return np.array(INDEX_LABELS, dtype=object)[np.digitize(np.asarray(pred_index, float), INDEX_BINS)]


def fair_price_label(asking_unit, predicted_unit, band: float | None = None):
    band = band if band is not None else load_config()["model"]["fair_band"]
    diff = (np.asarray(asking_unit) - np.asarray(predicted_unit)) / np.asarray(predicted_unit)
    lab = np.where(diff < -band, "Underpriced", np.where(diff > band, "Overpriced", "Fair"))
    return lab, diff
