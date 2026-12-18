"""Data upload handling and model update (retraining) used by the web application."""
from __future__ import annotations

import io
import json
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from .config import PROCESSED, UPLOADS, load_config
from .features import FeatureStore
from .model import (fit_final, load_bundle, metrics, predict_unit, save_bundle, save_oof, spatial_blocks, spatial_cv,
                    tune_and_compare)
from .pipeline import build_dataset, model_matrix
from .schema import validate_listings

UPLOADED_LISTINGS = UPLOADS / "listings_uploaded.csv"


def read_table(file_name: str, data: bytes) -> tuple[pd.DataFrame | None, list[str]]:
    """Read an uploaded CSV or GeoJSON into a DataFrame with latitude/longitude columns."""
    name = file_name.lower()
    try:
        if name.endswith(".csv"):
            text = data.decode("utf-8-sig")
            sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
            return pd.read_csv(io.StringIO(text), sep=sep, dtype=str), []
        if name.endswith((".geojson", ".json")):
            g = gpd.read_file(io.BytesIO(data))
            if g.crs is None:
                g = g.set_crs(4326)
            g = g.to_crs(4326)
            if not (g.geom_type == "Point").all():
                return None, ["Listings GeoJSON must contain Point geometries only."]
            df = pd.DataFrame(g.drop(columns="geometry"))
            df["longitude"], df["latitude"] = g.geometry.x, g.geometry.y
            return df.astype({c: str for c in df.columns if c not in ("latitude", "longitude")}), []
    except Exception as e:  # noqa: BLE001
        return None, [f"Could not read the file: {e}"]
    return None, ["Unsupported file type. Upload a .csv or .geojson file."]


def validate_upload(df: pd.DataFrame) -> list[str]:
    return validate_listings(df, require_price=True)


def save_uploaded_listings(df: pd.DataFrame) -> int:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop(columns=[c for c in ("url",) if c in df])          # never keep URLs
    df["upload_batch"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    if UPLOADED_LISTINGS.exists():
        df = pd.concat([pd.read_csv(UPLOADED_LISTINGS, dtype=str), df.astype(str)], ignore_index=True)
    df.to_csv(UPLOADED_LISTINGS, index=False)
    return len(df)


def uploaded_dataset(store: FeatureStore) -> gpd.GeoDataFrame | None:
    if not UPLOADED_LISTINGS.exists():
        return None
    raw = pd.read_csv(UPLOADED_LISTINGS, dtype=str)
    g = build_dataset(raw, store, pseudonymise_ids=False)
    g["ilan_no"] = [f"U{i + 1:04d}" for i in range(len(g))]
    g["source"] = "uploaded"
    return g


def training_dataset(store: FeatureStore) -> gpd.GeoDataFrame:
    base = gpd.read_file(PROCESSED / "value_points.gpkg")
    base["source"] = "original"
    up = uploaded_dataset(store)
    if up is not None and len(up):
        base = pd.concat([base, up.to_crs(base.crs)], ignore_index=True)
    return gpd.GeoDataFrame(base, geometry="geometry", crs="EPSG:4326")


def validate_vector_upload(file_name: str, data: bytes) -> tuple[gpd.GeoDataFrame | None, list[str]]:
    """Feature-layer upload: GeoJSON (any geometry) or CSV with latitude/longitude (points)."""
    errs = []
    try:
        if file_name.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(data))
            df.columns = [c.lower().strip() for c in df.columns]
            if not {"latitude", "longitude"} <= set(df.columns):
                return None, ["Feature CSV must have 'latitude' and 'longitude' columns."]
            g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(pd.to_numeric(df.longitude, errors="coerce"),
                                                                 pd.to_numeric(df.latitude, errors="coerce")),
                                 crs=4326)
        elif file_name.lower().endswith((".geojson", ".json")):
            g = gpd.read_file(io.BytesIO(data))
            g = (g.set_crs(4326) if g.crs is None else g).to_crs(4326)
        else:
            return None, ["Unsupported file type. Upload .geojson or .csv."]
    except Exception as e:  # noqa: BLE001
        return None, [f"Could not read the file: {e}"]
    if len(g) == 0:
        return None, ["The file has no features."]
    bad = g.geometry.isna() | g.geometry.is_empty | ~g.geometry.is_valid
    if bad.any():
        errs.append(f"{int(bad.sum())} feature(s) have empty or invalid geometry (rows {list(np.where(bad)[0][:10] + 1)}).")
    bb = box(*load_config()["study_area"]["bbox"]).buffer(0.05)
    outside = ~g.geometry.intersects(bb)
    if outside.any():
        errs.append(f"{int(outside.sum())} feature(s) are outside the study area (check coordinate order / CRS).")
    return (None, errs) if errs else (g[["geometry"]], [])


def save_vector_upload(layer: str, g: gpd.GeoDataFrame) -> str:
    d = UPLOADS / "vectors"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{layer}__{datetime.now():%Y%m%d_%H%M%S}.geojson"
    g.to_file(p, driver="GeoJSON")
    return p.name


def retrain(store: FeatureStore, full_tune: bool = False, progress=None) -> dict:
    """Retrain with original + uploaded listings, save a new model version, report before/after."""
    old = load_bundle()
    gdf = training_dataset(store)
    X = model_matrix(gdf)
    y = gdf.unit_tl_m2.values
    groups = spatial_blocks(gdf.x, gdf.y, load_config()["model"]["cv_block_size_m"])
    report = {"before": {"version": old["version"], "created": old["created"], "model": old["name"],
                         "n_train": old["n_train"], **old["cv_metrics"]}}
    # how well did the OLD model predict the newly uploaded listings?
    new_rows = (gdf.get("source") == "uploaded").values
    if new_rows.any():
        report["old_model_on_uploaded"] = metrics(y[new_rows], predict_unit(old, X[new_rows]))
    if full_tune:
        _, comp, best = tune_and_compare(X, y, groups, progress=progress)
        name = comp.iloc[0]["model"]
        params, cvm, oof = best[name]["params"], best[name]["metrics"], best[name]["oof"]
    else:
        name, params = old["name"], old["params"]
        if progress:
            progress(0.3, f"Spatial CV of {name} on {len(y)} listings…")
        cvm, oof = spatial_cv(name, params, X, y, groups)
    if progress:
        progress(0.8, "Fitting final model…")
    model = fit_final(name, params, X, y)
    n_up = int(new_rows.sum())
    bundle = save_bundle(model, name, params, list(X.columns), cvm, len(y),
                         note=f"retrained in web app with {n_up} uploaded listings")
    save_oof(bundle["version"], gdf.ilan_no, oof)
    report["after"] = {"version": bundle["version"], "created": bundle["created"], "model": name,
                       "n_train": len(y), **cvm}
    (UPLOADS / f"update_report_{bundle['version']}.json").write_text(json.dumps(report, indent=2))
    return report
