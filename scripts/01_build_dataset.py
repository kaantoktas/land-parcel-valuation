"""Step 1-4: listings -> value_points layer + spatial regression dataset.

Outputs (data/processed):
  value_points.geojson / .gpkg / .shp / value_points.csv   points with all attributes
  regression_dataset.csv                                   ilan_no, lat, lon, x, y, unit_tl_m2 + features
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from landval.config import PROCESSED, listings_path, load_config
from landval.features import SPATIAL_FEATURES, FeatureStore
from landval.pipeline import model_matrix

cfg = load_config()
src = listings_path()
print(f"Reading listings: {src}  (demo_mode={cfg['data']['demo_mode']})")
raw = pd.read_csv(src, dtype=str)

store = FeatureStore()
from landval.pipeline import build_dataset  # noqa: E402

gdf = build_dataset(raw, store)

# --- value_points layer (public: no URL, pseudonymous ilan_no) ---------------
gdf.to_file(PROCESSED / "value_points.geojson", driver="GeoJSON")
gdf.to_file(PROCESSED / "value_points.gpkg", layer="value_points", driver="GPKG")
shp_dir = PROCESSED / "shp"
shp_dir.mkdir(exist_ok=True)
# shapefile field names are limited to 10 characters
shp = gdf.rename(columns={c: c[:10] for c in gdf.columns if c != "geometry"})
shp.to_file(shp_dir / "value_points.shp", encoding="utf-8")
gdf.drop(columns="geometry").to_csv(PROCESSED / "value_points.csv", index=False)

# --- regression dataset ------------------------------------------------------
X = model_matrix(gdf)
reg = pd.concat([gdf[["ilan_no", "latitude", "longitude", "x", "y", "unit_tl_m2"]].reset_index(drop=True), X], axis=1)
reg.to_csv(PROCESSED / "regression_dataset.csv", index=False)
print(f"value_points: {len(gdf)} points | regression_dataset: {reg.shape[0]} rows x {X.shape[1]} features")
print("Feature columns:", ", ".join(X.columns))
missing = X[SPATIAL_FEATURES].isna().sum()
if missing.any():
    print("WARNING missing spatial values (point outside a raster?):\n", missing[missing > 0])
