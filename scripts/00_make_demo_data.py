"""Generate SYNTHETIC stand-ins for the GEE rasters and the listings, so the whole pipeline and the app
can be tested before the real data is in place.

!!! The rasters and listings produced here are NOT real. Replace them (README, "Using the real data"). !!!

Requires the real OSM layers in data/features/vectors (run scripts/download_osm.py first); the synthetic
rasters are shaped by the real roads, water and town centre so the demo looks plausible.

Creates:
  data/features/rasters/*.tif          synthetic stand-ins for the GEE exports (30 m)
  data/raw/listings_demo_SYNTHETIC.csv 320 synthetic "Satılık Arsa" listings, placed in the real OSM
                                       mahalle polygons of İnegöl (urban) and around its villages (rural)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import Point

from landval.config import DATA, RASTERS, VECTORS, load_config

rng = np.random.default_rng(7)
cfg = load_config()
CRS = cfg["study_area"]["projected_crs"]
lon0, lat0, lon1, lat1 = cfg["study_area"]["bbox"]
bb = gpd.GeoSeries([Point(lon0, lat0), Point(lon1, lat1), Point(lon0, lat1), Point(lon1, lat0)], crs=4326).to_crs(CRS)
minx, miny, maxx, maxy = bb.x.min(), bb.y.min(), bb.x.max(), bb.y.max()
cx, cy = gpd.GeoSeries([Point(*cfg["study_area"]["city_centre"])], crs=4326).to_crs(CRS).iloc[0].coords[0]
sa = gpd.read_file(VECTORS / "study_area.geojson").to_crs(CRS).union_all()

RES = 30.0
nx, ny = int(np.ceil((maxx - minx) / RES)), int(np.ceil((maxy - miny) / RES))
transform = from_origin(minx, maxy, RES, RES)
xs = minx + (np.arange(nx) + 0.5) * RES
ys = maxy - (np.arange(ny) + 0.5) * RES
X, Y = np.meshgrid(xs, ys)
D = np.hypot(X - cx, Y - cy)
print(f"raster grid {nx} x {ny} at {RES} m")


def smooth_noise(sigma):
    n = gaussian_filter(rng.normal(size=X.shape), sigma)
    return n / n.std()


def dist_to(layer):
    g = gpd.read_file(VECTORS / layer).to_crs(CRS)
    mask = rasterize(((geom, 1) for geom in g.geometry if geom is not None), out_shape=(ny, nx),
                     transform=transform, fill=0, all_touched=True, dtype="uint8")
    return distance_transform_edt(mask == 0) * RES


def save(name, arr, dtype="float32"):
    with rasterio.open(RASTERS / name, "w", driver="GTiff", height=ny, width=nx, count=1, dtype=dtype,
                       crs=CRS, transform=transform, compress="deflate", predictor=2 if dtype == "float32" else 1,
                       tiled=True) as dst:
        dst.write(arr.astype(dtype), 1)


d_road = dist_to("main_roads.geojson")
d_water = dist_to("water.geojson")

# terrain: İnegöl plain (~300 m) rising towards the mountains in the south-west and south-east
elev = 300 + 0.045 * np.clip(cy - 3000 - Y, 0, None) + 0.02 * np.abs(X - cx) + 80 * smooth_noise(30)
elev = gaussian_filter(np.clip(elev, 250, None), 2)
gy, gx = np.gradient(elev, RES)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))

urban = np.exp(-D / 3500) + 0.35 * np.exp(-d_road / 400) * np.exp(-D / 12000)
urban = np.clip(urban + 0.12 * smooth_noise(10), 0, None) * np.exp(-slope / 20)
builtup = np.clip((urban - 0.35) * 2, 0, 1)                       # 0-1 built-up share per 30 m cell
water = d_water < 30
builtup[water] = 0
landcover = np.where(builtup > 0.5, 50, np.where(slope > 12, 10, np.where(smooth_noise(15) > 0, 40, 30)))
landcover[water] = 80
ndvi = np.clip(0.6 - 0.5 * urban + 0.1 * smooth_noise(6) + 0.005 * slope, -0.2, 0.9)
ndvi[water] = -0.1
ndbi = np.clip(-0.15 + 0.35 * urban - 0.2 * ndvi + 0.05 * smooth_noise(4), -0.6, 0.5)
mndwi = np.clip(-0.45 + 0.9 * np.exp(-d_water / 60) + 0.05 * smooth_noise(4), -0.8, 0.9)
viirs = np.clip(50 * gaussian_filter(urban, 8) + 0.5 * smooth_noise(8), 0, None)
bu_change = np.clip(0.3 * np.exp(-((D - 4500) / 2500) ** 2) * np.exp(-d_road / 2000) + 0.05 * smooth_noise(6), 0, 1)

for f in RASTERS.glob("*.tif"):
    f.unlink()
for name, arr in {"ndvi.tif": ndvi, "ndbi.tif": ndbi, "mndwi.tif": mndwi, "viirs.tif": viirs,
                  "elevation.tif": elev, "slope.tif": slope, "builtup.tif": builtup,
                  "builtup_change.tif": bu_change}.items():
    save(name, np.round(arr, 4))
save("landcover.tif", landcover, "uint8")

# ---------------------------------------------------------------- synthetic listings
from landval.features import FeatureStore  # noqa: E402

store = FeatureStore()
N_URBAN, N_RURAL = 230, 90
N = N_URBAN + N_RURAL

# --- urban listings: random points inside the real OSM mahalle polygons of İnegöl
mh = gpd.read_file(VECTORS / "mahalle.geojson").to_crs(CRS)
mh = mh[mh.representative_point().within(sa)].reset_index(drop=True)
mh["name"] = mh["name"].str.replace(r"\s*Mah\.?$", " Mahallesi", regex=True)
w_mh = np.sqrt(mh.area.values)
w_mh = w_mh / w_mh.sum()


def point_in(poly):
    x0, y0, x1, y1 = poly.bounds
    while True:
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if poly.contains(p):
            return p


pts, names, urban_flag = [], [], []
for k in rng.choice(len(mh), N_URBAN, p=w_mh):
    pts.append(point_in(mh.geometry[k]))
    names.append(mh.name[k])
    urban_flag.append(True)

# --- rural listings: around the real OSM villages / neighbourhoods outside the town (if downloaded),
#     otherwise random points in the district
places_file = VECTORS / "places.geojson"
town = mh.union_all().buffer(300)
villages = None
if places_file.exists():
    villages = gpd.read_file(places_file).to_crs(CRS)
    villages = villages[~villages.within(town)].reset_index(drop=True)
while len(pts) < N:
    if villages is not None and len(villages):
        k = rng.integers(len(villages))
        v = villages.geometry[k]
        p = Point(v.x + rng.normal(0, 450), v.y + rng.normal(0, 450))
        name = villages.name[k]
    else:
        r, a = rng.gamma(2.0, 3000), rng.uniform(0, 2 * np.pi)
        p = Point(cx + r * np.cos(a), cy + r * np.sin(a))
        name = "Kırsal"
    if sa.contains(p) and not town.contains(p):
        pts.append(p)
        names.append(name)
        urban_flag.append(False)
urban_flag = np.array(urban_flag)
w = gpd.GeoSeries(pts, crs=CRS).to_crs(4326)
lons, lats = w.x.values, w.y.values
f = store.compute(lons, lats)

imar = np.where(urban_flag,
                rng.choice(["Konut", "Ticari", "Ticari + Konut", "Villa", "Sanayi"], N, p=[0.6, 0.08, 0.16, 0.08, 0.08]),
                rng.choice(["Tarla", "Bağ & Bahçe", "Villa", "Konut"], N, p=[0.6, 0.22, 0.1, 0.08]))
imar = np.where(pd.Series(names).str.contains("OSB").values & (rng.random(N) < 0.8), "Sanayi", imar)
emsal = np.select([imar == "Konut", imar == "Ticari", imar == "Ticari + Konut", imar == "Villa", imar == "Sanayi"],
                  [rng.choice([0.3, 0.6, 1.0, 1.5, 2.0, 2.5], N), rng.choice([1.5, 2.0, 3.0], N),
                   rng.choice([1.5, 2.0, 2.5, 3.0], N), rng.choice([0.25, 0.3, 0.4], N), rng.choice([0.6, 1.0], N)],
                  np.nan)
gabari = np.where(np.isnan(emsal), np.nan, np.round(np.clip(emsal * 6.5 + rng.normal(0, 2, N), 6.5, 30.5) * 2) / 2)
m2 = np.where(np.isin(imar, ["Tarla", "Bağ & Bahçe"]), rng.lognormal(8.3, 0.7, N), rng.lognormal(6.4, 0.55, N)).round()
tapu = rng.choice(["Müstakil Tapulu", "Hisseli Tapu", "Kat İrtifakı", "Zilliyet"], N, p=[0.62, 0.3, 0.05, 0.03])
kimden = rng.choice(["Sahibinden", "Emlak Ofisinden", "İnşaat Firmasından"], N, p=[0.35, 0.6, 0.05])
imar_mult = pd.Series(imar).map({"Konut": 1.0, "Ticari": 1.6, "Ticari + Konut": 1.35, "Villa": 0.8,
                                 "Sanayi": 0.7, "Tarla": 0.45, "Bağ & Bahçe": 0.55}).values
logp = (np.log(9000) - f.dist_center_m / 9000 - 0.12 * np.log1p(f.dist_main_road_m / 100)
        - 0.06 * np.log1p(f.dist_transit_m / 100) + 0.6 * f.builtup_share + 0.012 * f.viirs
        - 0.018 * f.slope - 0.05 * np.log1p(f.dist_park_m / 100) + 0.18 * np.nan_to_num(emsal, nan=0)
        - 0.08 * (np.log(m2) - 6.4) - 0.15 * (tapu == "Hisseli Tapu") + np.log(imar_mult))
logp = logp + 0.6 * (f.builtup_change - f.builtup_change.mean()) + rng.normal(0, 0.18, N)
unit = np.exp(logp)
price = np.round(unit * m2, -3)
dates = pd.Timestamp("2026-10-15") + pd.to_timedelta(rng.integers(0, 60, N), unit="D")

df = pd.DataFrame({
    "ilan_no": [f"DEMO{100000 + i}" for i in range(N)],
    "ilan_tarihi": dates.strftime("%d.%m.%Y"),
    "mahalle": names,
    "url": [f"https://example.invalid/SYNTHETIC/{i}" for i in range(N)],
    "imar_durumu": imar, "m2": m2.astype(int), "fiyat_tl": price.astype(int),
    "emsal": np.where(np.isnan(emsal), "Belirtilmemiş", np.round(emsal, 2).astype(str)),
    "gabari": np.where(np.isnan(gabari), "Belirtilmemiş", gabari.astype(str)),
    "tapu_durumu": tapu, "kimden": kimden,
    "latitude": np.round(lats, 6), "longitude": np.round(lons, 6),
})
out = DATA / "raw" / "listings_demo_SYNTHETIC.csv"
df.to_csv(out, index=False)
print(f"SYNTHETIC demo data written: {len(df)} listings -> {out}")
