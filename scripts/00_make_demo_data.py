"""Generate a fully SYNTHETIC demo dataset so the whole pipeline and app can be tested
before the real listings / GEE rasters / OSM layers are in place.

!!! Nothing produced here is real. Replace it with real data (see README, "Using real data"). !!!

Creates:
  data/features/rasters/*.tif          synthetic stand-ins for the GEE exports
  data/features/vectors/*.geojson      synthetic stand-ins for the OSM layers
  data/raw/listings_demo_SYNTHETIC.csv 320 synthetic "Satılık Arsa" listings
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import voronoi_diagram

from landval.config import DATA, RASTERS, VECTORS, load_config

rng = np.random.default_rng(7)
cfg = load_config()
CRS = cfg["study_area"]["projected_crs"]
lon0, lat0, lon1, lat1 = cfg["study_area"]["bbox"]
bbox_p = gpd.GeoSeries([Point(lon0, lat0), Point(lon1, lat1)], crs=4326).to_crs(CRS)
minx, miny, maxx, maxy = bbox_p.x[0], bbox_p.y[0], bbox_p.x[1], bbox_p.y[1]
cx, cy = gpd.GeoSeries([Point(*cfg["study_area"]["city_centre"])], crs=4326).to_crs(CRS).iloc[0].coords[0]

RES = 20.0
nx, ny = int((maxx - minx) / RES), int((maxy - miny) / RES)
xs = minx + (np.arange(nx) + 0.5) * RES
ys = maxy - (np.arange(ny) + 0.5) * RES
X, Y = np.meshgrid(xs, ys)
transform = from_origin(minx, maxy, RES, RES)
D = np.hypot(X - cx, Y - cy)                          # distance to centre (m)


def smooth_noise(sigma, scale=1.0):
    return gaussian_filter(rng.normal(size=X.shape), sigma) * scale / gaussian_filter(
        rng.normal(size=X.shape), sigma).std()


def save(name, arr, dtype="float32"):
    with rasterio.open(RASTERS / name, "w", driver="GTiff", height=ny, width=nx, count=1, dtype=dtype,
                       crs=CRS, transform=transform, compress="deflate") as dst:
        dst.write(arr.astype(dtype), 1)


def gj(fname, geoms, **props):
    g = gpd.GeoDataFrame(props or None, geometry=list(geoms), crs=CRS).to_crs(4326)
    g["source"] = "SYNTHETIC demo layer"
    g.to_file(VECTORS / fname, driver="GeoJSON")


# ---------------------------------------------------------------- river & valley
t = np.linspace(0, 1, 200)
river_xy = np.c_[minx + t * (maxx - minx), cy - 900 + 1400 * np.sin(t * 3.2) + 600 * (t - 0.5)]
river = LineString(river_xy)
river_dist = gpd.GeoSeries.from_xy(X.ravel(), Y.ravel()).distance(river).values.reshape(X.shape) \
    if nx * ny < 3_000_000 else None
elev = 250 + 0.035 * river_dist + 60 * smooth_noise(40) + 0.004 * (Y - miny)
elev = gaussian_filter(elev, 2)
gy, gx = np.gradient(elev, RES)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))

urban = np.exp(-D / 2500) + 0.25 * np.exp(-np.hypot(X - (cx + 3500), Y - (cy + 1800)) / 1200)
urban = np.clip(urban + 0.15 * smooth_noise(25), 0, None) * np.exp(-slope / 25)
builtup = (urban > 0.45).astype("uint8")
water = river_dist < 35
builtup[water] = 0
landcover = np.where(builtup == 1, 50, np.where(slope > 14, 10, np.where(smooth_noise(30) > 0, 40, 30)))
landcover[water] = 80
ndvi = np.clip(0.55 - 0.45 * urban + 0.1 * smooth_noise(15) + 0.004 * slope, -0.2, 0.9)
ndvi[water] = -0.1
ndbi = np.clip(-0.15 + 0.35 * urban - 0.2 * ndvi + 0.05 * smooth_noise(10), -0.6, 0.5)
mndwi = np.clip(-0.45 + 0.9 * np.exp(-river_dist / 60) + 0.05 * smooth_noise(10), -0.8, 0.9)
viirs = np.clip(45 * gaussian_filter(urban, 20) + 0.5 * smooth_noise(20), 0, None)
bu_change = np.clip(0.3 * np.exp(-((D - 3200) / 1500) ** 2) + 0.05 * smooth_noise(20), 0, 1)

for name, arr in {"ndvi.tif": ndvi, "ndbi.tif": ndbi, "mndwi.tif": mndwi, "viirs.tif": viirs,
                  "elevation.tif": elev, "slope.tif": slope, "builtup.tif": builtup,
                  "builtup_change.tif": bu_change}.items():
    save(name, arr)
save("landcover.tif", landcover, "uint8")
# demo stand-in for the Sentinel-2 RGB quick-look
rgb = np.stack([0.25 + 0.4 * ndbi, 0.3 + 0.4 * ndvi, 0.25 + 0.3 * mndwi])
with rasterio.open(RASTERS / "s2_rgb_demo.tif", "w", driver="GTiff", height=ny, width=nx, count=3, dtype="uint8",
                   crs=CRS, transform=transform, compress="deflate") as dst:
    dst.write((np.clip(rgb, 0, 1) * 255).astype("uint8"))

# ---------------------------------------------------------------- vectors
sa = Polygon([(minx + 600, miny + 900), (maxx - 1500, miny + 400), (maxx - 300, cy), (maxx - 900, maxy - 500),
              (cx, maxy - 200), (minx + 900, maxy - 1200), (minx + 300, cy - 300)])
gj("study_area.geojson", [sa], name=[cfg["study_area"]["name"] + " (SYNTHETIC boundary)"])
gj("water.geojson", [river], name=["Demo river"])

roads = []
for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3:
    end = (cx + 9000 * np.cos(ang), cy + 9000 * np.sin(ang))
    mid = (cx + 4500 * np.cos(ang + 0.15), cy + 4500 * np.sin(ang + 0.15))
    roads.append(LineString([(cx, cy), mid, end]).intersection(sa.buffer(500)))
ring = Point(cx, cy).buffer(2800).exterior
roads.append(ring)
gj("main_roads.geojson", roads, highway=["primary"] * 6 + ["secondary"])


def pts_near_centre(n, scale):
    r = rng.exponential(scale, n)
    a = rng.uniform(0, 2 * np.pi, n)
    return [Point(cx + ri * np.cos(ai), cy + ri * np.sin(ai)) for ri, ai in zip(r, a)
            if sa.contains(Point(cx + ri * np.cos(ai), cy + ri * np.sin(ai)))]


transit = [r.interpolate(d) for r in roads for d in np.arange(300, r.length, 700) if not r.is_empty]
gj("transit_stops.geojson", transit, kind=["bus_stop"] * len(transit))
schools = pts_near_centre(30, 2500)
gj("schools.geojson", schools, amenity=["school"] * len(schools))
hosp = pts_near_centre(4, 1500)
gj("hospitals.geojson", hosp, amenity=["hospital"] * len(hosp))
parks = [p.buffer(rng.uniform(60, 180)) for p in pts_near_centre(14, 2200)]
gj("parks.geojson", parks, leisure=["park"] * len(parks))

seeds = MultiPoint(pts_near_centre(25, 3000) + [Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
                                                 for _ in range(8)])
cells = [c.intersection(sa) for c in voronoi_diagram(seeds, envelope=sa.buffer(2000)).geoms]
cells = [c for c in cells if not c.is_empty]
gj("mahalle.geojson", cells, name=[f"Demo Mahalle {i + 1:02d}" for i in range(len(cells))])

# ---------------------------------------------------------------- synthetic listings
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval.features import FeatureStore  # noqa: E402

store = FeatureStore()
N = 320
lons, lats = [], []
to_wgs = gpd.GeoSeries
while len(lons) < N:
    r, a = rng.gamma(2.2, 1500), rng.uniform(0, 2 * np.pi)
    p = Point(cx + r * np.cos(a), cy + r * np.sin(a))
    if sa.contains(p) and p.distance(river) > 40:
        w = gpd.GeoSeries([p], crs=CRS).to_crs(4326).iloc[0]
        lons.append(w.x)
        lats.append(w.y)
f = store.compute(np.array(lons), np.array(lats))

imar = rng.choice(["Konut", "Ticari", "Ticari + Konut", "Villa", "Sanayi", "Tarla", "Bağ & Bahçe"],
                  N, p=[0.42, 0.07, 0.1, 0.08, 0.06, 0.2, 0.07])
imar = np.where((f.dist_center_m > 6000) & (rng.random(N) < 0.6), "Tarla", imar)
emsal = np.select([imar == "Konut", imar == "Ticari", imar == "Ticari + Konut", imar == "Villa", imar == "Sanayi"],
                  [rng.choice([0.3, 0.6, 1.0, 1.5, 2.0, 2.5], N), rng.choice([1.5, 2.0, 3.0], N),
                   rng.choice([1.5, 2.0, 2.5, 3.0], N), rng.choice([0.25, 0.3, 0.4], N), rng.choice([0.6, 1.0], N)],
                  np.nan)
gabari = np.where(np.isnan(emsal), np.nan, np.round(np.clip(emsal * 6.5 + rng.normal(0, 2, N), 6.5, 30.5) * 2) / 2)
m2 = np.where(imar == "Tarla", rng.lognormal(8.3, 0.7, N), rng.lognormal(6.4, 0.55, N)).round()
tapu = rng.choice(["Müstakil Tapulu", "Hisseli Tapu", "Kat İrtifakı", "Zilliyet"], N, p=[0.62, 0.3, 0.05, 0.03])
kimden = rng.choice(["Sahibinden", "Emlak Ofisinden", "İnşaat Firmasından"], N, p=[0.35, 0.6, 0.05])

imar_mult = pd.Series(imar).map({"Konut": 1.0, "Ticari": 1.6, "Ticari + Konut": 1.35, "Villa": 0.8,
                                 "Sanayi": 0.55, "Tarla": 0.12, "Bağ & Bahçe": 0.18}).values
logp = (np.log(9000) - f.dist_center_m / 4200 - 0.12 * np.log1p(f.dist_main_road_m / 100)
        - 0.06 * np.log1p(f.dist_transit_m / 100) + 0.6 * f.builtup_share + 0.012 * f.viirs
        - 0.018 * f.slope - 0.05 * np.log1p(f.dist_park_m / 100) + 0.18 * np.nan_to_num(emsal, nan=0)
        - 0.08 * (np.log(m2) - 6.4) - 0.15 * (tapu == "Hisseli Tapu") + np.log(imar_mult)
        + 0.25 * np.exp(-f.dist_river_m / 400) * (f.dist_center_m < 4000))
# spatially correlated residual + idiosyncratic noise
sp = store._sample(store.rasters["builtup_change"], np.array(lons), np.array(lats))
logp = logp + 0.6 * (sp - np.nanmean(sp)) + rng.normal(0, 0.18, N)
unit = np.exp(logp)
price = np.round(unit * m2, -3)
dates = pd.Timestamp("2026-10-01") + pd.to_timedelta(rng.integers(0, 60, N), unit="D")

df = pd.DataFrame({
    "ilan_no": [f"DEMO{100000 + i}" for i in range(N)],
    "ilan_tarihi": dates.strftime("%d.%m.%Y"),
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
