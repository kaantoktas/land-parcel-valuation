# Data dictionary

Files: `data/processed/value_points.{geojson,gpkg,csv}`, `data/processed/shp/value_points.shp`
(field names cut to 10 characters), `data/processed/regression_dataset.csv`.
One row = one "Satılık Arsa" listing (parcel centroid). CRS: WGS84 (EPSG:4326) for
`latitude/longitude`, UTM zone 35N (EPSG:32635) for `x/y` and all distances.

> **TODO before submission:** fill in the real image dates and download dates in the
> *Date* column (marked `YYYY-MM-DD`). Demo mode uses synthetic layers.

## Identifiers and label

| Column | Unit | Source | Description |
|---|---|---|---|
| `ilan_no` | – | listing | Pseudonymous id (`L0001` …). The real İlan No and URL are kept only in the private report appendix (`data/private/`, not on GitHub) |
| `ilan_tarihi` | date | listing | Listing date (İlan Tarihi) |
| `mahalle` | text | listing | Mahalle / village of the parcel (optional) |
| `latitude`, `longitude` | degrees | listing map location | Parcel centroid, WGS84 |
| `x`, `y` | m | computed | Projected coordinates, EPSG:32635 |
| `fiyat_tl` | TL | listing | Asking price (Fiyat) |
| `m2` / `area_m2` | m² | listing | Parcel area |
| **`unit_tl_m2`** | TL/m² | computed | **Label**: Fiyat / m² |

## Ad-detail features

| Column | Unit | Source | Description |
|---|---|---|---|
| `imar_durumu` | category | listing | Zoning (İmar Durumu); one-hot encoded as `imar_konut`, `imar_ticari`, `imar_ticari_konut`, `imar_villa`, `imar_turizm`, `imar_sanayi`, `imar_tarla`, `imar_bag_bahce`, `imar_depo_antrepo`, `imar_diger` (0/1) |
| `emsal` | ratio | listing | Floor area ratio (Kaks / Emsal); empty = "Belirtilmemiş" |
| `gabari` | m | listing | Maximum building height (Gabari); empty = "Belirtilmemiş" |
| `tapu_durumu` / `tapu_code` | ordinal 0–3 | listing | Title deed type: 3 Müstakil / Kat İrtifakı / Kat Mülkiyeti, 2 Hisseli, 1 Tahsis, 0 Zilliyet |
| `kimden` / `kimden_sahibi` | 0/1 | listing | Seller type; 1 = Sahibinden (owner), 0 = agent / company / bank |
| `log_area` | ln(m²) | computed | ln(1 + area) |

## Remote-sensing features (Google Earth Engine, exported once and stored in `data/features/rasters`)

Study area: İnegöl district, Bursa. Exported from GEE at **30 m** (Sentinel-2 bands 10–20 m, WorldCover 10 m are aggregated to 30 m) and stored in EPSG:32635. Mean within a **100 m radius** around each point (`config.yaml → features.buffer_m`).

| Column | Unit | GEE dataset | Resolution | Date |
|---|---|---|---|---|
| `ndvi` | index −1…1 | COPERNICUS/S2_SR_HARMONIZED, (B8−B4)/(B8+B4), median composite, cloud < 20 % | 10 m | YYYY-MM-DD – YYYY-MM-DD |
| `ndbi` | index | Sentinel-2, (B11−B8)/(B11+B8) | 20 m → 10 m | same |
| `mndwi` | index | Sentinel-2, (B3−B11)/(B3+B11) | 20 m → 10 m | same |
| `viirs` | nW/cm²/sr | NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG `avg_rad`, 12-month median | ~463 m | YYYY-MM – YYYY-MM |
| `elevation` | m | USGS/SRTMGL1_003 | 30 m | 2000 |
| `slope` | degrees | ee.Terrain.slope(SRTM) | 30 m | 2000 |
| `builtup_share` | 0–1 | ESA/WorldCover/v200 class 50 (built-up): share of 10 m built-up pixels per 30 m cell, then mean within buffer | 10 m → 30 m | 2021 |
| `builtup_change` | 0–1 | JRC/GHSL/P2023A/GHS_BUILT_S, (built 2020 − built 2000) / cell area | 100 m | 2000–2020 |
| `landcover` | class code | ESA/WorldCover/v200 class at the point (10 tree, 20 shrub, 30 grass, 40 crop, 50 built, 60 bare, 80 water …) | 10 m | 2021 |

## GIS / accessibility features (OpenStreetMap, downloaded once and stored in `data/features/vectors`)

Euclidean distance in metres (EPSG:32635) to the nearest feature.

| Column | Unit | OSM tags | Date |
|---|---|---|---|
| `dist_center_m` | m | İnegöl town centre (OSM `place=town` node, 40.0800 N, 29.5097 E) | – |
| `dist_main_road_m` | m | `highway=motorway/trunk/primary/secondary` | Overpass download 2026-12-18 |
| `dist_transit_m` | m | `highway=bus_stop`, `public_transport=station/platform`, `railway=station/tram_stop` | same |
| `dist_school_m` | m | `amenity=school/kindergarten/college/university` | same |
| `dist_hospital_m` | m | `amenity=hospital/clinic` | same |
| `dist_park_m` | m | `leisure=park/garden/playground` | same |
| `dist_river_m` | m | `natural=water/coastline`, `waterway=river/stream/canal` | same |

`places.geojson` (`place=village/suburb/neighbourhood/quarter/hamlet`, 125 points) is used only to place the demo listings.

Optional: `mahalle.geojson` (`boundary=administrative`, `admin_level=8/10`; OSM currently maps 19 mahalle polygons inside İnegöl, mostly the town), used only for the mahalle price index.

## Model outputs

| Column | Unit | Description |
|---|---|---|
| `pred_tl_m2` | TL/m² | Predicted unit value (listings: out-of-fold spatial-CV prediction) |
| `price_index` | median = 100 | 100 × predicted / study-area median (grid, reference parcel). Map classes are log-spaced: < 50, 50–100, 100–200, …, > 3,200 |
| `asking_vs_pred_pct` | % | (asking − predicted) / predicted |
| `price_label` | – | Underpriced (< −15 %), Fair (±15 %), Overpriced (> +15 %) |
| `lisa_I`, `lisa_p`, `lisa_cluster` | – | Local Moran's I of log TL/m² (8-NN, 999 permutations) |

**Reference parcel** for the area-wide maps: Konut, emsal 1.5, gabari 12.5 m, 500 m², Müstakil Tapulu (`config.yaml`).
