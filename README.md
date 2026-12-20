# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://land-parcel-valuation-rdftus45lhk9rewmvlwtoo.streamlit.app)

**Course:** CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

| Group member | Student number |
|---|---|
| Kaan Toktaş | 2210213069 |
| Enes Demirtekin | 2210213016 |

**Hosted web GIS application:** https://land-parcel-valuation-rdftus45lhk9rewmvlwtoo.streamlit.app
**GitHub repository:** https://github.com/kaantoktas/land-parcel-valuation
**Zenodo DOI:** https://doi.org/10.5281/zenodo.XXXXXXX
**Study area:** İnegöl district, Bursa (1,131 km², OSM boundary relation 1273938). Listings collected 2026-12-06 to 2026-12-19 (300 real sahibinden.com listings, 298 used after cleaning); Sentinel-2 image date YYYY-MM-DD.

> ⚠️ Results are **guidance only** and are **not an official appraisal** by a licensed valuation expert.

---

## What it does

This project estimates land value (TL/m²) for "Satılık Arsa" parcels in a district of Türkiye. The model is trained on manually collected listings, joined with Google Earth Engine remote-sensing features and OpenStreetMap accessibility features. It produces:

* a spatial regression dataset (`value_points`, `regression_dataset.csv`, `data_dictionary.md`)
* a test of spatial autocorrelation (Global Moran's I and a LISA map)
* a comparison of Random Forest, XGBoost and LightGBM, each tuned and evaluated with **spatial block cross-validation** (R², RMSE in TL/m²), with the best model explained by **SHAP**
* a **30 m land value map** and a **price index map** (study-area median = 100)
* a standalone **web GIS decision-support application** (Streamlit + Leaflet/Folium), with these functions:

| Function | Page |
|---|---|
| Click any location or listing to see the predicted value, the listing details and the local features | Map & click valuation |
| Fair-price check: underpriced / fair / overpriced (±15 %) | Fair-price check |
| Search by budget, m² and imar, with best-value listings ranked on the map | Search best value |
| Filter listings and predictions by imar and value class | Filter & visualise |
| Scenarios: change emsal or imar; add a metro/bus station, park, school, hospital or road and see the % change map (60 m grid for speed) | Scenarios |
| Price index map per 30 m cell or per mahalle, with legend | Price index map |
| Upload new listings or feature layers (CSV/GeoJSON) using a template, with validation and error messages | Upload & update model |
| Retrain, then compare before/after accuracy and maps, with model version and date | Upload & update model |
| Download the valuation results (CSV, GeoJSON, GeoTIFF) | Model & downloads |

**The application is standalone.** The trained model, the data and all processing (feature extraction, upload, retraining, prediction, map rendering) run on its own backend from files in `data/` and `outputs/`. It never calls Google Earth Engine, Google Maps or any other external API. The street / satellite basemap (Esri, OpenStreetMap tiles) is only an optional background layer: switch it off in the sidebar and every map, prediction and computation still works.

## Repository structure

```
config.yaml                    study area, names, feature layers, model settings (edit this)
streamlit_app.py               web GIS application
src/landval/                   library: schema, features (offline), model, spatial stats, pipeline, upload/retrain
scripts/
  00_make_demo_data.py         SYNTHETIC test data (only for testing the pipeline)
  download_osm.py              one-off OSM download (Overpass) -> data/features/vectors
  01_build_dataset.py          listings + features -> value_points.*, regression_dataset.csv
  02_spatial_autocorrelation.py  Global Moran's I + LISA map
  03_train_models.py           RF / XGBoost / LightGBM, tuning, spatial block CV, SHAP
  04_predict_grid.py           30 m value grid, price index, mahalle index
  run_all.sh                   steps 01-04
gee/01_sentinel2_rgb.js        GEE: Sentinel-2 RGB of the study area with the image date
gee/02_export_features.js      GEE: export NDVI, NDBI, MNDWI, VIIRS, DEM, slope, WorldCover, GHSL
notebooks/                     executed walkthrough notebook
templates/                     upload templates
data/features/{rasters,vectors}  stored feature layers (used offline by the app)
data/processed/                value_points.{geojson,gpkg,csv}, shp/, regression_dataset.csv
outputs/                       models (versioned), figures, comparison tables, prediction grids
data_dictionary.md             name, unit, source, date and resolution of every column
```

## Run locally

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # macOS: brew install libomp (for XGBoost/LightGBM)
bash scripts/run_all.sh                # rebuild dataset, statistics, models, maps
streamlit run streamlit_app.py
```

## Using the real data (replacing the demo)

1. **Listings (manual).** Collect at least 300 "Satılık Arsa" listings by hand in the district, within about 2 months, using `templates/listings_template_PRIVATE_collection.csv`. Take the parcel location from the listing's map. Do not record seller names or phone numbers, and keep each listing's URL. Save the file as `data/private/listings_raw.csv`, which git ignores.
2. **Remote sensing.** Run `gee/01_sentinel2_rgb.js` and `gee/02_export_features.js` in the GEE Code Editor. Download the GeoTIFFs into `data/features/rasters/` and the boundary into `data/features/vectors/study_area.geojson`.
3. **OSM layers.** Set `study_area.bbox`, `city_centre` and `projected_crs` in `config.yaml`, then run `python scripts/download_osm.py`.
4. In `config.yaml`, set `data.demo_mode: false` and fill in the names, dates and URLs. Then run `bash scripts/run_all.sh`.
5. Delete the synthetic file `data/raw/listings_demo_SYNTHETIC.csv` and `data/features/rasters/s2_rgb_demo.tif`.

## Data privacy

The raw listing data is **not** published. `data/private/` (İlan No, URL) is git-ignored and belongs only in the private report appendix. The public `value_points` and `regression_dataset.csv` contain only the variables the model needs (coordinates, price, m², imar, emsal, gabari, tapu, seller type, date), with a pseudonymous id (`L0001`…). The mapping to the real İlan No is written to `data/private/listing_id_mapping_PRIVATE.csv`.

## Hosting (Streamlit Community Cloud)

1. Push to a public GitHub repo.
2. On share.streamlit.io, choose *New app*, select the repo, main file `streamlit_app.py`, and Python 3.11 under *Advanced settings*.
3. Put the resulting URL in `config.yaml` (`project.app_url`) and in this README.

## Zenodo

Log in to zenodo.org with GitHub and enable this repository under *GitHub*. Then create a GitHub **release** (for example `v1.0.0`). Zenodo archives it using `.zenodo.json`, which lists all members as creators and the supervisor note. Copy the DOI badge into this README.

## Method summary

* **Label:** `unit_tl_m2 = Fiyat / m²`, modelled as log(TL/m²). Errors are reported in TL/m².
* **Features (32 columns, 16 base features):**
  * ad details: imar (one-hot), emsal, gabari, area, tapu, seller type
  * GEE, as the mean within 100 m: NDVI, NDBI, MNDWI, VIIRS, elevation, slope, built-up share, built-up change, land cover
  * OSM distances: centre, main road, transit, school, hospital, park, river/water
* **Validation:** 1 km spatial blocks with 5-fold GroupKFold, so test listings are always in blocks the model never saw.
* **Tuning:** each model is trained again with 3 hyper-parameter sets. All trials are in `outputs/tuning_results.csv`.
* **Rasters:** all GEE layers are exported at 30 m (VIIRS 464 m, GHSL 100 m) to keep the 1,131 km² district small enough for GitHub and the hosted app.
* **Data:** the model is trained on 300 real "Satılık Arsa" listings from İnegöl collected by hand on sahibinden.com (6–19 Dec 2026). One listing lies outside the study-area bbox and one has an implausible area (1,339,000 m², 7 TL/m²) and was removed, leaving 298. The raw file with URLs stays in `data/private/` (git-ignored). **The raster layers in `data/features/rasters/` are still the synthetic stand-ins from `scripts/00_make_demo_data.py` until the GEE exports are downloaded** (see "Using the real data").
* **Map:** a reference parcel (Konut, emsal 1.5, 500 m², Müstakil Tapulu) is predicted on every 30 m cell. Index = 100 × value / median.

## License

Code: MIT. OSM-derived layers © OpenStreetMap contributors (ODbL).
