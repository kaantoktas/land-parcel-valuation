# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**CME434 Geographic Information Systems — Final Project Report**
Department of Computer Engineering, Karabük University

| Group member | Student number |
|---|---|
| Kaan Toktaş | 2210213069 |
| Enes Demirtekin | 2210213016 |

**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

GitHub: https://github.com/kaantoktas/land-parcel-valuation · Zenodo DOI: 10.5281/zenodo.XXXXXXX · Hosted system: https://land-parcel-valuation-rdftus45lhk9rewmvlwtoo.streamlit.app

December 2026

---

> Items marked **[TODO]** must be filled in after the real data is processed. Every number in this draft must come from the outputs of the real run (`outputs/`), never from the synthetic demo.

## 1. Introduction

Land prices in Türkiye are published mostly as asking prices on real-estate portals. Buyers, appraisers, municipalities and planners have no simple, transparent tool for judging whether an asking price is reasonable at a given location. This project builds a GIS and machine-learning system that estimates unit land value (TL/m²) in İnegöl district (Bursa), maps it on a 30 m grid as a price index, and serves the model through a standalone web GIS decision-support application.

## 2. Study area

İnegöl is a district of Bursa province in north-western Türkiye (1,131 km²; the town has about 280,000 inhabitants according to OSM). It lies on a fertile plain at about 300 m, surrounded by mountains, and is known for its furniture industry and organised industrial zones (OSB). Rapid urban growth makes it an active land market with many "Satılık Arsa" listings. **[TODO: add the latest TÜİK population figure, and the number of listings available during collection]**
Figure 1: Sentinel-2 L2A true-colour image of the study area, dated **[TODO: YYYY-MM-DD]**, produced with `gee/01_sentinel2_rgb.js`.

## 3. Data

### 3.1 Listing collection
* Source: publicly visible "Satılık Arsa" listings on **[TODO: portal(s)]**, collected **manually**, without scraping tools or bots, following each site's terms of use.
* Period: **[TODO: start – end]** (≤ 2 months). Number of listings: **[TODO ≥ 300]**.
* Recorded for each listing: İlan No, İlan Tarihi, URL, İmar Durumu, m², Fiyat (TL), Kaks (Emsal), Gabari, Tapu Durumu, Kimden, and the parcel centroid coordinate taken from the listing's map. Seller names and phone numbers were **not** recorded.
* Label: `unit_tl_m2 = Fiyat / m²`.
* Privacy: URLs and İlan No appear only in Appendix A of this report. The public repository uses pseudonymous ids.

### 3.2 Feature data
See `data_dictionary.md` for the source, date and resolution of every feature.

| Group | Features | Source |
|---|---|---|
| Ad details | imar durumu, emsal, gabari, area, tapu durumu, seller type | listings |
| Remote sensing (mean within 100 m) | NDVI, NDBI, MNDWI, VIIRS night lights, elevation, slope, built-up share, built-up change 2000–2020, land cover | GEE: Sentinel-2 SR, VIIRS DNB, SRTM, ESA WorldCover, JRC GHSL |
| Accessibility | distance to city centre, main roads, public transport, schools, hospitals, parks, river/water | OpenStreetMap (Overpass, 18 December 2026) |

## 4. Pre-processing and dataset preparation

1. Cleaning and harmonisation of the text fields (`src/landval/schema.py`): Turkish number formats; "Belirtilmemiş" becomes missing; imar and tapu categories are standardised.
2. Removal of invalid rows and gross unit-price outliers, using 3 × IQR on log TL/m². **[TODO: n removed]**
3. Projection to UTM 35N (EPSG:32635). Rasters are sampled as focal means in a 100 m disk, and distances to the nearest OSM feature are computed with an STR-tree (`src/landval/features.py`).
4. Outputs: `value_points.gpkg/.shp/.geojson/.csv`, `regression_dataset.csv` (ilan_no, latitude, longitude, x, y, unit_tl_m2 and 32 feature columns), and `data_dictionary.md`.

### 4.1 Spatial autocorrelation
Global Moran's I of log TL/m² was computed with row-standardised 8-nearest-neighbour weights and 999 permutations. Result: I = **[TODO]**, z = **[TODO]**, p = **[TODO]**. LISA (Local Moran's I, conditional permutation, p < 0.05) gives High-High clusters in **[TODO]** and Low-Low clusters in **[TODO]** (Figure: `outputs/figures/lisa_map.png`).
Significant positive autocorrelation means that random cross-validation would overstate accuracy. This motivates the spatial block cross-validation in Section 5.

## 5. Model development and evaluation

* **Models:** Random Forest, XGBoost and LightGBM, with log(TL/m²) as the target.
* **Tuning:** each model was trained again with 3 hyper-parameter sets (`src/landval/model.py → PARAM_GRID`). All trials are in `outputs/tuning_results.csv`.
* **Validation:** spatial block CV. The study area is divided into 1 km × 1 km blocks and grouped into 5 folds (GroupKFold), so no listing in a test fold shares a block with a training listing. Metrics are R², RMSE and MAE in TL/m², computed on back-transformed out-of-fold predictions.

**Table 1 [TODO: paste `outputs/model_comparison.md`]**

* **Best model:** **[TODO]**. SHAP (TreeExplainer) summary and importance plots: `outputs/figures/shap_summary.png`, `shap_importance.png`. Discuss the main drivers and their direction **[TODO]**.

## 6. Land value mapping

The best model predicts TL/m² for a **reference parcel** (Konut, emsal 1.5, gabari 12.5 m, 500 m², Müstakil Tapulu) at every 30 m cell centre in the study area, using features computed locally. The price index is 100 × value / study-area median. Mahalle indices are the median of the cells within each mahalle polygon. Outputs: `outputs/predictions/value_grid_v1.tif`, `price_index_v1.tif`, `mahalle_index_v1.geojson`, and the figure `land_value_map.png`. **[TODO: describe the spatial pattern]**

## 7. Decision support system

**Architecture:** a Streamlit Python backend, with Folium/Leaflet maps rendered from local data. All feature layers (rasters and vectors), the versioned models and the processing code are stored on the backend, and no third-party API is called while the application runs. The OSM basemap is an optional background toggle.

| Requirement | Implementation |
|---|---|
| Click location or listing → prediction + details | Map page: features computed at the clicked point → model prediction; listing popups |
| Fair-price check (±15 %) | Asking TL/m² vs predicted. Existing listings use **out-of-fold** predictions, so the model never saw the listing it judges |
| Search by budget, m², imar → best value | Ranked by predicted / asking ratio; top N numbered on the map |
| Filter by imar and value class | Listings and grid classes (index bins) |
| Scenarios | Emsal/imar change; new transit station, park, school, hospital or road placed by click; distance features recomputed; % change raster |
| Price index map | 30 m grid or mahalle choropleth, median = 100, class legend |
| Upload | CSV/GeoJSON listings and feature layers; templates; column, number, coordinate (study-area, swapped lat/lon) and geometry checks with row-level error messages |
| Model update | Retrain (same configuration, or full re-tuning); before/after spatial-CV metrics, old-model error on the new listings, before/after index maps, model version and date (`outputs/models/registry.json`) |
| Download | Listing valuations (CSV/GeoJSON), grid (CSV, GeoTIFF), price index GeoTIFF, mahalle index, scenario raster |
| Disclaimer, names | Header on every page: title, group members, supervisor, "guidance only" note |

**[TODO: screenshots of each page]**

## 8. Findings and limitations

* **[TODO]** Main findings.
* Asking prices are not transaction prices, and they are typically above final sale prices.
* Listing locations are approximate (taken from the portal's map pin).
* Emsal and gabari are often "Belirtilmemiş", so these values are missing for many listings.
* The sample is small (about 300), and coverage is sparse in rural parts of the district, so uncertainty is higher there.
* The value map is for a reference parcel. Actual parcels differ in shape, frontage and legal constraints.

## 9. Conclusion

**[TODO]**

## References

**[TODO]** Include, for example: hedonic pricing (Rosen 1974); spatial CV (Roberts et al. 2017, *Ecography*); SHAP (Lundberg & Lee 2017); XGBoost (Chen & Guestrin 2016); LightGBM (Ke et al. 2017); Moran (1950); Anselin (1995, LISA); Sentinel-2, VIIRS, ESA WorldCover and GHSL dataset citations; Turkish land-valuation ML studies relevant to your area.

## Appendix A (private, not on GitHub): listing references

The table of İlan No and URL for every listing is in `data/private/listing_id_mapping_PRIVATE.csv`, which maps each pseudonymous id to the real İlan No and URL.
