"""Web GIS decision-support application — Land Parcel Valuation.

Run locally:  streamlit run streamlit_app.py
Everything (features, model, prediction, retraining, maps) runs on this backend from local files.
No Google Earth Engine / Google Maps / other external API is called. The street / satellite basemap is an
optional background layer only (sidebar toggle); every map and computation works without it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import json

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from shapely.geometry import Point
from streamlit_folium import st_folium

from landval.config import FIGURES, OUTPUTS, PREDICTIONS, ROOT, load_config
from landval.features import SPATIAL_FEATURES, FeatureStore
from landval.model import build_X, load_bundle, load_oof, predict_unit, registry, spatial_blocks, spatial_cv
from landval.pipeline import (INDEX_BINS, INDEX_COLORS, INDEX_LABELS, fair_price_label, load_grid, mahalle_index, predict_grid, reference_rows, study_area,
                              value_class, write_grid_tif)
from landval.schema import IMAR_CATEGORIES, KIMDEN, TAPU_CODES
from landval.update import (read_table, retrain, save_uploaded_listings, save_vector_upload, training_dataset,
                            validate_upload, validate_vector_upload)
from landval.webmap import INDEX_LEGEND, add_continuous_overlay, add_index_overlay, add_legend, base_map

CFG = load_config()
P = CFG["project"]
BAND = CFG["model"]["fair_band"]
st.set_page_config(page_title="Land Parcel Valuation – CME434", page_icon="🗺️", layout="wide")


# ======================================================================= header (every page)
def header():
    members = " · ".join(m["name"] for m in P["members"])
    st.markdown(
        f"""<div style="background:#1f3b57;color:#fff;padding:14px 18px;border-radius:8px;margin-bottom:8px">
        <div style="font-size:1.35rem;font-weight:700">{P['title']}</div>
        <div style="font-size:0.95rem;margin-top:4px">{P['course']}</div>
        <div style="font-size:0.95rem;margin-top:4px"><b>Group members:</b> {members}</div>
        <div style="font-size:0.95rem"><b>Supervisor:</b> {P['supervisor']}</div>
        <div style="font-size:0.85rem;margin-top:4px;opacity:.85">Study area: {CFG['study_area']['name']}</div>
        </div>""", unsafe_allow_html=True)
    st.warning("⚠️ **Guidance only.** The values shown are statistical estimates from a machine-learning model "
               "trained on asking prices of listings. They are **not an official appraisal** by a licensed "
               "valuation expert (SPK lisanslı değerleme uzmanı) and must not be used as one.", icon=None)


# ======================================================================= cached resources
@st.cache_resource(show_spinner="Loading local feature layers…")
def get_store():
    return FeatureStore()


@st.cache_resource(show_spinner="Loading model…")
def get_bundle(version):
    return load_bundle(version)


def current_version():
    return registry()["current"]


@st.cache_data(show_spinner="Preparing listings…")
def get_listings(version, _uploads_stamp):
    """Listings + out-of-fold (spatial CV) predictions, so each listing is valued by a model that did
    not see it (fair comparison with its asking price)."""
    store = get_store()
    gdf = training_dataset(store)
    b = get_bundle(version)
    X = build_X(gdf, gdf[SPATIAL_FEATURES]).reindex(columns=b["features"])
    y = gdf.unit_tl_m2.values
    stored = load_oof(version)
    if stored is not None:
        # listings in the training set: stored spatial-CV predictions; listings the model was not trained
        # on (uploaded after this version): the model's own prediction is already out-of-sample
        oof = gdf.ilan_no.map(stored.set_index("ilan_no").oof_pred_tl_m2).to_numpy(dtype=float)
        miss = np.isnan(oof)
        if miss.any():
            oof[miss] = predict_unit(b, X[miss])
    else:
        groups = spatial_blocks(gdf.x, gdf.y, CFG["model"]["cv_block_size_m"])
        _, oof = spatial_cv(b["name"], b["params"], X, y, groups)
    gdf["pred_tl_m2"] = oof
    gdf["pred_value_tl"] = oof * gdf.m2
    lab, diff = fair_price_label(y, oof)
    gdf["price_label"], gdf["asking_vs_pred_pct"] = lab, diff * 100
    return gdf


@st.cache_data(show_spinner="Predicting the value grid (30 m)…")
def get_grid(version):
    return load_grid(version) or predict_grid(get_bundle(version), get_store(), tag=version)


SCENARIO_RES = 2 * CFG["model"]["grid_resolution_m"]


@st.cache_data(show_spinner="Preparing the scenario baseline…")
def get_scenario_base(version):
    return predict_grid(get_bundle(version), get_store(), res_m=SCENARIO_RES)


@st.cache_data(show_spinner="Computing the mahalle index…")
def get_mahalle(version):
    return mahalle_index(get_grid(version))


def grid_csv_zip(version):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("grid_predictions.csv", get_grid(version)["cells"].round(5).to_csv(index=False))
    return buf.getvalue()


def uploads_stamp():
    p = ROOT / "data" / "uploads"
    return sum(f.stat().st_mtime for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def predict_point(lon, lat, parcel: dict, extra=None):
    store, b = get_store(), get_bundle(current_version())
    sp = store.compute([lon], [lat], extra)
    row = reference_rows(1, {"area_m2": parcel["m2"], "emsal": parcel["emsal"], "gabari": parcel["gabari"],
                             "imar_durumu": parcel["imar"], "tapu_durumu": parcel["tapu"]})
    row["kimden"] = parcel.get("kimden", "Emlak Ofisinden")
    return float(predict_unit(b, build_X(row, sp))[0]), sp.iloc[0]


def inside_study_area(lon, lat):
    return study_area().union_all().contains(Point(lon, lat))


def parcel_inputs(key, defaults=None):
    d = {**CFG["model"]["reference_parcel"], **(defaults or {})}
    c1, c2, c3 = st.columns(3)
    imar = c1.selectbox("İmar durumu", IMAR_CATEGORIES, index=IMAR_CATEGORIES.index(d["imar_durumu"]), key=key + "i")
    m2 = c2.number_input("Area (m²)", 10.0, 1_000_000.0, float(d["area_m2"]), 10.0, key=key + "m")
    tapu = c3.selectbox("Tapu durumu", list(TAPU_CODES), index=list(TAPU_CODES).index(d["tapu_durumu"]), key=key + "t")
    c4, c5, c6 = st.columns(3)
    em_known = c4.checkbox("Emsal known", value=d["emsal"] is not None and not pd.isna(d["emsal"]), key=key + "ek")
    emsal = c5.number_input("Emsal (KAKS)", 0.05, 10.0, float(d["emsal"] if em_known and not pd.isna(d["emsal"]) else 1.0),
                            0.05, key=key + "e", disabled=not em_known)
    gabari = c6.number_input("Gabari (m), 0 = unknown", 0.0, 100.0,
                             float(0 if pd.isna(d.get("gabari")) else d["gabari"]), 0.5, key=key + "g")
    return {"imar": imar, "m2": m2, "tapu": tapu, "emsal": emsal if em_known else np.nan,
            "gabari": gabari if gabari > 0 else np.nan}


LABEL_COLORS = {"Underpriced": "#1a9850", "Fair": "#2b83ba", "Overpriced": "#d7301f"}


def listing_popup(r) -> str:
    col = LABEL_COLORS.get(r.price_label, "#555")
    mh = f"{r.mahalle} · " if isinstance(r.get("mahalle"), str) else ""
    return f"""<div style="min-width:210px">
      <div style="font-size:15px;font-weight:700">{r.fiyat_tl:,.0f} TL</div>
      <div style="color:#666;margin-bottom:6px">{mh}{r.imar_durumu} · {r.m2:,.0f} m²</div>
      <table style="width:100%;font-size:12.5px">
        <tr><td>Asking</td><td style="text-align:right"><b>{r.unit_tl_m2:,.0f}</b> TL/m²</td></tr>
        <tr><td>Predicted</td><td style="text-align:right"><b>{r.pred_tl_m2:,.0f}</b> TL/m²</td></tr>
        <tr><td>Emsal / Gabari</td><td style="text-align:right">{r.emsal if pd.notna(r.emsal) else "–"} / {r.gabari if pd.notna(r.gabari) else "–"}</td></tr>
        <tr><td>Tapu</td><td style="text-align:right">{r.tapu_durumu}</td></tr>
        <tr><td>Date</td><td style="text-align:right">{r.ilan_tarihi}</td></tr>
      </table>
      <div style="margin-top:8px;padding:4px 8px;border-radius:8px;background:{col};color:#fff;text-align:center;font-weight:600">
        {r.price_label} ({r.asking_vs_pred_pct:+.0f} %)</div>
      <div style="color:#999;font-size:11px;margin-top:4px">{r.ilan_no}</div></div>"""


def add_listing_markers(m, gdf, name="Listings", legend=False):
    fg = folium.FeatureGroup(name=name)
    for _, r in gdf.iterrows():
        folium.CircleMarker([r.latitude, r.longitude], radius=7, color="#ffffff", weight=2, fill=True,
                            fill_color=LABEL_COLORS.get(r.price_label, "#555"), fill_opacity=0.95,
                            tooltip=f"{r.fiyat_tl:,.0f} TL · {r.unit_tl_m2:,.0f} TL/m²",
                            popup=folium.Popup(listing_popup(r), max_width=300)).add_to(fg)
    fg.add_to(m)
    if legend:
        add_legend(m, "Listings: asking vs predicted", [(c, f"{l} ({'< −' if l == 'Underpriced' else '> +' if l == 'Overpriced' else '±'}{BAND:.0%})")
                                                         for l, c in LABEL_COLORS.items()], left=True)


def nearest_listing(gdf, lat, lon):
    d = (gdf.latitude - lat) ** 2 + (gdf.longitude - lon) ** 2
    i = d.idxmin()
    return gdf.loc[i] if d[i] < 1e-9 else None


# ======================================================================= pages
def page_map():
    st.subheader("🗺️ Map valuation: click any location or a listing point")
    gdf = get_listings(current_version(), uploads_stamp())
    with st.expander("Parcel attributes used for a clicked location", expanded=False):
        parcel = parcel_inputs("map")
    left, right = st.columns([3, 2])
    with left:
        show_idx = st.checkbox("Show price-index layer", value=True)
        m = base_map(st.session_state.basemap)
        if show_idx:
            g = get_grid(current_version())
            add_index_overlay(m, g["index"], g["transform"])
        add_listing_markers(m, gdf, legend=True)
        click = st.session_state.get("map_click")
        if click:
            folium.Marker([click[0], click[1]], icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
        folium.LayerControl(collapsed=True).add_to(m)
        out = st_folium(m, key="map_main", height=640, use_container_width=True,
                        returned_objects=["last_clicked", "last_object_clicked"])
    with right:
        obj = out.get("last_object_clicked") if out else None
        clk = out.get("last_clicked") if out else None
        if obj:
            r = nearest_listing(gdf, obj["lat"], obj["lng"])
            if r is not None:
                st.markdown(f"### Listing {r.ilan_no}")
                c1, c2 = st.columns(2)
                c1.metric("Asking TL/m²", f"{r.unit_tl_m2:,.0f}")
                c2.metric("Predicted TL/m²", f"{r.pred_tl_m2:,.0f}", f"{-r.asking_vs_pred_pct:+.0f} % vs asking")
                st.markdown(f"**{r.price_label}** (fair band ±{BAND:.0%})")
                st.dataframe(pd.DataFrame({"value": r[["ilan_tarihi", "imar_durumu", "m2", "fiyat_tl", "emsal", "gabari",
                                                       "tapu_durumu", "kimden", "latitude", "longitude"]].astype(str)}),
                             width="stretch")
                return
        if clk:
            lat, lon = clk["lat"], clk["lng"]
            if st.session_state.get("map_click") != (lat, lon):
                st.session_state.map_click = (lat, lon)
                st.rerun()
            if not inside_study_area(lon, lat):
                st.error("This location is outside the study area: no features or prediction available.")
                return
            unit, sp = predict_point(lon, lat, parcel)
            med = get_grid(current_version())["median"]
            st.markdown(f"### Clicked location\n`{lat:.5f}, {lon:.5f}`")
            c1, c2 = st.columns(2)
            c1.metric("Predicted value", f"{unit:,.0f} TL/m²")
            c2.metric("Price index", f"{unit / med * 100:.0f}", help="Study-area median (reference parcel) = 100")
            st.metric(f"Estimated value of {parcel['m2']:,.0f} m² ({parcel['imar']})", f"{unit * parcel['m2']:,.0f} TL")
            st.caption("Features computed locally at this point:")
            st.dataframe(sp.round(3).rename("value").to_frame(), width="stretch", height=320)
        else:
            st.info("Click anywhere inside the study area to value a parcel there, or click a listing point.")


def page_fair():
    st.subheader("⚖️ Fair-price check for buyers")
    gdf = get_listings(current_version(), uploads_stamp())
    mode = st.radio("Input", ["Select an existing listing", "Enter a listing"], horizontal=True)
    if mode == "Select an existing listing":
        sel = st.selectbox("Listing", gdf.ilan_no + " — " + gdf.imar_durumu + ", " + gdf.m2.map("{:,.0f} m²".format)
                           + ", " + gdf.fiyat_tl.map("{:,.0f} TL".format))
        r = gdf[gdf.ilan_no == sel.split(" — ")[0]].iloc[0]
        asking_unit, pred_unit, area = r.unit_tl_m2, r.pred_tl_m2, r.m2
        lat, lon = r.latitude, r.longitude
        st.caption("Prediction is out-of-sample (spatial cross-validation), i.e. the model did not see this listing.")
    else:
        c1, c2, c3 = st.columns(3)
        lat = c1.number_input("Latitude", value=float(gdf.latitude.median()), format="%.6f")
        lon = c2.number_input("Longitude", value=float(gdf.longitude.median()), format="%.6f")
        price = c3.number_input("Asking price (TL)", 1000.0, 1e10, 2_000_000.0, 50_000.0)
        st.caption("Tip: take the coordinates from the Map page (click → coordinates shown).")
        parcel = parcel_inputs("fair")
        if not inside_study_area(lon, lat):
            st.error("The coordinate is outside the study area. Check latitude/longitude (not swapped?).")
            return
        pred_unit, _ = predict_point(lon, lat, parcel)
        area, asking_unit = parcel["m2"], price / parcel["m2"]
    lab, diff = fair_price_label(asking_unit, pred_unit)
    lab, diff = str(np.atleast_1d(lab)[0]), float(np.atleast_1d(diff)[0])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Asking", f"{asking_unit:,.0f} TL/m²")
    c2.metric("Predicted fair value", f"{pred_unit:,.0f} TL/m²")
    c3.metric("Difference", f"{diff:+.1%}")
    c4.metric("Predicted total", f"{pred_unit * area:,.0f} TL")
    color = LABEL_COLORS[lab]
    st.markdown(f"<div style='font-size:1.6rem;font-weight:700;color:{color}'>{lab.upper()}</div>"
                f"<div>Rule: asking more than {BAND:.0%} below the prediction = underpriced, more than {BAND:.0%} "
                f"above = overpriced, otherwise fair.</div>", unsafe_allow_html=True)
    m = base_map(st.session_state.basemap, zoom=16, center=[lat, lon])
    folium.Marker([lat, lon], tooltip=lab, icon=folium.Icon(color="red", icon="home", prefix="fa")).add_to(m)
    st_folium(m, key="fair_map", height=380, use_container_width=True, returned_objects=[])


def page_search():
    st.subheader("🔎 Search listings by budget, area and imar; best value first")
    gdf = get_listings(current_version(), uploads_stamp())
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input("Maximum budget (TL)", 0.0, 1e10, float(gdf.fiyat_tl.quantile(0.6)), 100_000.0)
    amin, amax = c2.slider("Area (m²)", 0, int(gdf.m2.max()) + 1, (0, int(gdf.m2.quantile(0.9))))
    imar = c3.multiselect("İmar durumu", sorted(gdf.imar_durumu.unique()), default=sorted(gdf.imar_durumu.unique()))
    res = gdf[(gdf.fiyat_tl <= budget) & gdf.m2.between(amin, amax) & gdf.imar_durumu.isin(imar)].copy()
    res["value_score"] = res.pred_tl_m2 / res.unit_tl_m2          # >1 = cheaper than predicted
    res = res.sort_values("value_score", ascending=False)
    topn = st.slider("Highlight the best N", 1, 30, 10)
    st.write(f"**{len(res)}** listings match. Best value = largest predicted/asking ratio.")
    m = base_map(st.session_state.basemap)
    add_listing_markers(m, res.iloc[topn:], name="Other matches")
    best = res.head(topn)
    fg = folium.FeatureGroup(name="Best value")
    for k, (_, r) in enumerate(best.iterrows(), 1):
        folium.Marker([r.latitude, r.longitude], tooltip=f"#{k} {r.ilan_no}: {r.value_score:.2f}× value",
                      icon=folium.DivIcon(html=f"<div style='background:#1a9850;color:#fff;border-radius:50%;"
                                               f"width:22px;height:22px;text-align:center;font-weight:700;"
                                               f"line-height:22px;border:2px solid #fff'>{k}</div>")).add_to(fg)
    fg.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, key="search_map", height=560, use_container_width=True, returned_objects=[])
    show = best[["ilan_no", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "value_score", "price_label",
                 "emsal", "tapu_durumu"]]
    st.dataframe(show.round(2), width="stretch", hide_index=True)
    st.download_button("⬇️ Download search results (CSV)", res.drop(columns="geometry").to_csv(index=False),
                       "search_results.csv", "text/csv")


def page_filter():
    st.subheader("🎨 Filter and visualise listings and predictions")
    gdf = get_listings(current_version(), uploads_stamp())
    g = get_grid(current_version())
    gdf["value_class"] = value_class(gdf.pred_tl_m2 / g["median"] * 100)
    c1, c2, c3 = st.columns(3)
    imar = c1.multiselect("İmar durumu", sorted(gdf.imar_durumu.unique()), default=sorted(gdf.imar_durumu.unique()))
    classes = c2.multiselect("Value class (predicted index)", list(dict.fromkeys(sorted(gdf.value_class.unique()))),
                             default=sorted(gdf.value_class.unique()))
    labels = c3.multiselect("Price label", list(LABEL_COLORS), default=list(LABEL_COLORS))
    sub = gdf[gdf.imar_durumu.isin(imar) & gdf.value_class.isin(classes) & gdf.price_label.isin(labels)]
    grid_classes = st.multiselect("Show grid cells of value class", sorted(set(value_class(g["cells"].price_index))),
                                  default=[])
    m = base_map(st.session_state.basemap)
    if grid_classes:
        idx = g["index"].copy()
        mask = np.isin(value_class(np.nan_to_num(idx, nan=-1)), grid_classes) & ~np.isnan(idx)
        idx[~mask] = np.nan
        add_index_overlay(m, idx, g["transform"], name="Selected value classes")
    add_listing_markers(m, sub, legend=True)
    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, key="filter_map", height=580, use_container_width=True, returned_objects=[])
    c1, c2 = st.columns(2)
    c1.write("Listings by imar and price label")
    c1.dataframe(pd.crosstab(sub.imar_durumu, sub.price_label, margins=True), width="stretch")
    c2.write("Median TL/m² by imar (asking vs predicted)")
    c2.dataframe(sub.groupby("imar_durumu")[["unit_tl_m2", "pred_tl_m2"]].median().round(0), width="stretch")


def page_scenario():
    st.subheader("🧪 Scenarios: change planning parameters or add facilities")
    st.write(f"Results are compared with the baseline map of the current model (reference parcel). "
             f"Scenarios are computed on a {SCENARIO_RES:.0f} m grid so they run in a few seconds.")
    store, b = get_store(), get_bundle(current_version())
    base = get_scenario_base(current_version())
    ref = CFG["model"]["reference_parcel"]
    c1, c2, c3 = st.columns(3)
    emsal = c1.slider("Emsal (KAKS) for the whole area", 0.1, 4.0, float(ref["emsal"]), 0.05)
    imar = c2.selectbox("İmar durumu", IMAR_CATEGORIES, index=IMAR_CATEGORIES.index(ref["imar_durumu"]))
    layer = c3.selectbox("New facility type to place", ["transit", "park", "school", "hospital", "main_road"],
                         format_func={"transit": "Metro / bus station", "park": "Park", "school": "School",
                                      "hospital": "Hospital", "main_road": "Road junction"}.get)
    st.session_state.setdefault("facilities", [])
    st.caption("Click on the map to place new facilities, then press **Run scenario**.")
    m = base_map(st.session_state.basemap)
    for f in st.session_state.facilities:
        folium.Marker([f["lat"], f["lon"]], tooltip=f"New {f['layer']}", icon=folium.Icon(color="purple")).add_to(m)
    res = st.session_state.get("scenario_result")
    if res is not None:
        add_continuous_overlay(m, res["delta"], base["transform"], -res["lim"], res["lim"], "RdBu",
                               "Change in predicted TL/m² (%)", "Scenario change (%)")
    folium.LayerControl(collapsed=True).add_to(m)
    out = st_folium(m, key="scen_map", height=580, use_container_width=True, returned_objects=["last_clicked"])
    clk = out.get("last_clicked") if out else None
    if clk and st.session_state.get("scen_last") != (clk["lat"], clk["lng"]):
        st.session_state.scen_last = (clk["lat"], clk["lng"])
        if inside_study_area(clk["lng"], clk["lat"]):
            st.session_state.facilities.append({"lat": clk["lat"], "lon": clk["lng"], "layer": layer})
            st.rerun()
        else:
            st.error("Outside the study area.")
    c1, c2 = st.columns(2)
    if c1.button("▶️ Run scenario", type="primary"):
        extra = {}
        for f in st.session_state.facilities:
            x, y = store.project(f["lon"], f["lat"])
            geom = Point(float(x), float(y))
            extra.setdefault(f["layer"], []).append(geom.buffer(80) if f["layer"] == "park" else geom)
        with st.spinner("Recomputing features and predicting the grid…"):
            sc = predict_grid(b, store, overrides={"emsal": emsal, "imar_durumu": imar}, extra_geoms=extra,
                              res_m=SCENARIO_RES)
            base_ref = base["value"]
            delta = (sc["value"] - base_ref) / base_ref * 100
            lim = float(max(1.0, np.nanpercentile(np.abs(delta), 99)))
            st.session_state.scenario_result = {"delta": delta, "lim": lim, "value": sc["value"],
                                                "median_new": float(np.nanmedian(sc["value"])),
                                                "median_old": base["median"],
                                                "affected": float(np.nanmean(np.abs(delta) > 1) * 100)}
        st.rerun()
    if c2.button("🗑️ Clear facilities and result"):
        st.session_state.facilities, st.session_state.scenario_result = [], None
        st.rerun()
    if res is not None:
        k1, k2, k3 = st.columns(3)
        k1.metric("Median TL/m² (baseline)", f"{res['median_old']:,.0f}")
        k2.metric("Median TL/m² (scenario)", f"{res['median_new']:,.0f}",
                  f"{(res['median_new'] / res['median_old'] - 1):+.1%}")
        k3.metric("Cells changing more than 1 %", f"{res['affected']:.1f} %")
        st.download_button("⬇️ Download scenario change raster (GeoTIFF)", data=_tif_bytes(res["delta"], base["transform"]),
                           file_name="scenario_change_pct.tif")


def _tif_bytes(arr, transform):
    tmp = PREDICTIONS / "_tmp_download.tif"
    write_grid_tif(arr, transform, tmp)
    return tmp.read_bytes()


def page_index():
    st.subheader("📊 Land price index map (study-area median = 100)")
    g = get_grid(current_version())
    st.write(f"Model **{current_version()}** · 30 m grid · reference parcel: "
             f"{CFG['model']['reference_parcel']} · median = **{g['median']:,.0f} TL/m²** = index 100")
    unit = st.radio("Unit", ["Grid cells (30 m)", "Mahalle"], horizontal=True)
    m = base_map(st.session_state.basemap)
    if unit.startswith("Grid"):
        add_index_overlay(m, g["index"], g["transform"])
    else:
        mh = get_mahalle(current_version())
        if mh is None:
            st.info("No mahalle boundaries found (data/features/vectors/mahalle.geojson).")
        else:
            folium.GeoJson(mh.__geo_interface__, name="Mahalle index",
                           style_function=lambda f: {"fillColor": INDEX_COLORS[int(np.digitize(f["properties"]["price_index"], INDEX_BINS))],
                                                     "color": "#333", "weight": 1, "fillOpacity": 0.75},
                           tooltip=folium.GeoJsonTooltip(["mahalle", "pred_tl_m2", "price_index"],
                                                         aliases=["Mahalle", "Median TL/m²", "Index"],
                                                         localize=True)).add_to(m)
            add_legend(m, "Mahalle price index<br><span style='font-weight:400'>district median = 100</span>",
                       INDEX_LEGEND)
            st.dataframe(mh.drop(columns="geometry").sort_values("price_index", ascending=False).round(1),
                         hide_index=True, width="stretch")
    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, key="index_map", height=620, use_container_width=True, returned_objects=[])


def page_upload():
    st.subheader("⬆️ Upload new data and update the model")
    tab1, tab2, tab3 = st.tabs(["New listings (labels)", "Feature layers", "Retrain & compare"])
    with tab1:
        st.markdown("Upload new **Satılık Arsa** listings as **CSV** or **GeoJSON (points)** following the template. "
                    "Required columns: `latitude, longitude, fiyat_tl, m2, imar_durumu`; optional: "
                    "`ilan_tarihi, emsal, gabari, tapu_durumu, kimden`. Do not include seller names or phone numbers.")
        st.download_button("⬇️ Listings template (CSV)", (ROOT / "templates" / "listings_template.csv").read_bytes(),
                           "listings_template.csv")
        f = st.file_uploader("Listings file", type=["csv", "geojson", "json"], key="up_list")
        if f:
            df, errs = read_table(f.name, f.getvalue())
            errs = errs or validate_upload(df)
            if errs:
                st.error(f"❌ {len(errs)} problem(s) found. Nothing was saved. Fix the file and upload again:")
                st.code("\n".join(errs[:50]) + ("\n…" if len(errs) > 50 else ""))
            else:
                st.success(f"✅ {len(df)} rows are valid.")
                st.dataframe(df.head(20), width="stretch")
                if st.button("Save these listings", type="primary"):
                    n = save_uploaded_listings(df)
                    st.cache_data.clear()
                    st.success(f"Saved. {n} uploaded listings in total. Go to **Retrain & compare**.")
    with tab2:
        st.markdown("Add features to a local vector layer (e.g. new schools or bus stops) as **GeoJSON** or "
                    "**CSV** with `latitude, longitude`. Distances are then recomputed locally.")
        st.download_button("⬇️ Feature template (CSV)", (ROOT / "templates" / "feature_points_template.csv").read_bytes(),
                           "feature_points_template.csv")
        layer = st.selectbox("Target layer", list(CFG["features"]["vectors"]))
        f2 = st.file_uploader("Feature file", type=["geojson", "json", "csv"], key="up_feat")
        if f2:
            g, errs = validate_vector_upload(f2.name, f2.getvalue())
            if errs:
                st.error("❌ " + " ".join(errs))
            else:
                st.success(f"✅ {len(g)} valid feature(s) ({', '.join(g.geom_type.unique())}).")
                if st.button("Add to layer", type="primary"):
                    name = save_vector_upload(layer, g)
                    get_store().reload_vector(layer)
                    st.cache_data.clear()
                    st.success(f"Added as {name}. Retrain to use the new features in the model.")
    with tab3:
        reg = registry()
        st.write("Model versions")
        st.dataframe(pd.DataFrame(reg["versions"]).round(3), hide_index=True, width="stretch")
        full = st.checkbox("Full re-tuning of all 3 models (slower, ~1 min)", value=False)
        if st.button("🔁 Retrain with uploaded data", type="primary"):
            bar = st.progress(0.0, "Starting…")
            rep = retrain(get_store(), full_tune=full, progress=lambda f, msg: bar.progress(min(f, 1.0), msg))
            bar.progress(1.0, "Predicting the updated map…")
            st.cache_data.clear()
            st.session_state.last_update = rep
            st.rerun()
        rep = st.session_state.get("last_update")
        if rep:
            b, a = rep["before"], rep["after"]
            st.success(f"New model **{a['version']}** ({a['model']}) created {a['created']}.")
            comp = pd.DataFrame([b, a], index=["Before", "After"])[["version", "created", "model", "n_train", "r2", "rmse", "mae"]]
            comp.columns = ["Version", "Date", "Model", "Training listings", "R² (spatial CV)", "RMSE TL/m²", "MAE TL/m²"]
            st.dataframe(comp.round(3), width="stretch")
            if "old_model_on_uploaded" in rep:
                o = rep["old_model_on_uploaded"]
                st.caption(f"Old model on the uploaded listings: R²={o['r2']:.3f}, RMSE={o['rmse']:,.0f} TL/m²")
            gb, ga = get_grid(b["version"]), get_grid(a["version"])
            c1, c2 = st.columns(2)
            for col, gg, lab in [(c1, gb, f"Before ({b['version']})"), (c2, ga, f"After ({a['version']})")]:
                with col:
                    st.markdown(f"**{lab}**: median {gg['median']:,.0f} TL/m²")
                    mm = base_map(st.session_state.basemap, zoom=12)
                    add_index_overlay(mm, gg["index"], gg["transform"])
                    st_folium(mm, key=f"upd_{lab}", height=380, use_container_width=True, returned_objects=[])


def page_model():
    st.subheader("📈 Model performance, explanation and downloads")
    b = get_bundle(current_version())
    st.markdown(f"Current model: **{b['name']} {b['version']}**, trained {b['created']} on {b['n_train']} listings. "
                f"Spatial block CV: R² = **{b['cv_metrics']['r2']:.3f}**, RMSE = **{b['cv_metrics']['rmse']:,.0f} TL/m²**")
    if (OUTPUTS / "model_comparison.csv").exists():
        st.write("Model comparison (initial training, spatial block cross-validation)")
        st.dataframe(pd.read_csv(OUTPUTS / "model_comparison.csv"), hide_index=True, width="stretch")
    with st.expander("Hyper-parameter tuning (all trials)"):
        if (OUTPUTS / "tuning_results.csv").exists():
            st.dataframe(pd.read_csv(OUTPUTS / "tuning_results.csv"), hide_index=True, width="stretch")
    cols = st.columns(2)
    for i, (fn, cap) in enumerate([("shap_summary.png", "SHAP summary (best model)"),
                                   ("shap_importance.png", "Mean |SHAP| importance"),
                                   ("observed_vs_predicted.png", "Observed vs predicted (out-of-fold)"),
                                   ("lisa_map.png", "Global Moran's I and LISA clusters")]):
        if (FIGURES / fn).exists():
            cols[i % 2].image(str(FIGURES / fn), caption=cap)
    if (OUTPUTS / "morans_i.json").exists():
        st.json(json.loads((OUTPUTS / "morans_i.json").read_text()), expanded=False)

    st.markdown("### ⬇️ Download valuation results")
    gdf = get_listings(current_version(), uploads_stamp())
    g = get_grid(current_version())
    out = gdf.drop(columns="geometry")[["ilan_no", "source", "ilan_tarihi", "latitude", "longitude", "imar_durumu",
                                         "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "pred_value_tl",
                                         "asking_vs_pred_pct", "price_label"]]
    c1, c2, c3 = st.columns(3)
    c1.download_button("Listings + predictions (CSV)", out.round(2).to_csv(index=False), "listing_valuations.csv")
    c1.download_button("Listings + predictions (GeoJSON)", gdf[[*out.columns, "geometry"]].to_json(),
                       "listing_valuations.geojson")
    if c2.button("Prepare grid predictions (CSV, zipped)"):
        st.session_state.grid_csv = grid_csv_zip(current_version())
    if st.session_state.get("grid_csv"):
        c2.download_button("Grid predictions (CSV.zip)", st.session_state.grid_csv, "grid_predictions.zip")
    c2.download_button("Value grid TL/m² (GeoTIFF)", _tif_bytes(g["value"], g["transform"]), "value_grid.tif")
    c3.download_button("Price index grid (GeoTIFF)", _tif_bytes(g["index"], g["transform"]), "price_index.tif")
    mh = get_mahalle(current_version())
    if mh is not None:
        c3.download_button("Mahalle index (GeoJSON)", mh.to_json(), "mahalle_index.geojson")


def page_about():
    st.subheader("ℹ️ About, data sources and method")
    st.markdown((ROOT / "data_dictionary.md").read_text(encoding="utf-8"))


PAGES = {
    "🗺️ Map & click valuation": page_map,
    "⚖️ Fair-price check": page_fair,
    "🔎 Search best value": page_search,
    "🎨 Filter & visualise": page_filter,
    "🧪 Scenarios": page_scenario,
    "📊 Price index map": page_index,
    "⬆️ Upload & update model": page_upload,
    "📈 Model & downloads": page_model,
    "ℹ️ About & data": page_about,
}

header()
with st.sidebar:
    st.markdown(f"**{P['title']}**")
    st.caption("Group: " + ", ".join(m["name"] for m in P["members"]))
    st.caption(f"Supervisor: {P['supervisor']}")
    page = st.radio("Page", list(PAGES))
    st.session_state.basemap = st.toggle("Background map (street / satellite)", value=True,
                                         help="Optional online background only. All data, predictions and maps are "
                                              "computed locally; switch it off and the app still works.")
    st.caption(f"Model: {current_version()} · fair band ±{BAND:.0%}")
PAGES[page]()
st.markdown("---")
st.caption(f"{P['title']} — {P['course']} — Group: " + ", ".join(m["name"] for m in P["members"])
           + f" — Supervisor: {P['supervisor']}. Results are guidance only, not an official appraisal.")
