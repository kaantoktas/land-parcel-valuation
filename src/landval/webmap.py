"""Folium helpers: raster overlays (rendered locally, no tile service needed) and legends."""
from __future__ import annotations

import branca.colormap as bcm
import folium
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgba
from rasterio.warp import Resampling, calculate_default_transform, reproject

from .config import load_config
from .pipeline import INDEX_BINS, INDEX_COLORS, INDEX_LABELS, study_area


def to_wgs84(arr, transform):
    """Reproject a projected grid to EPSG:4326; returns (array, [[south, west], [north, east]])."""
    src_crs = load_config()["study_area"]["projected_crs"]
    h, w = arr.shape
    left, top = transform.c, transform.f
    right, bottom = left + transform.a * w, top + transform.e * h
    dst_t, dw, dh = calculate_default_transform(src_crs, "EPSG:4326", w, h, left, bottom, right, top)
    out = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=transform, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=dst_t, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.nearest)
    west, north = dst_t.c, dst_t.f
    east, south = west + dst_t.a * dw, north + dst_t.e * dh
    return out, [[south, west], [north, east]]


def rgba_classes(arr, bins=INDEX_BINS, colors=INDEX_COLORS, alpha=0.75):
    idx = np.digitize(np.nan_to_num(arr, nan=-1), bins)
    lut = np.array([to_rgba(c, alpha) for c in colors])
    rgba = lut[idx]
    rgba[np.isnan(arr)] = 0
    return (rgba * 255).astype("uint8")


def rgba_continuous(arr, vmin, vmax, cmap="magma", alpha=0.75):
    norm = np.clip((arr - vmin) / (vmax - vmin + 1e-12), 0, 1)
    rgba = colormaps[cmap](np.nan_to_num(norm))
    rgba[..., 3] = alpha
    rgba[np.isnan(arr)] = 0
    return (rgba * 255).astype("uint8")


def base_map(show_basemap: bool, zoom: int = 12) -> folium.Map:
    lon0, lat0, lon1, lat1 = load_config()["study_area"]["bbox"]
    m = folium.Map(location=[(lat0 + lat1) / 2, (lon0 + lon1) / 2], zoom_start=zoom,
                   tiles="OpenStreetMap" if show_basemap else None, control_scale=True)
    if not show_basemap:   # offline: plain background, everything else is drawn from local data
        m.get_root().html.add_child(folium.Element("<style>.leaflet-container{background:#f4f1ea}</style>"))
    folium.GeoJson(study_area().__geo_interface__, name="Study area",
                   style_function=lambda f: {"color": "#222", "weight": 2, "fillOpacity": 0}).add_to(m)
    return m


def add_index_overlay(m, index_arr, transform, name="Price index (median = 100)"):
    arr, bounds = to_wgs84(index_arr, transform)
    folium.raster_layers.ImageOverlay(rgba_classes(arr), bounds=bounds, name=name, mercator_project=True,
                                      pixelated=True).add_to(m)
    legend = bcm.StepColormap(INDEX_COLORS, index=[0, *INDEX_BINS, 400], vmin=0, vmax=400,
                              caption="Land price index (study-area median = 100): " + " | ".join(INDEX_LABELS))
    legend.add_to(m)
    return arr, bounds


def add_continuous_overlay(m, arr_proj, transform, vmin, vmax, cmap, caption, name):
    arr, bounds = to_wgs84(arr_proj, transform)
    folium.raster_layers.ImageOverlay(rgba_continuous(arr, vmin, vmax, cmap), bounds=bounds, name=name,
                                      mercator_project=True, pixelated=True).add_to(m)
    colors = [colormaps[cmap](t) for t in np.linspace(0, 1, 9)]
    bcm.LinearColormap(colors, vmin=vmin, vmax=vmax, caption=caption).add_to(m)
