"""Folium helpers: raster overlays (rendered locally, no tile service needed) and legends."""
from __future__ import annotations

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
    lut = (np.array([to_rgba(c, alpha) for c in colors]) * 255).astype("uint8")
    rgba = lut[idx]
    rgba[np.isnan(arr)] = 0
    return rgba


def rgba_continuous(arr, vmin, vmax, cmap="magma", alpha=0.75):
    norm = np.clip((arr - vmin) / (vmax - vmin + 1e-12), 0, 1)
    rgba = colormaps[cmap](np.nan_to_num(norm))
    rgba[..., 3] = alpha
    rgba[np.isnan(arr)] = 0
    return (rgba * 255).astype("uint8")


TILES = {
    # name -> (url, attribution). Online background only: the app works without them (toggle in the sidebar).
    "Street map": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                   "Tiles &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors"),
    "Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                  "Tiles &copy; Esri, Maxar, Earthstar Geographics"),
    "OpenStreetMap": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", "&copy; OpenStreetMap contributors"),
}

MAP_CSS = """<style>
.leaflet-container{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#eef0f3}
.leaflet-popup-content-wrapper{border-radius:12px;box-shadow:0 6px 24px rgba(0,0,0,.18)}
.leaflet-popup-content{margin:12px 14px;font-size:13px;line-height:1.45}
.leaflet-control-layers{border-radius:10px!important;border:none!important;box-shadow:0 2px 10px rgba(0,0,0,.2)!important}
.leaflet-bar{border:none!important;box-shadow:0 2px 10px rgba(0,0,0,.2)!important;border-radius:10px!important;overflow:hidden}
.lv-legend{position:absolute;z-index:1000;bottom:24px;right:12px;background:rgba(255,255,255,.95);padding:10px 12px;
 border-radius:12px;box-shadow:0 2px 12px rgba(0,0,0,.2);font-size:12px;line-height:1.5;max-width:230px}
.lv-legend b{display:block;margin-bottom:4px;font-size:12.5px}
.lv-legend i{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:6px;vertical-align:-2px}
</style>"""


def base_map(show_basemap: bool, zoom: int = 13, center=None) -> folium.Map:
    lon_c, lat_c = load_config()["study_area"]["city_centre"]
    m = folium.Map(location=center or [lat_c, lon_c], zoom_start=zoom, tiles=None, control_scale=True,
                   zoom_control=True, prefer_canvas=True)
    m.get_root().header.add_child(folium.Element(MAP_CSS))
    if show_basemap:
        for i, (name, (url, attr)) in enumerate(TILES.items()):
            folium.TileLayer(url, attr=attr, name=name, max_zoom=19, show=(i == 0), overlay=False,
                             control=True).add_to(m)
    folium.GeoJson(study_area().__geo_interface__, name="District boundary",
                   style_function=lambda f: {"color": "#1f3b57", "weight": 2.5, "dashArray": "6 6",
                                             "fillOpacity": 0}).add_to(m)
    from folium.plugins import Fullscreen
    Fullscreen(position="topleft").add_to(m)
    return m


def add_legend(m, title, items, left=False):
    """items: list of (color, label). Rendered as a card in a bottom corner of the map."""
    rows = "".join(f"<div><i style='background:{c}'></i>{l}</div>" for c, l in items)
    pos = "left:12px;right:auto;bottom:64px" if left else ""
    m.get_root().html.add_child(folium.Element(f"<div class='lv-legend' style='{pos}'><b>{title}</b>{rows}</div>"))


def add_gradient_legend(m, title, cmap, vmin, vmax, fmt="{:+.0f}%"):
    stops = ",".join(f"rgb{tuple(int(255 * c) for c in colormaps[cmap](t)[:3])}" for t in np.linspace(0, 1, 7))
    m.get_root().html.add_child(folium.Element(
        f"<div class='lv-legend'><b>{title}</b><div style='height:12px;border-radius:6px;"
        f"background:linear-gradient(90deg,{stops})'></div><div style='display:flex;justify-content:space-between'>"
        f"<span>{fmt.format(vmin)}</span><span>0</span><span>{fmt.format(vmax)}</span></div></div>"))


INDEX_LEGEND = list(zip(INDEX_COLORS[::-1], INDEX_LABELS[::-1]))


def add_index_overlay(m, index_arr, transform, name="Price index (median = 100)", opacity=0.5, legend=True):
    arr, bounds = to_wgs84(index_arr, transform)
    folium.raster_layers.ImageOverlay(rgba_classes(arr, alpha=1.0), bounds=bounds, name=name, opacity=opacity,
                                      mercator_project=True, pixelated=False).add_to(m)
    if legend:
        add_legend(m, "Land price index<br><span style='font-weight:400'>district median = 100</span>", INDEX_LEGEND)
    return arr, bounds


def add_continuous_overlay(m, arr_proj, transform, vmin, vmax, cmap, caption, name, opacity=0.7):
    arr, bounds = to_wgs84(arr_proj, transform)
    folium.raster_layers.ImageOverlay(rgba_continuous(arr, vmin, vmax, cmap, alpha=1.0), bounds=bounds, name=name,
                                      opacity=opacity, mercator_project=True, pixelated=False).add_to(m)
    add_gradient_legend(m, caption, cmap, vmin, vmax)
