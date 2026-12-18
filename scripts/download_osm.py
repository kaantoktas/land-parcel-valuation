"""Download the OpenStreetMap accessibility layers ONCE (Overpass API) and store them in
data/features/vectors/. Run this during data preparation only — the web app never calls OSM.

Usage:  python scripts/download_osm.py           (uses study_area.bbox from config.yaml)
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import requests
from shapely.geometry import LineString, Point, Polygon

from landval.config import VECTORS, load_config

URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "cme434-land-valuation-student-project"}

LAYERS = {
    "main_roads.geojson": 'way["highway"~"^(motorway|trunk|primary|secondary)(_link)?$"]',
    "transit_stops.geojson": ['node["highway"="bus_stop"]', 'node["public_transport"~"station|platform|stop_position"]',
                              'node["railway"~"station|tram_stop|halt"]'],
    "schools.geojson": ['nwr["amenity"~"^(school|kindergarten|college|university)$"]'],
    "hospitals.geojson": ['nwr["amenity"~"^(hospital|clinic)$"]'],
    "parks.geojson": ['nwr["leisure"~"^(park|garden|playground)$"]'],
    "water.geojson": ['way["waterway"~"^(river|stream|canal)$"]', 'nwr["natural"~"^(water|coastline)$"]'],
    "mahalle.geojson": ['relation["boundary"="administrative"]["admin_level"~"^(8|10)$"]'],
}


def overpass(queries, bbox):
    s, w, n, e = bbox[1], bbox[0], bbox[3], bbox[2]
    q = "[out:json][timeout:180];(" + "".join(f"{x}({s},{w},{n},{e});" for x in queries) + ");out geom;"
    for attempt in range(6):   # the public server rate-limits: back off and retry
        r = requests.post(URL, data={"data": q}, headers=HEADERS, timeout=300)
        if r.status_code == 200:
            return r.json()["elements"]
        print(f"  Overpass HTTP {r.status_code}, retrying in {30 * (attempt + 1)} s")
        time.sleep(30 * (attempt + 1))
    r.raise_for_status()


def to_geom(el):
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way" and "geometry" in el:
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        closed = len(pts) > 3 and pts[0] == pts[-1]
        area_tags = {"leisure", "amenity", "natural"} & set(el.get("tags", {}))
        return Polygon(pts) if closed and area_tags else LineString(pts)
    if el["type"] == "relation" and "members" in el:
        outer = [[(p["lon"], p["lat"]) for p in m["geometry"]] for m in el["members"]
                 if m.get("role") == "outer" and "geometry" in m]
        from shapely.ops import linemerge, polygonize
        polys = list(polygonize(linemerge([LineString(o) for o in outer if len(o) > 1])))
        if polys:
            from shapely.ops import unary_union
            return unary_union(polys)
    return None


def main():
    bbox = load_config()["study_area"]["bbox"]
    for fname, queries in LAYERS.items():
        queries = [queries] if isinstance(queries, str) else queries
        els = overpass(queries, bbox)
        rows = [(to_geom(e), e.get("tags", {})) for e in els]
        rows = [(g, t) for g, t in rows if g is not None and not g.is_empty]
        g = gpd.GeoDataFrame({"name": [t.get("name") for _, t in rows],
                              "tags": [json.dumps(t, ensure_ascii=False) for _, t in rows]},
                             geometry=[g for g, _ in rows], crs=4326)
        g["source"] = f"OpenStreetMap contributors (ODbL), Overpass download {date.today()}"
        if fname == "mahalle.geojson":
            g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])]
        g.to_file(VECTORS / fname, driver="GeoJSON")
        print(f"{fname:24s} {len(g):5d} features")
        time.sleep(5)   # be polite to the public Overpass server


if __name__ == "__main__":
    main()
