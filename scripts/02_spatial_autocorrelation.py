"""Global Moran's I and LISA map of unit land value (log TL/m²)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from landval.config import FIGURES, OUTPUTS, PROCESSED, load_config
from landval.pipeline import study_area
from landval.spatial import global_morans_i, knn_weights, local_morans_i

gdf = gpd.read_file(PROCESSED / "value_points.gpkg")
v = np.log(gdf.unit_tl_m2.values)
nbrs = knn_weights(gdf.x.values, gdf.y.values, k=8)
g = global_morans_i(v, nbrs)
print("Global Moran's I (log TL/m², 8-NN, 999 permutations):", json.dumps(g, indent=2))
(OUTPUTS / "morans_i.json").write_text(json.dumps(g, indent=2))

Ii, p, cluster = local_morans_i(v, nbrs)
gdf["lisa_I"], gdf["lisa_p"], gdf["lisa_cluster"] = Ii, p, cluster
gdf[["ilan_no", "unit_tl_m2", "lisa_I", "lisa_p", "lisa_cluster", "geometry"]].to_file(
    PROCESSED / "lisa_clusters.geojson", driver="GeoJSON")
print(gdf.lisa_cluster.value_counts().to_string())

colors = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61", "Low-High": "#abd9e9",
          "Not significant": "#d9d9d9"}
gdf = gdf.to_crs(load_config()["study_area"]["projected_crs"])
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
sa = study_area(gdf.crs)
for ax in axes:
    sa.boundary.plot(ax=ax, color="black", lw=0.8)
gdf.plot(ax=axes[0], column="unit_tl_m2", cmap="viridis", legend=True, markersize=18,
         legend_kwds={"label": "TL/m²", "shrink": 0.7})
axes[0].set_title("Listing unit price (TL/m²)")
for lab, c in colors.items():
    sub = gdf[gdf.lisa_cluster == lab]
    if len(sub):
        sub.plot(ax=axes[1], color=c, markersize=18, label=f"{lab} ({len(sub)})", edgecolor="k", linewidth=0.2)
axes[1].legend(loc="lower left", fontsize=8)
axes[1].set_title(f"LISA clusters (p<0.05) — Global Moran's I = {g['I']:.3f}, p = {g['p_value']:.3f}")
for ax in axes:
    ax.set_xticks([]), ax.set_yticks([])
plt.tight_layout()
plt.savefig(FIGURES / "lisa_map.png", dpi=150)
print("Saved", FIGURES / "lisa_map.png")
