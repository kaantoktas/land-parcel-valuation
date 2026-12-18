"""Predict land value (TL/m²) for a reference parcel on a 30 m grid over the whole study area;
write value + price-index GeoTIFFs, grid CSV, mahalle index and a PNG map."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from landval.config import FIGURES, PREDICTIONS
from landval.features import FeatureStore
from landval.model import load_bundle
from landval.pipeline import mahalle_index, predict_grid

bundle = load_bundle()
store = FeatureStore()
tag = bundle["version"]
res = predict_grid(bundle, store, tag=tag)
print(f"Model {tag}: {len(res['cells'])} grid cells, median {res['median']:.0f} TL/m²")
mh = mahalle_index(res)
if mh is not None:
    mh.to_file(PREDICTIONS / f"mahalle_index_{tag}.geojson", driver="GeoJSON")
(PREDICTIONS / f"grid_summary_{tag}.json").write_text(json.dumps({"median_tl_m2": res["median"],
                                                                   "cells": len(res["cells"])}))

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
t = res["transform"]
ext = [t.c, t.c + t.a * res["value"].shape[1], t.f + t.e * res["value"].shape[0], t.f]
vmin, vmax = np.nanpercentile(res["value"], [1, 99.5])
im = ax[0].imshow(res["value"], extent=ext, cmap="magma", norm=LogNorm(vmin=max(vmin, 1), vmax=vmax))
cb0 = plt.colorbar(im, ax=ax[0], shrink=0.7, label="Predicted TL/m² (log scale)")
cb0.ax.minorticks_off()
ticks = [t for t in [100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000] if vmin <= t <= vmax]
cb0.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
ax[0].set_title("Predicted land value (reference parcel)")
im = ax[1].imshow(res["index"], extent=ext, cmap="RdYlGn_r", norm=LogNorm(vmin=25, vmax=400))
cb = plt.colorbar(im, ax=ax[1], shrink=0.7, label="Price index (median = 100)")
cb.ax.minorticks_off()
cb.set_ticks([25, 50, 100, 200, 400], labels=["25", "50", "100", "200", "400"])
ax[1].set_title("Land price index")
for a in ax:
    a.set_xticks([]), a.set_yticks([])
plt.tight_layout()
plt.savefig(FIGURES / "land_value_map.png", dpi=150)
print("Saved", FIGURES / "land_value_map.png")
