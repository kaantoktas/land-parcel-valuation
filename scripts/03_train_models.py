"""Train, tune and compare RandomForest / XGBoost / LightGBM with spatial block CV; explain with SHAP."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from landval.config import FIGURES, OUTPUTS, PROCESSED, load_config
from landval.model import fit_final, reset_registry, save_bundle, save_oof, spatial_blocks, tune_and_compare
from landval.pipeline import model_matrix

cfg = load_config()["model"]
gdf = gpd.read_file(PROCESSED / "value_points.gpkg")
X = model_matrix(gdf)
y = gdf.unit_tl_m2.values
groups = spatial_blocks(gdf.x, gdf.y, cfg["cv_block_size_m"])
print(f"{len(y)} listings, {X.shape[1]} features, {len(np.unique(groups))} spatial blocks "
      f"of {cfg['cv_block_size_m']} m, {cfg['cv_folds']}-fold GroupKFold")

tuning, comp, best = tune_and_compare(X, y, groups, progress=lambda f, m: print(f"  [{f:4.0%}] {m}"))
tuning.round(4).to_csv(OUTPUTS / "tuning_results.csv", index=False)
comp.round(4).to_csv(OUTPUTS / "model_comparison.csv", index=False)
md = comp[["model", "r2", "rmse", "mae", "r2_fold_sd", "best_params"]].copy()
md.columns = ["Model", "R² (spatial CV)", "RMSE (TL/m²)", "MAE (TL/m²)", "R² fold SD", "Best parameters"]
(OUTPUTS / "model_comparison.md").write_text(md.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
print("\n", md.to_string(index=False))

best_name = comp.iloc[0]["model"]
b = best[best_name]
model = fit_final(best_name, b["params"], X, y)
reset_registry()   # initial training always becomes v1
bundle = save_bundle(model, best_name, b["params"], list(X.columns), b["metrics"], len(y),
                     note="initial training (scripts/03_train_models.py)")
save_oof(bundle["version"], gdf.ilan_no, b["oof"])
print(f"\nBest model: {best_name} -> saved as {bundle['version']}")

# --- figures ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].bar(comp.model, comp.r2, color="#4c72b0")
ax[0].set_ylabel("R² (spatial block CV)")
ax[1].bar(comp.model, comp.rmse, color="#dd8452")
ax[1].set_ylabel("RMSE (TL/m²)")
plt.tight_layout()
plt.savefig(FIGURES / "model_comparison.png", dpi=150)

plt.figure(figsize=(5.5, 5.5))
plt.scatter(y, b["oof"], s=12, alpha=0.6)
lim = [0, max(y.max(), b["oof"].max()) * 1.05]
plt.plot(lim, lim, "k--", lw=1)
plt.xlabel("Observed TL/m²"), plt.ylabel("Predicted TL/m² (out-of-fold)")
plt.title(f"{best_name}: spatial-CV R²={b['metrics']['r2']:.3f}")
plt.tight_layout()
plt.savefig(FIGURES / "observed_vs_predicted.png", dpi=150)

# --- SHAP ------------------------------------------------------------------
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X)
plt.figure()
shap.summary_plot(sv, X, show=False, max_display=20)
plt.title(f"SHAP summary — {best_name} (log TL/m²)")
plt.tight_layout()
plt.savefig(FIGURES / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close("all")
plt.figure()
shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=20)
plt.tight_layout()
plt.savefig(FIGURES / "shap_importance.png", dpi=150, bbox_inches="tight")
imp = dict(sorted(zip(X.columns, np.abs(sv).mean(0).round(5).tolist()), key=lambda t: -t[1]))
(OUTPUTS / "shap_importance.json").write_text(json.dumps(imp, indent=2))
print("Top SHAP features:", list(imp)[:8])
