#!/usr/bin/env bash
# Rebuild everything from the listings + stored feature layers.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY scripts/01_build_dataset.py
$PY scripts/02_spatial_autocorrelation.py
$PY scripts/03_train_models.py
$PY scripts/04_predict_grid.py
echo "Done. Start the app with: streamlit run streamlit_app.py"
