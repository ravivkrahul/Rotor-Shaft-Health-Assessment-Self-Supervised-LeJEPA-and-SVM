#!/usr/bin/env bash
# Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM
# Create .venv, install the package (editable) + all dependencies.
#   bash setup_venv.sh          # default (PyPI torch; CUDA build on Linux)
#   bash setup_venv.sh --cpu    # smaller CPU-only torch wheel
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), "Python >= 3.9 required"'
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if [ "$1" == "--cpu" ]; then
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
pip install -e .
echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Run pipeline:         lejepa-svm"
echo "Run dashboard:        streamlit run dashboard/app.py"
