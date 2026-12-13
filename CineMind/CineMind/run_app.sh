#!/usr/bin/env bash
# CineMind - one command to install and launch on macOS/Linux.
set -e
cd "$(dirname "$0")"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip >/dev/null
python -m pip install -r requirements.txt

if [ ! -f artifacts/cinemind_models.joblib ]; then
  echo "Training models (about a minute)..."
  python -m src.train_all
fi

python -m streamlit run app.py
