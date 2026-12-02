#!/usr/bin/env bash
# Download the Transfermarkt dataset from Kaggle into data/raw (run on the host, once).
# Needs a Kaggle API token in ~/.kaggle/kaggle.json (Kaggle -> Settings -> API -> Create New Token).
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v kaggle >/dev/null; then
  python3 -m pip install --user --quiet kaggle || python3 -m pip install --user --quiet --break-system-packages kaggle
  export PATH="$HOME/.local/bin:$PATH"
fi

mkdir -p data/raw
kaggle datasets download -d davidcariboo/player-scores -p data/raw --unzip --force
date -u +"%Y-%m-%d" > data/raw/DOWNLOADED_AT
ls -lh data/raw
