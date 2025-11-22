#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-experiments/configs/default.yaml}
RAW_ROOT=${RAW_ROOT:-data/cesnet/raw/ctts24}
PROCESSED_ROOT=${PROCESSED_ROOT:-data/cesnet/processed}
INTERIM_ROOT=${INTERIM_ROOT:-data/cesnet/interim}

if [[ -n "${CTTS24_DOI:-}" ]]; then
  echo "[repro] Downloading dataset using DOI ${CTTS24_DOI}" >&2
  python3 datasets/cesnet/download.py --doi "$CTTS24_DOI" --raw-root "$RAW_ROOT"
else
  echo "[repro] CTTS24_DOI not set; skipping download." >&2
fi

python3 datasets/cesnet/prepare.py \
  --raw-root "$RAW_ROOT" \
  --processed-root "$PROCESSED_ROOT" \
  --interim-root "$INTERIM_ROOT"

python3 experiments/run.py --config "$CONFIG"
