#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR=../models/merged
OUT_FILE=../models/model.gguf
CONVERTER=../tools/llama.cpp/convert_hf_to_gguf.py

python "$CONVERTER" "$MODEL_DIR" \
  --outfile "$OUT_FILE" \
  --outtype f16 \
  --use-temp-file

echo "GGUF export done"
