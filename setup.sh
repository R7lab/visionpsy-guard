#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible CPU setup for VisionPsy-Guard (total download ~600 MB)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT_DIR/bin" "$ROOT_DIR/models"

if [[ ! -x "$ROOT_DIR/bin/llama-b11938/llama-server" ]]; then
  echo "[1/3] Downloading prebuilt llama.cpp b11938 (ubuntu-x64, ~22 MB)..."
  curl -fL --retry 3 -o "$ROOT_DIR/bin/llama-b11938.tar.gz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/b11938/llama-b11938-bin-ubuntu-x64.tar.gz"
  tar -xzf "$ROOT_DIR/bin/llama-b11938.tar.gz" -C "$ROOT_DIR/bin/"
  rm -f "$ROOT_DIR/bin/llama-b11938.tar.gz"
fi

if [[ ! -f "$ROOT_DIR/models/VisionPsy2-850M-q4_k_m-imat.gguf" ]]; then
  echo "[2/3] Downloading VisionPsy2-850M-q4_k_m-imat.gguf (~443 MB)..."
  curl -fL --retry 3 -o "$ROOT_DIR/models/VisionPsy2-850M-q4_k_m-imat.gguf" \
    "https://huggingface.co/qvac/VisionPsy2-850M-GGUF/resolve/main/VisionPsy2-850M-q4_k_m-imat.gguf"
fi

if [[ ! -f "$ROOT_DIR/models/mmproj-VisionPsy2-850M-q8.gguf" ]]; then
  echo "[3/3] Downloading mmproj-VisionPsy2-850M-q8.gguf (~109 MB)..."
  curl -fL --retry 3 -o "$ROOT_DIR/models/mmproj-VisionPsy2-850M-q8.gguf" \
    "https://huggingface.co/qvac/VisionPsy2-850M-GGUF/resolve/main/mmproj-VisionPsy2-850M-q8.gguf"
fi

echo "Done! Disk footprint:"
du -sh "$ROOT_DIR/bin" "$ROOT_DIR/models"

if ! python3 -c "import numpy, PIL" >/dev/null 2>&1; then
  echo "WARNING: Missing Python packages (numpy, Pillow). Install with: pip install -r requirements.txt"
fi
if ! command -v tesseract >/dev/null 2>&1; then
  echo "WARNING: 'tesseract' not found. Install for full zero-DAWG OCR checks: sudo apt-get install -y tesseract-ocr"
fi

echo "Run unit tests: python3 tests/test_core.py && python3 tests/test_v2.py"
echo "Run benchmark:  python3 run_eval.py --restart-every 7 --save-annotated"
