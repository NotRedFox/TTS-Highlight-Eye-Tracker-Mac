#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -z "${PYTHON_BIN:-}" ]; then
  for cand in python3.12 python3.13 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      PYTHON_BIN="$cand"
      break
    fi
  done
fi
if [ -z "${PYTHON_BIN:-}" ] || ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: Python 3.11-3.13 not found. Install Python 3.12 (e.g., brew install python@3.12)."
  exit 1
fi
echo "==> Using Python: $($PYTHON_BIN --version)"

echo "==> Creating virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
echo "==> Installing Python dependencies..."
pip install -r requirements.txt

DATA_DIR="${HOME}/.eyereader"
mkdir -p "$DATA_DIR/voices" "$DATA_DIR/checks" "$DATA_DIR/gestures"

download_if_missing() {
  local url="$1"
  local dest="$2"
  if [ -f "$dest" ]; then
    echo "    [ok] $(basename "$dest") already present"
  else
    echo "    [dl] $(basename "$dest")..."
    curl -fL --progress-bar "$url" -o "$dest.tmp" && mv "$dest.tmp" "$dest"
  fi
}

echo "==> Checking MediaPipe models in $DATA_DIR..."
download_if_missing \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
  "$DATA_DIR/face_landmarker.task"
download_if_missing \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" \
  "$DATA_DIR/hand_landmarker.task"

echo "==> Checking optional espeak-ng for Kokoro TTS..."
if ! command -v espeak-ng >/dev/null 2>&1; then
  echo "    Note: espeak-ng not found. If Kokoro TTS needs it, run: brew install espeak-ng"
  echo "    (Eye Reader will automatically fall back to macOS 'say' if Kokoro is unavailable.)"
fi

echo ""
echo "Setup complete! Next steps:"
echo "  1. Grant Camera, Accessibility, and Screen Recording permissions to Terminal."
echo "  2. Run ./run.sh selftest"
echo "  3. Run ./run.sh setup-voice   (optional: downloads Kokoro neural voice ~350 MB)"
echo "  4. Run ./run.sh calibrate"
echo "  5. Run ./run.sh --dot         (or ./run.sh --mouse to test without webcam)"
