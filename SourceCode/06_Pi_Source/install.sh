#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_USER="${SUDO_USER:-$(id -un)}"
RUN_GROUP="$(id -gn "$RUN_USER")"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: use Raspberry Pi OS Lite 64-bit (aarch64)." >&2
  exit 1
fi

if [[ "$APP_DIR" =~ [[:space:]] ]]; then
  echo "ERROR: move pi_source to a path without spaces before installing." >&2
  exit 1
fi

PY_MINOR="$($PYTHON_BIN -c 'import sys; print(sys.version_info.minor)')"
if (( PY_MINOR < 10 || PY_MINOR > 12 )); then
  echo "ERROR: MediaPipe ARM64 wheel supports Python 3.10-3.12 (found 3.${PY_MINOR}). On Raspberry Pi OS trixie install Python 3.11 and run: sudo PYTHON_BIN=/path/to/python3.11 bash install.sh" >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-dev libgl1 libglib2.0-0 libgomp1 v4l-utils ffmpeg openssl
if getent group gpio >/dev/null; then
  sudo usermod -a -G video,gpio "$RUN_USER"
else
  sudo usermod -a -G video "$RUN_USER"
fi

cd "$APP_DIR"
if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip wheel
.venv/bin/pip install --only-binary=:all: -r requirements-pi.txt
# MediaPipe's wheel declares jax/jaxlib for optional GenAI conversion tools.
# PoseLandmarker does not import them, and jaxlib is not published for this Pi
# platform. Install the official ARM64 wheel without those optional extras.
.venv/bin/pip install --no-deps --only-binary=:all: mediapipe==0.10.18
mkdir -p data/evidence

# Fail installation before registering the service if native wheels or model
# assets cannot actually be loaded on this Pi.
.venv/bin/python - <<'PY'
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from app.inference import PMGTransformerPredictor

root = Path.cwd()
pose_model = root / "runtime/assets/pose_landmarker_lite.task"
tflite_model = root / "runtime/models/float16/transformer_42.tflite"
assert cv2.__version__
assert pose_model.is_file() and tflite_model.is_file()
predictor = PMGTransformerPredictor(num_threads=1)
probability = predictor.predict(np.zeros((30, 51), dtype=np.float32))
assert np.isfinite(probability) and 0.0 <= probability <= 1.0
options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_model)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
)
landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
landmarker.close()
print(f"ARM64 runtime smoke test: OK (P(fall)={probability:.6f})")
PY

if [[ ! -f .env ]]; then
  cp .env.example .env
fi
VIEW_TOKEN="$(sed -n 's/^VIEWER_TOKEN=//p' .env | head -n1)"
if [[ ${#VIEW_TOKEN} -lt 16 || "$VIEW_TOKEN" == replace-* ]]; then
  VIEW_TOKEN="$(openssl rand -hex 32)"
  sed -i "s/^VIEWER_TOKEN=.*/VIEWER_TOKEN=${VIEW_TOKEN}/" .env
fi
chmod 600 .env
sudo chown -R "$RUN_USER:$RUN_GROUP" .venv data
sudo chown "$RUN_USER:$RUN_GROUP" .env

SERVICE_TMP="$(mktemp)"
sed -e "s|__APP_DIR__|$APP_DIR|g" -e "s|__RUN_USER__|$RUN_USER|g" -e "s|__RUN_GROUP__|$RUN_GROUP|g" \
  systemd/fall-detection-pi.service > "$SERVICE_TMP"
sudo install -m 0644 "$SERVICE_TMP" /etc/systemd/system/fall-detection-pi.service
rm -f "$SERVICE_TMP"
sudo systemctl daemon-reload
sudo systemctl enable --now fall-detection-pi.service

PI_IP="$(hostname -I | awk '{print $1}')"
echo
echo "Installed. Reboot once so the video group permission is applied: sudo reboot"
echo "After reboot open: http://${PI_IP:-PI_IP}:8002"
echo "Dashboard authentication: automatic server-side session (token is not displayed)"
echo "Service log: journalctl -u fall-detection-pi -f"
