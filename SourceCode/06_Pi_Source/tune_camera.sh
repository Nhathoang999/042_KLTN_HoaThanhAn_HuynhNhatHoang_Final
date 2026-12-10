#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$APP_DIR/.env"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE not found. Run sudo ./install.sh first." >&2
  exit 1
fi

backup="$ENV_FILE.backup.$(date +%Y%m%d_%H%M%S)"
cp --preserve=mode,ownership,timestamps "$ENV_FILE" "$backup"

upsert() {
  local key="$1" value="$2"
  if grep -q "^${key}=" "$ENV_FILE"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$ENV_FILE"
  else
    printf '\n%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}

upsert CAMERA_FPS 25
upsert CAMERA_FOURCC MJPG
upsert CAMERA_AUTOFOCUS true
upsert CAMERA_TEMPORAL_DENOISE 0.12
upsert WEB_FPS 25
upsert JPEG_QUALITY 78
upsert POSE_MODEL_VARIANT lite
upsert POSE_INPUT_WIDTH 320
upsert POSE_INPUT_HEIGHT 240
upsert MODEL_TARGET_FPS 18

camera_index="$(sed -n 's/^CAMERA_INDEX=//p' "$ENV_FILE" | head -n1)"
camera_index="${camera_index:-0}"

echo "Updated performance settings. Backup: $backup"
if command -v v4l2-ctl >/dev/null 2>&1; then
  # Restore neutral UVC image controls. The tested camera was running with
  # saturation=475 and sharpness=180, which exaggerates chroma noise and
  # compression artefacts. Unsupported controls are deliberately non-fatal.
  camera_device="/dev/video${camera_index}"
  v4l2-ctl --device="$camera_device" --set-ctrl=brightness=0 || true
  v4l2-ctl --device="$camera_device" --set-ctrl=contrast=256 || true
  v4l2-ctl --device="$camera_device" --set-ctrl=saturation=256 || true
  v4l2-ctl --device="$camera_device" --set-ctrl=sharpness=128 || true
  v4l2-ctl --device="$camera_device" --set-ctrl=power_line_frequency=1 || true
  echo "Camera formats reported by /dev/video${camera_index}:"
  v4l2-ctl --device="$camera_device" --list-formats-ext || true
fi

sudo systemctl restart fall-detection-pi.service
echo "Service restarted. Open the dashboard and press Ctrl+F5."
echo "Check negotiated camera mode: journalctl -u fall-detection-pi -n 30 --no-pager"
