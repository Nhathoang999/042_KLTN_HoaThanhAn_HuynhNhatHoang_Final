#!/usr/bin/env bash
# Chuyển .env của Pi đã cài từ bản cũ sang cấu hình Thuật toán 2.2 (tau = 0,784,
# theta_lie = 0, T_post = 3 s, T_c = 30 s, bước trượt 15 khung) và bật metrics.csv.
set -euo pipefail
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$APP_DIR/.env"
[[ -f "$ENV_FILE" ]] || { echo "ERROR: $ENV_FILE not found. Run sudo ./install.sh first." >&2; exit 1; }
backup="$ENV_FILE.backup.$(date +%Y%m%d_%H%M%S)"
cp --preserve=mode,ownership,timestamps "$ENV_FILE" "$backup"

upsert() {
  local key="$1" value="$2"
  if grep -q "^${key}=" "$ENV_FILE"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$key" "$value" >> "$ENV_FILE"
  fi
}

# Bỏ các khóa của cơ chế cũ (p >= 0,90 + 5 lần liên tiếp + góc thân >= 45 độ).
sed -i '/^FALL_CONFIRMATION_WINDOWS=/d;/^MIN_TORSO_ANGLE_DEGREES=/d' "$ENV_FILE"
upsert FALL_CONFIDENCE_THRESHOLD ""
upsert WINDOW_STRIDE 5
upsert LIE_ANGLE_DEGREES 0
upsert THETA_FRAMES 5
upsert FALL_POST_CONFIRM_SECONDS 3
upsert FALL_ALERT_COOLDOWN_SECONDS 30
upsert FALL_DISPLAY_SECONDS 10
upsert METRICS_LOG true
# Pi 4 tuning: camera 25 FPS, lighter web stream, 18 FPS time-grid windows, IP location
upsert CAMERA_FPS 25
upsert WEB_FPS 12
upsert WINDOW_RESAMPLE true
upsert LOCATION_FROM_WIFI true
upsert LOCATION_FROM_IP true

echo "Updated alert settings to Algorithm 2.2. Backup: $backup"
sudo systemctl restart fall-detection-pi.service
echo "Service restarted. Metrics: $APP_DIR/data/metrics.csv"
