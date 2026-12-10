"""Kiểm tra cấu hình Blynk trên Pi.

Chạy:  .venv/bin/python blynk_test.py            (ghi thử V0..V3)
       .venv/bin/python blynk_test.py --event    (ghi thử + gửi sự kiện fall_detected để thử thông báo)

Script đọc .env, dò server đúng vùng của tài khoản, ghi thử từng datastream và in
nguyên văn phản hồi của Blynk để biết sai ở đâu (token, vùng, datastream, event).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

REGIONS = ["https://sgp1.blynk.cloud", "https://blr1.blynk.cloud", "https://fra1.blynk.cloud",
           "https://lon1.blynk.cloud", "https://ny3.blynk.cloud", "https://blynk.cloud"]


def call(base: str, path: str, **params) -> tuple[int, str]:
    token = os.getenv("BLYNK_AUTH_TOKEN", "").strip()
    try:
        r = requests.get(f"{base}/external/api/{path}", params={"token": token, **params}, timeout=12)
        return r.status_code, r.text.strip()[:200]
    except requests.RequestException as exc:
        return -1, f"{type(exc).__name__}: {exc}"[:200]


def main() -> int:
    token = os.getenv("BLYNK_AUTH_TOKEN", "").strip()
    if not token:
        print("✗ BLYNK_AUTH_TOKEN đang trống trong .env")
        return 1
    configured = os.getenv("BLYNK_BASE_URL", "https://blynk.cloud").strip().rstrip("/")
    print(f"Token: {token[:4]}…{token[-3:]} (dài {len(token)} ký tự)  |  BLYNK_BASE_URL={configured}")

    print("\n[1] Kiểm tra token và vùng máy chủ (isHardwareConnected)")
    good = None
    for base in [configured] + [r for r in REGIONS if r != configured]:
        code, body = call(base, "isHardwareConnected")
        print(f"    {base:28s} -> {code} {body}")
        if code == 200:
            good = base
            break
    if not good:
        print("✗ Không server nào chấp nhận token. Kiểm tra lại Auth Token của DEVICE (không phải template)"
              " và kết nối Internet của Pi (ping -c3 8.8.8.8).")
        return 1
    if good != configured:
        print(f"! Token chỉ hợp lệ ở {good}. Sửa trong .env:  BLYNK_BASE_URL={good}")

    now = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    pins = {
        os.getenv("BLYNK_STATUS_PIN", "V0"): f"[{now}] TEST tu Raspberry Pi",
        os.getenv("BLYNK_CONFIDENCE_PIN", "V1"): "12.3",
        os.getenv("BLYNK_LOCATION_PIN", "V2"): "Test location",
        os.getenv("BLYNK_HEARTBEAT_PIN", "V3"): f"{now[11:]} | test | AI 0.0 fps | - C",
    }
    print("\n[2] Ghi thử các datastream (update)")
    ok = True
    for pin, value in pins.items():
        if not pin:
            continue
        code, body = call(good, "update", **{pin: value})
        mark = "✓" if code == 200 else "✗"
        ok &= code == 200
        print(f"    {mark} {pin} = {value!r:45s} -> {code} {body}")
    if not ok:
        print("  → Datastream báo lỗi chưa được tạo trong Template (Datastreams → Virtual Pin), hoặc sai kiểu dữ liệu:"
              " V0, V2, V3 = String; V1 = Double, min 0, max 100.")

    if "--event" in sys.argv:
        event = os.getenv("BLYNK_FALL_EVENT_CODE", "fall_detected").strip()
        print(f"\n[3] Gửi thử sự kiện '{event}' (logEvent)")
        code, body = call(good, "logEvent", code=event, description=f"TEST {now}")
        print(f"    {'✓' if code == 200 else '✗'} -> {code} {body}")
        if code != 200:
            print("  → Tạo event trong Template → Events & Notifications với Event Code đúng y hệt"
                  f" '{event}', bật Notifications.")
        else:
            print("  → Mở app Blynk xem Timeline/thông báo. Nếu không có push: kiểm tra Notifications của event"
                  " và giới hạn 'Event counter' / thời gian chờ giữa hai lần thông báo.")
    print("\nXong. Mở Blynk Console/App, kiểm tra các widget gắn với V0–V3 đã hiện giá trị mới chưa.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
