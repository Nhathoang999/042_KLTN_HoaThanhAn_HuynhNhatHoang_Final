"""Gửi thử 1 tin Telegram kèm ảnh:  .venv/bin/python telegram_test.py
In ra nguyên văn lỗi của Telegram (sai token, chưa nhắn /start cho bot, sai chat id...)."""
import os
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
if not token or not chat_id:
    raise SystemExit("✗ TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID đang trống trong .env")

me = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=10).json()
print("[1] getMe:", "✓ bot @" + me["result"]["username"] if me.get("ok") else f"✗ {me.get('description')} (sai token)")
updates = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10).json()
chats = {str(u.get("message", {}).get("chat", {}).get("id")) for u in updates.get("result", []) if "message" in u}
print("[2] chat id thấy trong tin nhắn gần đây gửi tới bot:", ", ".join(sorted(chats)) or "(chưa có - hãy nhắn /start cho bot)")

image = np.full((240, 320, 3), 40, np.uint8)
cv2.putText(image, "TEST", (110, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
ok, jpg = cv2.imencode(".jpg", image)
r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                  data={"chat_id": chat_id, "caption": "TEST tu Raspberry Pi - fall detection"},
                  files={"photo": ("test.jpg", jpg.tobytes(), "image/jpeg")}, timeout=15)
data = r.json()
print("[3] sendPhoto:", "✓ đã gửi, kiểm tra Telegram" if data.get("ok") else f"✗ {data.get('description')}")
