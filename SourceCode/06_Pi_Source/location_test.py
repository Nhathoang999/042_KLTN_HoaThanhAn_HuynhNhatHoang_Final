"""Kiểm tra vị trí tự động trên Pi:  .venv/bin/python location_test.py
In ra các Wi-Fi Pi nhìn thấy, kết quả định vị theo Wi-Fi, theo IP, và dòng vị trí sẽ gửi trong cảnh báo."""
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
from app import alerts  # noqa: E402  (after .env is loaded)

aps = alerts.scan_wifi_access_points()
print(f"[1] Wi-Fi nhìn thấy: {len(aps)} điểm truy cập (cần >= 2)")
for ap in aps[:8]:
    print(f"    {ap['macAddress']}  {ap['signalStrength']} dBm  {ap.get('frequency', '')} MHz")
found = alerts._wifi_geolocate(aps)
reason = "Pi thấy dưới 2 Wi-Fi (kiểm tra: nmcli dev wifi list)" if len(aps) < 2 else "các Wi-Fi xung quanh chưa có trong cơ sở dữ liệu"
print(f"[2] Định vị theo Wi-Fi: {found or 'không có kết quả - ' + reason}")
if found:
    print(f"    Địa chỉ: {alerts._reverse_geocode(found['lat'], found['lon'])}")
print(f"[3] Theo IP: {alerts._lookup_ip_location()}")
alerts._ip_cache.update(at=0.0, value=None)
text, url = alerts._location()
print(f"[4] Cảnh báo sẽ ghi:\n    Location: {text}\n    Map: {url}")
