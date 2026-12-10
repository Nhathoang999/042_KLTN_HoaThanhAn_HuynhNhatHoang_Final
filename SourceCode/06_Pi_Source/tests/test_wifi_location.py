from unittest import mock

from app import alerts

NMCLI = (
    "3C\\:37\\:86\\:5D\\:75\\:D4:80:2437 MHz\n"
    "30\\:86\\:2D\\:C4\\:29\\:D0:40:5180 MHz\n"
    "02\\:00\\:00\\:00\\:00\\:01:90:2412 MHz\n"      # locally administered -> dropped
)


class R:
    def __init__(self, status, data):
        self.status_code, self.data = status, data
    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)
    def json(self):
        return self.data


def _scan():
    with mock.patch.object(alerts.shutil, "which", return_value="/usr/bin/nmcli"), \
         mock.patch.object(alerts.subprocess, "run", return_value=mock.Mock(stdout=NMCLI)):
        return alerts.scan_wifi_access_points()


def test_nmcli_parsing_filters_local_macs():
    aps = _scan()
    assert [a["macAddress"] for a in aps] == ["3c:37:86:5d:75:d4", "30:86:2d:c4:29:d0"]
    assert aps[0]["signalStrength"] == -60 and aps[1]["frequency"] == 5180


def test_wifi_location_with_reverse_geocode(monkeypatch):
    alerts._ip_cache.update(at=0.0, value=None, tried=False)
    for name in ("LOCATION_LAT", "LOCATION_LON", "LOCATION_LABEL", "GOOGLE_GEOLOCATION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(alerts, "scan_wifi_access_points", lambda: _scan_result)
    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: R(200, {"location": {"lat": 10.82, "lng": 106.69}, "accuracy": 35}))
    monkeypatch.setattr(alerts.requests, "get", lambda *a, **k: R(200, {"display_name": "12 Nguyễn Văn Bảo, Gò Vấp, TP HCM"}))
    text, url = alerts._location()
    assert text.startswith("12 Nguyễn Văn Bảo") and "Wi-Fi positioning, ±35 m" in text
    assert url == "https://maps.google.com/?q=10.820000,106.690000"


def test_falls_back_to_ip_when_wifi_unknown(monkeypatch):
    alerts._ip_cache.update(at=0.0, value=None, tried=False)
    for name in ("LOCATION_LAT", "LOCATION_LON", "LOCATION_LABEL", "GOOGLE_GEOLOCATION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(alerts, "scan_wifi_access_points", lambda: _scan_result)
    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: R(404, {}))
    monkeypatch.setattr(alerts.requests, "get", lambda *a, **k: R(200, {"city": "Go Vap", "region": "HCM", "country": "VN", "loc": "10.8,106.6"}))
    text, _ = alerts._location()
    assert "approx. from Internet IP" in text


_scan_result = [{"macAddress": "3c:37:86:5d:75:d4", "signalStrength": -60}, {"macAddress": "30:86:2d:c4:29:d0", "signalStrength": -80}]
