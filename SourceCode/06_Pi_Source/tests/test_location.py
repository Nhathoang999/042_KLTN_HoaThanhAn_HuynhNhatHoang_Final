from app import alerts


class R:
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def json(self): return self.data


def _reset():
    alerts._ip_cache.update(at=0.0, value=None, tried=False)


def test_fixed_coordinates_take_priority(monkeypatch):
    _reset()
    monkeypatch.setenv("LOCATION_LAT", "10.8")
    monkeypatch.setenv("LOCATION_LON", "106.6")
    monkeypatch.setenv("LOCATION_LABEL", "Phong ngu")
    monkeypatch.setattr(alerts.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no lookup")))
    text, url = alerts._location()
    assert text.startswith("Phong ngu - 10.800000") and url.endswith("q=10.8,106.6")


def test_ip_location_used_when_no_coordinates(monkeypatch):
    _reset()
    for name in ("LOCATION_LAT", "LOCATION_LON", "LOCATION_LABEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCATION_FROM_IP", "true")
    monkeypatch.setenv("LOCATION_FROM_WIFI", "false")
    monkeypatch.setattr(alerts.requests, "get", lambda *a, **k: R({"city": "Thu Duc", "region": "Ho Chi Minh", "country": "VN", "loc": "10.85,106.75"}))
    text, url = alerts._location()
    assert "Thu Duc, Ho Chi Minh, VN" in text and "approx" in text
    assert url == "https://maps.google.com/?q=10.850000,106.750000"


def test_ip_location_falls_back_to_next_provider(monkeypatch):
    _reset()
    calls = []

    def fake(url, **k):
        calls.append(url)
        if "ipinfo" in url:
            raise alerts.requests.ConnectionError("down")
        return R({"city": "Go Vap", "region": "HCM", "country": "Vietnam", "latitude": 10.84, "longitude": 106.66})

    monkeypatch.setattr(alerts.requests, "get", fake)
    found = alerts.ip_location(force=True)
    assert found["place"] == "Go Vap, HCM, Vietnam" and len(calls) == 2


def test_ip_lookup_can_be_disabled(monkeypatch):
    _reset()
    for name in ("LOCATION_LAT", "LOCATION_LON", "LOCATION_LABEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCATION_FROM_IP", "false")
    monkeypatch.setenv("LOCATION_FROM_WIFI", "false")
    assert alerts._location() == ("Location not configured on Raspberry Pi", None)


def test_alert_path_does_not_wait_for_stale_location(monkeypatch):
    import time as _t
    for name in ("LOCATION_LAT", "LOCATION_LON", "LOCATION_LABEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCATION_FROM_WIFI", "false")
    monkeypatch.setenv("LOCATION_FROM_IP", "true")
    stale = {"lat": 1.0, "lon": 2.0, "place": "Cached", "source": "x", "kind": "ip"}
    alerts._ip_cache.update(at=_t.monotonic() - 10 * 3600, value=stale, tried=True)
    calls = []
    monkeypatch.setattr(alerts, "_lookup_ip_location", lambda: (_t.sleep(0.5), calls.append(1))[1] or None)
    started = _t.monotonic()
    text, _ = alerts._location()
    assert _t.monotonic() - started < 0.2 and text.startswith("Cached")
