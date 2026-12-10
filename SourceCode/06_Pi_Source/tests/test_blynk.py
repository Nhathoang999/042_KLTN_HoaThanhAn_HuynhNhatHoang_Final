import pytest

from app import alerts


class FakeResponse:
    def __init__(self, status, text):
        self.status_code, self.text = status, text

    def json(self):
        import json
        return json.loads(self.text)


def test_blynk_error_message_is_surfaced(monkeypatch):
    monkeypatch.setenv("BLYNK_AUTH_TOKEN", "abc")
    monkeypatch.setattr(alerts.requests, "get", lambda *a, **k: FakeResponse(400, '{"error":{"message":"Invalid token."}}'))
    with pytest.raises(RuntimeError, match="Invalid token"):
        alerts.blynk_request("update", {"V0": "x"})


def test_blynk_alert_updates_pins_and_event(monkeypatch):
    calls = []
    monkeypatch.setenv("BLYNK_AUTH_TOKEN", "abc")
    monkeypatch.setenv("BLYNK_BASE_URL", "https://sgp1.blynk.cloud")

    def fake_get(url, params, timeout):
        calls.append((url.rsplit("/", 1)[-1], params))
        return FakeResponse(200, "")

    monkeypatch.setattr(alerts.requests, "get", fake_get)
    assert alerts._blynk(0.91, "loc", None) == "V0/V1/V2 and event delivered"
    assert [c[0] for c in calls] == ["update", "update", "update", "logEvent"]
    assert calls[1][1]["V1"] == "91.0"
