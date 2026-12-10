from __future__ import annotations

import json
import logging
import os
import re
import shutil
import smtplib
import ssl
import subprocess
import threading
import time
from datetime import datetime
from email.message import EmailMessage
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import cv2
import requests

from .config import ROOT_DIR


DATA_DIR = ROOT_DIR / "data"
EVIDENCE_DIR = DATA_DIR / "evidence"
DATA_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)
LOG_PATH = DATA_DIR / "runtime.log"
EVENT_PATH = DATA_DIR / "events.jsonl"

logger = logging.getLogger("fall_pi")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = RotatingFileHandler(LOG_PATH, maxBytes=3_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(threadName)s | %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler())

_lock = threading.Lock()
_event_lock = threading.Lock()
_status: dict[str, Any] = {
    "last_fall_at": None,
    "image": {"state": "not_run", "detail": None},
    "telegram": {"state": "not_run", "detail": None},
    "email": {"state": "not_run", "detail": None},
    "blynk": {"state": "not_run", "detail": None},
}


def _safe_detail(detail: object) -> str:
    """Remove configured secrets before a status is logged or sent to the UI."""
    cleaned = str(detail)
    secret_names = (
        "VIEWER_TOKEN", "GOOGLE_GEOLOCATION_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
        "EMAIL_APP_PASSWORD", "BLYNK_AUTH_TOKEN",
    )
    for name in secret_names:
        secret = os.getenv(name, "").strip()
        if not secret:
            continue
        for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
            cleaned = cleaned.replace(variant, "[REDACTED]")
    return re.sub(r"(?i)(token=)[^&\s]+", r"\1[REDACTED]", cleaned)[:500]


def _set(service: str, state: str, detail: str) -> None:
    with _lock:
        _status[service] = {
            "state": state,
            "detail": _safe_detail(detail),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }


def status() -> dict[str, Any]:
    with _lock:
        return json.loads(json.dumps(_status))


_ip_cache: dict[str, Any] = {"at": 0.0, "value": None, "tried": False}
_ip_lock = threading.Lock()
IP_CACHE_SECONDS = 6 * 3600


def _env_true(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _lookup_ip_location() -> dict[str, Any] | None:
    """Approximate location of the Pi's public Internet IP (city level, from the ISP)."""
    providers = (
        ("https://ipinfo.io/json", lambda d: (d.get("loc", ",").split(",") + [None])[:2],
         lambda d: (d.get("city"), d.get("region"), d.get("country"))),
        ("https://ipwho.is/", lambda d: (d.get("latitude"), d.get("longitude")),
         lambda d: (d.get("city"), d.get("region"), d.get("country"))),
        ("https://ipapi.co/json/", lambda d: (d.get("latitude"), d.get("longitude")),
         lambda d: (d.get("city"), d.get("region"), d.get("country_name"))),
    )
    for url, coords, place in providers:
        try:
            response = requests.get(url, timeout=6, headers={"User-Agent": "fall-detection-pi"})
            response.raise_for_status()
            data = response.json()
            lat, lon = coords(data)
            latitude, longitude = float(lat), float(lon)
            name = ", ".join(str(part) for part in place(data) if part)
            return {"lat": latitude, "lon": longitude, "place": name or "unknown", "source": url.split("/")[2]}
        except Exception as exc:  # try the next provider
            logger.warning("IP location via %s failed: %s", url.split("/")[2], type(exc).__name__)
    return None


def scan_wifi_access_points() -> list[dict[str, Any]]:
    """Nearby Wi-Fi BSSIDs seen by the Pi (NetworkManager). Locally administered MACs are dropped."""
    if not shutil.which("nmcli"):
        return []
    out = ""
    for rescan in ("auto", "no"):  # a rescan may be refused by polkit for the service user
        try:
            out = subprocess.run(
                ["nmcli", "-t", "-f", "BSSID,SIGNAL,FREQ", "dev", "wifi", "list", "--rescan", rescan],
                capture_output=True, text=True, timeout=20,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        if out.strip():
            break
    aps: dict[str, dict[str, Any]] = {}
    for line in out.splitlines():
        line = line.replace("\\:", "\x00")      # nmcli escapes ':' inside the BSSID
        parts = line.split(":")
        if len(parts) < 3:
            continue
        bssid = parts[0].replace("\x00", ":").lower()
        if not re.fullmatch(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", bssid) or int(bssid[:2], 16) & 0x02:
            continue
        try:
            signal = int(parts[1])
            freq = int(re.sub(r"\D", "", parts[2]) or 0)
        except ValueError:
            continue
        ap = {"macAddress": bssid, "signalStrength": int(signal / 2 - 100)}
        if freq:
            ap["frequency"] = freq
        aps[bssid] = ap
    return sorted(aps.values(), key=lambda ap: ap["signalStrength"], reverse=True)[:20]


def _wifi_geolocate(aps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Wi-Fi positioning: Google Geolocation API if a key is set, otherwise beaconDB (no key)."""
    if len(aps) < 2:
        return None
    body = {"considerIp": False, "wifiAccessPoints": aps}
    google_key = os.getenv("GOOGLE_GEOLOCATION_API_KEY", "").strip()
    services = []
    if google_key:
        services.append(("Google", f"https://www.googleapis.com/geolocation/v1/geolocate?key={google_key}"))
    services.append(("beaconDB", os.getenv("WIFI_GEOLOCATE_URL", "https://api.beacondb.net/v1/geolocate")))
    for name, url in services:
        try:
            response = requests.post(url, json={**body, "fallbacks": {"ipf": False, "lacf": False}},
                                     timeout=10, headers={"User-Agent": "fall-detection-pi"})
            if response.status_code == 404:
                logger.warning("Wi-Fi location via %s: access points not in database", name)
                continue
            response.raise_for_status()
            data = response.json()
            loc = data["location"]
            return {"lat": float(loc["lat"]), "lon": float(loc["lng"]),
                    "accuracy": float(data.get("accuracy", 0)), "source": name}
        except Exception as exc:
            logger.warning("Wi-Fi location via %s failed: %s", name, _safe_detail(type(exc).__name__))
    return None


def _reverse_geocode(lat: float, lon: float) -> str | None:
    """Street-level address from OpenStreetMap Nominatim (called at most once per refresh)."""
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"format": "jsonv2", "lat": lat, "lon": lon, "zoom": 18, "accept-language": "vi"},
            headers={"User-Agent": "fall-detection-pi (graduation thesis)"}, timeout=10,
        )
        response.raise_for_status()
        return response.json().get("display_name")
    except Exception as exc:
        logger.warning("Reverse geocoding failed: %s", type(exc).__name__)
        return None


def wifi_location() -> dict[str, Any] | None:
    aps = scan_wifi_access_points()
    found = _wifi_geolocate(aps)
    if not found:
        logger.info("Wi-Fi positioning unavailable (%d access points seen)", len(aps))
        return None
    address = _reverse_geocode(found["lat"], found["lon"])
    found["place"] = address or f"{found['lat']:.5f}, {found['lon']:.5f}"
    found["kind"] = "wifi"
    return found


_refreshing = threading.Event()


def ip_location(force: bool = False, block: bool = True) -> dict[str, Any] | None:
    """Automatic location, cached 6 h: Wi-Fi positioning first, then public-IP lookup.
    With block=False (alert path) a stale cache is returned at once and refreshed in background."""
    use_wifi = _env_true("LOCATION_FROM_WIFI", "true")
    use_ip = _env_true("LOCATION_FROM_IP", "true")
    if not use_wifi and not use_ip:
        return None
    with _ip_lock:
        fresh = time.monotonic() - _ip_cache["at"] < IP_CACHE_SECONDS
        cached = _ip_cache["value"]
        attempted = bool(_ip_cache.get("tried"))
        if cached is not None and fresh and not force:
            return cached
    if not block and attempted:  # never wait on the network while an alert is being sent
        if not _refreshing.is_set():
            _refreshing.set()
            def _bg() -> None:
                try:
                    ip_location(force=True)
                finally:
                    _refreshing.clear()
            threading.Thread(target=_bg, name="location-refresh", daemon=True).start()
        return cached
    value = wifi_location() if use_wifi else None
    if value is None and use_ip:
        value = _lookup_ip_location()
        if value is not None:
            value["kind"] = "ip"
    with _ip_lock:
        if value is not None or _ip_cache["value"] is None:
            _ip_cache.update(at=time.monotonic(), value=value)
        _ip_cache["tried"] = True
        return _ip_cache["value"]


def warm_location() -> None:
    """Called once at start-up in a background thread."""
    value = ip_location(force=True)
    if value:
        logger.info("Auto location (%s via %s): %s (%.5f, %.5f)", value.get("kind"), value["source"],
                    value["place"], value["lat"], value["lon"])


def _location() -> tuple[str, str | None]:
    """Fixed coordinates in .env take priority; otherwise the approximate location of the public IP.
    LOCATION_LABEL (e.g. room / street address) is always prepended when set."""
    label = os.getenv("LOCATION_LABEL", "").strip()
    lat, lon = os.getenv("LOCATION_LAT", "").strip(), os.getenv("LOCATION_LON", "").strip()
    text, maps_url = None, None
    if lat and lon:
        try:
            latitude, longitude = float(lat), float(lon)
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError("coordinates out of range")
            text = f"{latitude:.6f}, {longitude:.6f}"
            maps_url = f"https://maps.google.com/?q={latitude},{longitude}"
        except ValueError:
            logger.error("Invalid LOCATION_LAT/LOCATION_LON; trying IP location")
    if text is None:
        found = ip_location(block=False)
        if found:
            if found.get("kind") == "wifi":
                radius = f", ±{found['accuracy']:.0f} m" if found.get("accuracy") else ""
                text = f"{found['place']} (Wi-Fi positioning{radius})"
            else:
                text = f"{found['place']} (approx. from Internet IP, {found['lat']:.4f}, {found['lon']:.4f})"
            maps_url = f"https://maps.google.com/?q={found['lat']:.6f},{found['lon']:.6f}"
    if text is None:
        text = "Location not configured on Raspberry Pi"
    return (f"{label} - {text}" if label else text), maps_url


def _telegram(message: str, image_path: Path) -> str:
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return "not configured"
    with image_path.open("rb") as image:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            data={"chat_id": chat_id, "caption": message},
            files={"photo": image}, timeout=15,
        )
    if response.status_code >= 400:
        try:
            reason = response.json().get("description", response.text)
        except ValueError:
            reason = response.text
        raise RuntimeError(f"Telegram HTTP {response.status_code}: {str(reason)[:200]}")
    return f"HTTP {response.status_code}"


def _email(message: str, image_path: Path) -> str:
    sender = os.getenv("EMAIL_SENDER", "")
    password = os.getenv("EMAIL_APP_PASSWORD", "")
    receiver = os.getenv("EMAIL_RECEIVER", "")
    if not sender or not password or not receiver:
        return "not configured"
    mail = EmailMessage()
    mail["Subject"], mail["From"], mail["To"] = "[URGENT] Fall detected", sender, receiver
    mail.set_content(message)
    mail.add_attachment(image_path.read_bytes(), maintype="image", subtype="jpeg", filename=image_path.name)
    with smtplib.SMTP(os.getenv("SMTP_HOST", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", "587")), timeout=20) as smtp:
        smtp.starttls(context=ssl.create_default_context())
        smtp.login(sender, password)
        smtp.send_message(mail)
    return "delivered"


def blynk_base() -> str:
    return os.getenv("BLYNK_BASE_URL", "https://blynk.cloud").strip().rstrip("/")


def blynk_request(path: str, params: dict[str, Any], base: str | None = None, timeout: float = 12) -> str:
    """Call the Blynk device HTTPS API and raise with Blynk's own error message on failure."""
    token = os.getenv("BLYNK_AUTH_TOKEN", "").strip()
    response = requests.get(f"{base or blynk_base()}/external/api/{path}", params={"token": token, **params}, timeout=timeout)
    if response.status_code >= 400:
        message = response.text.strip()
        try:
            message = response.json().get("error", {}).get("message", message)
        except ValueError:
            pass
        raise RuntimeError(f"Blynk {path} HTTP {response.status_code}: {message[:200]}")
    return response.text.strip()


def _blynk(confidence: float, location_text: str, maps_url: str | None) -> str:
    if not os.getenv("BLYNK_AUTH_TOKEN", "").strip():
        return "not configured"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    values = {
        os.getenv("BLYNK_STATUS_PIN", "V0"): f"[{timestamp}] FALL DETECTED",
        os.getenv("BLYNK_CONFIDENCE_PIN", "V1"): f"{confidence * 100:.1f}",
        os.getenv("BLYNK_LOCATION_PIN", "V2"): maps_url or location_text,
    }
    for pin, value in values.items():
        if pin:
            blynk_request("update", {pin: value})
    code = os.getenv("BLYNK_FALL_EVENT_CODE", "fall_detected").strip()
    if code:
        blynk_request("logEvent", {
            "code": code,
            "description": f"Fall {confidence * 100:.1f}%. {maps_url or location_text}"[:300],
        })
    return "V0/V1/V2 and event delivered"


def publish_online(attempts: int = 6, delay: float = 10.0) -> None:
    """Write PI ONLINE to the status pin; retries because Wi-Fi may come up after the service."""
    if not os.getenv("BLYNK_AUTH_TOKEN", "").strip():
        _set("blynk", "skipped", "not configured")
        return
    pin = os.getenv("BLYNK_STATUS_PIN", "V0")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            blynk_request("update", {pin: f"[{datetime.now():%Y-%m-%d %H:%M:%S}] PI ONLINE"})
            _set("blynk", "success", f"online status sent to {pin}")
            return
        except Exception as exc:  # network not ready yet, wrong region, missing datastream...
            last_error = exc
            if attempt + 1 < attempts:
                threading.Event().wait(delay)
    raise last_error  # type: ignore[misc]


def publish_heartbeat(text: str) -> None:
    """Periodic status line so the Blynk app shows that monitoring is alive."""
    pin = os.getenv("BLYNK_HEARTBEAT_PIN", "V3").strip()
    if not pin or not os.getenv("BLYNK_AUTH_TOKEN", "").strip():
        return
    blynk_request("update", {pin: text})


def _deliver(frame, confidence: float, diagnostics: dict[str, Any]) -> None:
    now = datetime.now()
    image_path = EVIDENCE_DIR / f"fall_{now:%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(image_path), frame):
        _set("image", "failed", str(image_path))
        return
    _set("image", "success", str(image_path))
    max_evidence = max(10, int(os.getenv("MAX_EVIDENCE_FILES", "200")))
    evidence_files = sorted(
        EVIDENCE_DIR.glob("fall_*.jpg"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for expired in evidence_files[max_evidence:]:
        try:
            expired.unlink()
        except OSError:
            logger.exception("Could not prune old evidence: %s", expired)
    location_text, maps_url = _location()
    message = (
        f"FALL DETECTED\nTime: {now:%Y-%m-%d %H:%M:%S}\n"
        f"Confidence: {confidence * 100:.1f}%\nLocation: {location_text}"
    )
    if maps_url:
        message += f"\nMap: {maps_url}"
    record = {
        "time": now.isoformat(timespec="seconds"), "confidence": confidence,
        "location": location_text, "map": maps_url, "image": str(image_path), **diagnostics,
    }
    with _event_lock:
        max_log_bytes = max(100_000, int(os.getenv("EVENT_LOG_MAX_BYTES", "5000000")))
        if EVENT_PATH.exists() and EVENT_PATH.stat().st_size >= max_log_bytes:
            archived = EVENT_PATH.with_suffix(".jsonl.1")
            archived.unlink(missing_ok=True)
            EVENT_PATH.replace(archived)
        with EVENT_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.warning("FALL confidence=%.4f image=%s", confidence, image_path)
    # Các kênh gửi SONG SONG: kênh chậm (SMTP) không làm trễ Telegram/Blynk.
    def _send(name: str, call) -> None:
        started = time.monotonic()
        try:
            detail = call()
            took = time.monotonic() - started
            state = "skipped" if detail == "not configured" else "success"
            _set(name, state, detail if state == "skipped" else f"{detail} · {took:.1f} s")
            if state == "success":
                logger.info("%s alert sent in %.2f s", name, took)
        except Exception as exc:
            safe_error = _safe_detail(f"{type(exc).__name__}: {exc}")
            _set(name, "failed", safe_error)
            logger.error("%s alert failed: %s", name, safe_error)

    workers = [
        threading.Thread(target=_send, args=(name, call), name=f"alert-{name}", daemon=True)
        for name, call in {
            "telegram": lambda: _telegram(message, image_path),
            "email": lambda: _email(message, image_path),
            "blynk": lambda: _blynk(confidence, location_text, maps_url),
        }.items()
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)


def dispatch(frame, confidence: float, diagnostics: dict[str, Any]) -> None:
    with _lock:
        _status["last_fall_at"] = datetime.now().isoformat(timespec="seconds")
    threading.Thread(
        target=_deliver, args=(frame.copy(), confidence, diagnostics),
        name="fall-alert", daemon=True,
    ).start()
