"""Outbound fall alerts: local evidence, Telegram, email, and Blynk.

All services are optional and configured from ``07_Desktop_Source/.env``.  A delivery
failure never interrupts realtime inference or the dashboard stream.
"""
from __future__ import annotations

import asyncio
import logging
import os
import smtplib
import ssl
import threading
from datetime import datetime
from email.message import EmailMessage
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import cv2
import requests
from dotenv import load_dotenv

from backend.location_service import location_service


BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
ALERTS_DIR = BASE_DIR / "alerts"
ALERTS_DIR.mkdir(exist_ok=True)
load_dotenv(ROOT_DIR / ".env")
logger = logging.getLogger("alert_service")
logger.setLevel(logging.INFO)
logger.propagate = True
LOG_PATH = BASE_DIR / "runtime_alerts.log"
if not any(
    isinstance(handler, RotatingFileHandler)
    and Path(getattr(handler, "baseFilename", "")) == LOG_PATH
    for handler in logger.handlers
):
    file_handler = RotatingFileHandler(
        LOG_PATH, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(threadName)s | %(message)s")
    )
    logger.addHandler(file_handler)

_status_lock = threading.Lock()
_delivery_status = {
    "last_fall_at": None,
    "image": {"state": "not_run", "detail": None, "updated_at": None},
    "telegram": {"state": "not_run", "detail": None, "updated_at": None},
    "email": {"state": "not_run", "detail": None, "updated_at": None},
    "blynk": {"state": "not_run", "detail": None, "updated_at": None},
}


def _set_status(service: str, state: str, detail: str) -> None:
    with _status_lock:
        _delivery_status[service] = {
            "state": state,
            "detail": detail[:500],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }


def get_alert_status() -> dict:
    """Return a token-free snapshot suitable for the diagnostics API."""
    with _status_lock:
        return {
            "log_file": str(LOG_PATH),
            **{key: dict(value) if isinstance(value, dict) else value for key, value in _delivery_status.items()},
        }


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def save_fall_frame(frame) -> Path:
    path = ALERTS_DIR / f"fall_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Could not save alert frame to {path}")
    return path


def resolve_location() -> tuple[str, Optional[str]]:
    """Return a privacy-aware human-readable location and optional Maps link.

    Windows Location is preferred.  IP/Wi-Fi-provider lookup is optional since
    it discloses the public IP address to the selected provider and is only an
    approximate location.
    """
    try:
        coordinates = asyncio.run(location_service.get_current_location())
        if coordinates:
            latitude, longitude = coordinates
            maps_url = location_service.get_google_maps_link(latitude, longitude)
            return f"Windows location: {latitude:.6f}, {longitude:.6f}", maps_url
    except Exception:
        logger.exception("Windows location lookup failed")

    if not _enabled("LOCATION_IP_FALLBACK"):
        return "Location unavailable (enable Windows Location or IP fallback).", None

    try:
        response = requests.get("https://ipwho.is/", timeout=8)
        response.raise_for_status()
        data = response.json()
        if data.get("success") is False:
            raise RuntimeError(data.get("message", "IP location provider failed"))
        latitude, longitude = float(data["latitude"]), float(data["longitude"])
        place = ", ".join(filter(None, [data.get("city"), data.get("region"), data.get("country")] ))
        return f"Approximate IP/Wi-Fi area: {place} ({latitude:.6f}, {longitude:.6f})", f"https://maps.google.com/?q={latitude},{longitude}"
    except Exception:
        logger.exception("IP location fallback failed")
        return "Location unavailable.", None


def send_telegram_alert(message: str, image_path: Path) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        logger.info("Telegram is not configured; alert recorded locally.")
        return
    with image_path.open("rb") as image:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            data={"chat_id": chat_id, "caption": message},
            files={"photo": image},
            timeout=15,
        )
    response.raise_for_status()
    logger.info("Telegram alert delivered (HTTP %s)", response.status_code)


def send_email_alert(message: str, image_path: Path) -> None:
    sender = os.getenv("EMAIL_SENDER", "")
    password = os.getenv("EMAIL_APP_PASSWORD", "")
    receiver = os.getenv("EMAIL_RECEIVER", "")
    if not sender or not password or not receiver:
        logger.info("Email is not configured; skipping email alert.")
        return

    email = EmailMessage()
    email["Subject"] = "[URGENT] Fall detected"
    email["From"] = sender
    email["To"] = receiver
    email.set_content(message)
    email.add_attachment(image_path.read_bytes(), maintype="image", subtype="jpeg", filename=image_path.name)

    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "587"))
    context = ssl.create_default_context()
    with smtplib.SMTP(host, port, timeout=20) as smtp:
        smtp.starttls(context=context)
        smtp.login(sender, password)
        smtp.send_message(email)
    logger.info("Email alert delivered")


def send_blynk_alert(confidence: float, location_text: str, maps_url: Optional[str]) -> None:
    token = os.getenv("BLYNK_AUTH_TOKEN", "")
    if not token:
        logger.info("Blynk is not configured; skipping Blynk alert.")
        return

    base_url = os.getenv("BLYNK_BASE_URL", "https://blynk.cloud").rstrip("/")
    event_code = os.getenv("BLYNK_FALL_EVENT_CODE", "fall_detected")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    values = {
        os.getenv("BLYNK_STATUS_PIN", "V0"): f"[{timestamp}] FALL DETECTED\n",
        os.getenv("BLYNK_CONFIDENCE_PIN", "V1"): f"{confidence * 100:.1f}",
        os.getenv("BLYNK_LOCATION_PIN", "V2"): maps_url or location_text,
    }
    failures = []
    for pin, value in values.items():
        try:
            response = requests.get(
                f"{base_url}/external/api/update", params={"token": token, pin: value}, timeout=12
            )
            if not response.ok:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:250]}")
            logger.info("Blynk datastream %s: delivered (HTTP %s)", pin, response.status_code)
        except Exception as exc:
            failures.append(pin)
            logger.error("Blynk datastream %s failed: %s", pin, type(exc).__name__ if not isinstance(exc, RuntimeError) else str(exc))
    description = f"Fall detected ({confidence * 100:.1f}%). {location_text}"
    if maps_url:
        description = f"{description} {maps_url}"
    try:
        response = requests.get(
            f"{base_url}/external/api/logEvent",
            params={"token": token, "code": event_code, "description": description[:300]}, timeout=12
        )
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:250]}")
        logger.info("Blynk event %s: delivered (HTTP %s)", event_code, response.status_code)
    except Exception as exc:
        failures.append("event")
        logger.error("Blynk event %s failed: %s", event_code, type(exc).__name__ if not isinstance(exc, RuntimeError) else str(exc))
    if failures:
        raise RuntimeError("Blynk failed: " + ", ".join(failures))


def send_blynk_online_status() -> None:
    """Write a visible heartbeat to V0 so Blynk can be checked without a fall."""
    token = os.getenv("BLYNK_AUTH_TOKEN", "")
    if not token:
        raise RuntimeError("BLYNK_AUTH_TOKEN is not configured")
    base_url = os.getenv("BLYNK_BASE_URL", "https://blynk.cloud").rstrip("/")
    pin = os.getenv("BLYNK_STATUS_PIN", "V0")
    value = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] SYSTEM ONLINE\n"
    try:
        response = requests.get(
            f"{base_url}/external/api/update", params={"token": token, pin: value}, timeout=12
        )
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:250]}")
        _set_status("blynk", "success", f"Online status delivered to {pin}")
        logger.info("Blynk online status delivered to %s (HTTP %s)", pin, response.status_code)
    except Exception as exc:
        _set_status("blynk", "failed", f"{type(exc).__name__}: {exc}")
        logger.exception("Blynk online status failed")
        raise


def _handle_fall_process(frame, confidence: float) -> None:
    try:
        with _status_lock:
            _delivery_status["last_fall_at"] = datetime.now().isoformat(timespec="seconds")
        image_path = save_fall_frame(frame)
        _set_status("image", "success", str(image_path))
        location_text, maps_url = resolve_location()
        message = (
            "FALL DETECTED\n"
            f"Time: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
            f"Confidence: {confidence * 100:.1f}%\n"
            f"Location: {location_text}"
        )
        if maps_url:
            message = f"{message}\nMap: {maps_url}"
        logger.warning("%s | image=%s", message.replace("\n", " | "), image_path)
        for delivery in (send_telegram_alert, send_email_alert):
            service = "telegram" if delivery is send_telegram_alert else "email"
            try:
                delivery(message, image_path)
                _set_status(service, "success", "Delivered or intentionally skipped; see log")
            except Exception as exc:
                _set_status(service, "failed", f"{type(exc).__name__}: {exc}")
                logger.exception("Alert delivery failed: %s", delivery.__name__)
        try:
            send_blynk_alert(confidence, location_text, maps_url)
            _set_status("blynk", "success", "V0/V1/V2 and event delivered")
        except Exception as exc:
            _set_status("blynk", "failed", f"{type(exc).__name__}: {exc}")
            logger.exception("Blynk alert delivery failed")
    except Exception as exc:
        _set_status("image", "failed", f"{type(exc).__name__}: {exc}")
        logger.exception("Fall alert processing failed; realtime inference continues.")


def handle_fall_event(frame, confidence: float) -> None:
    threading.Thread(target=_handle_fall_process, args=(frame, confidence), daemon=True).start()
