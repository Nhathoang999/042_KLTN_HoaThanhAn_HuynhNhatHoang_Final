from __future__ import annotations

import logging
import threading
import time

from .config import settings

logger = logging.getLogger("fall_pi")
_buzzer = None


def setup() -> None:
    global _buzzer
    if not settings.enable_gpio_buzzer:
        return
    try:
        from gpiozero import Buzzer
        _buzzer = Buzzer(settings.buzzer_pin)
        logger.info("GPIO buzzer enabled on BCM %s", settings.buzzer_pin)
    except Exception:
        logger.exception("GPIO buzzer setup failed; continuing without buzzer")


def alarm(seconds: float = 2.0) -> None:
    def run() -> None:
        if _buzzer is None:
            return
        _buzzer.on()
        time.sleep(seconds)
        _buzzer.off()
    threading.Thread(target=run, name="gpio-alarm", daemon=True).start()


def cleanup() -> None:
    if _buzzer is not None:
        _buzzer.off()
        _buzzer.close()
