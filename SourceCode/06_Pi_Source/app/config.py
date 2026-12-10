from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


def _int(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def _float(name: str, default: float, minimum: float, maximum: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def _optional_float(name: str, minimum: float, maximum: float) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    value = float(raw)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
        raise ValueError(f"{name} must be true/false")
    return value in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("SERVER_HOST", "0.0.0.0")
    port: int = _int("SERVER_PORT", 8002, 1, 65535)
    viewer_token: str = os.getenv("VIEWER_TOKEN", "").strip()
    camera_index: int = _int("CAMERA_INDEX", 0, 0, 16)
    camera_width: int = _int("CAMERA_WIDTH", 640, 320, 1920)
    camera_height: int = _int("CAMERA_HEIGHT", 480, 240, 1080)
    camera_fps: int = _int("CAMERA_FPS", 25, 5, 60)
    camera_fourcc: str = os.getenv("CAMERA_FOURCC", "MJPG").strip().upper()
    camera_autofocus: bool = _bool("CAMERA_AUTOFOCUS", True)
    temporal_denoise: float = _float("CAMERA_TEMPORAL_DENOISE", 0.12, 0.0, 0.35)
    jpeg_quality: int = _int("JPEG_QUALITY", 78, 35, 95)
    web_fps: int = _int("WEB_FPS", 12, 1, 30)
    pose_model_variant: str = os.getenv("POSE_MODEL_VARIANT", "lite").strip().lower()
    pose_input_width: int = _int("POSE_INPUT_WIDTH", 320, 192, 640)
    pose_input_height: int = _int("POSE_INPUT_HEIGHT", 240, 192, 480)
    model_target_fps: int = _int("MODEL_TARGET_FPS", 18, 5, 30)
    model_threads: int = _int("MODEL_THREADS", 4, 1, 8)
    # Thuật toán 2.2. Để trống FALL_CONFIDENCE_THRESHOLD -> dùng tau của mô hình (0,784).
    fall_threshold: float | None = _optional_float("FALL_CONFIDENCE_THRESHOLD", 0.01, 0.999)
    window_stride: int = _int("WINDOW_STRIDE", 15, 1, 30)
    # Rebuild each window on an 18 FPS time grid when the Pi runs slower than training.
    window_resample: bool = _bool("WINDOW_RESAMPLE", True)
    lie_angle: float = _float("LIE_ANGLE_DEGREES", 0.0, 0.0, 90.0)
    theta_frames: int = _int("THETA_FRAMES", 5, 1, 30)
    post_confirm_seconds: float = _float("FALL_POST_CONFIRM_SECONDS", 3.0, 0.0, 30.0)
    alert_cooldown: float = _float("FALL_ALERT_COOLDOWN_SECONDS", 30.0, 5.0, 3600.0)
    fall_display_seconds: float = _float("FALL_DISPLAY_SECONDS", 10.0, 1.0, 120.0)
    min_pose_quality_ratio: float = _float("MIN_POSE_QUALITY_RATIO", 0.90, 0.0, 1.0)
    metrics_log: bool = _bool("METRICS_LOG", True)
    metrics_max_bytes: int = _int("METRICS_MAX_BYTES", 20_000_000, 100_000, 500_000_000)
    min_detection_confidence: float = _float("POSE_DETECTION_CONFIDENCE", 0.50, 0.1, 1.0)
    enable_gpio_buzzer: bool = _bool("ENABLE_GPIO_BUZZER", False)
    buzzer_pin: int = _int("BUZZER_GPIO_BCM", 18, 0, 27)

    @property
    def pose_model_path(self) -> Path:
        return ROOT_DIR / "runtime" / "assets" / f"pose_landmarker_{self.pose_model_variant}.task"

    def validate_runtime_files(self) -> None:
        if self.pose_model_variant not in {"lite", "full"}:
            raise ValueError("POSE_MODEL_VARIANT must be lite or full")
        if len(self.camera_fourcc) != 4 or not self.camera_fourcc.isascii():
            raise ValueError("CAMERA_FOURCC must contain exactly 4 ASCII characters")
        if not self.pose_model_path.is_file():
            raise FileNotFoundError(f"Missing MediaPipe model: {self.pose_model_path}")
        if self.viewer_token and len(self.viewer_token) < 16:
            raise ValueError("VIEWER_TOKEN must contain at least 16 characters")

    def token_matches(self, supplied: str | None) -> bool:
        return not self.viewer_token or bool(supplied) and secrets.compare_digest(
            supplied, self.viewer_token
        )


settings = Settings()
settings.validate_runtime_files()
