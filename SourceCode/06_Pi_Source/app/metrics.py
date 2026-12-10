"""Ghi số liệu theo từng cửa sổ ra data/metrics.csv để đánh giá hiệu năng trên Pi.

Mỗi dòng tương ứng một lần ra quyết định (mỗi T_step = 15 khung). Dùng file này
để tính FPS, độ trễ từng giai đoạn, độ dài cửa sổ thực tế, CPU/RAM/nhiệt độ cho
Chương 3. Không ghi ảnh hay dữ liệu cá nhân.
"""
from __future__ import annotations

import csv
import os
import threading
import time
from datetime import datetime
from pathlib import Path

FIELDS = [
    "wall_time", "t_mono", "window_index", "decision", "p_fall", "theta_bar",
    "state_after", "alert", "pose_quality_ratio", "window_seconds",
    "capture_fps", "ai_fps", "frames_in_window", "pose_latency_ms_mean", "queue_wait_ms",
    "features_ms", "transformer_ms", "pmg_ms", "fusion_ms", "model_total_ms",
    "decision_latency_ms", "dropped_windows", "cpu_temp_c", "load_1m",
    "rss_mb", "mem_available_mb",
]


def _read_float(path: str, scale: float = 1.0) -> float | None:
    try:
        return round(float(Path(path).read_text().strip()) / scale, 1)
    except (OSError, ValueError):
        return None


def _meminfo_kb(key: str, path: str = "/proc/meminfo") -> float | None:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(key + ":"):
                return float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def system_snapshot() -> dict[str, float | None]:
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except OSError:
        load_1m = None
    rss = _meminfo_kb("VmRSS", "/proc/self/status")
    avail = _meminfo_kb("MemAvailable")
    return {
        "cpu_temp_c": _read_float("/sys/class/thermal/thermal_zone0/temp", 1000.0),
        "load_1m": load_1m,
        "rss_mb": round(rss / 1024, 1) if rss else None,
        "mem_available_mb": round(avail / 1024, 1) if avail else None,
    }


class MetricsLogger:
    def __init__(self, path: Path, enabled: bool = True, max_bytes: int = 20_000_000) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def write(self, row: dict) -> None:
        if not self.enabled:
            return
        row = {key: row.get(key) for key in FIELDS}
        row["wall_time"] = datetime.now().isoformat(timespec="milliseconds")
        row["t_mono"] = round(time.monotonic(), 3)
        with self._lock:
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                archived = self.path.with_suffix(".csv.1")
                archived.unlink(missing_ok=True)
                self.path.replace(archived)
            new_file = not self.path.exists()
            with self.path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
