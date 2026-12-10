"""Runtime adapter for the EXP_099 PMG--Transformer TFLite ensemble."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
PMG_DIR = ROOT_DIR / "pmg_transformer"
MODEL_DIR = PMG_DIR / "models"
if str(PMG_DIR) not in sys.path:
    sys.path.insert(0, str(PMG_DIR))

from hybrid_tflite import HybridFallModel  # noqa: E402

MEDIAPIPE_INDICES = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
MIN_LANDMARK_VISIBILITY = 0.5
MAX_MISSING_FRAME_RATIO = 0.30


def normalize_upfall_frame(frame: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply the Camera-2 training normalization to one 17x3 skeleton frame."""
    points = np.asarray(frame, dtype=np.float32).reshape(17, 3).copy()
    xy, visibility = points[:, :2], points[:, 2:3]
    hip_center = (xy[7] + xy[8]) / 2.0
    shoulder_center = (xy[1] + xy[2]) / 2.0
    scale = float(np.linalg.norm(shoulder_center - hip_center))
    if not np.isfinite(scale) or scale < eps:
        scale = float(np.linalg.norm(xy[1] - xy[2]))
    if not np.isfinite(scale) or scale < eps:
        # Notebook fallback is the diagonal of the valid body bounding box.
        valid_xy = xy[np.isfinite(xy).all(axis=1)]
        if len(valid_xy) >= 2:
            scale = float(np.linalg.norm(valid_xy.max(axis=0) - valid_xy.min(axis=0)))
    if not np.isfinite(scale) or scale < eps:
        scale = 1.0
    normalized = np.concatenate(((xy - hip_center) / scale, visibility), axis=-1)
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).reshape(51).astype(np.float32)


def mediapipe_to_upfall_raw_frame(landmarks) -> np.ndarray:
    """Extract the raw 17-keypoint layout used by the Camera-2 notebook.

    Low-visibility x/y coordinates are deliberately stored as NaN.  The
    training pipeline interpolates those coordinates over the 30-frame window
    before applying body normalization, so realtime inference must do the same.
    """
    frame = np.zeros((17, 3), dtype=np.float32)
    for output_index, landmark_index in enumerate(MEDIAPIPE_INDICES):
        landmark = landmarks[landmark_index]
        visibility = float(landmark.visibility or 0.0)
        frame[output_index] = (
            float(landmark.x) if visibility >= MIN_LANDMARK_VISIBILITY else np.nan,
            float(landmark.y) if visibility >= MIN_LANDMARK_VISIBILITY else np.nan,
            visibility,
        )
    return frame


def _interpolate_coordinate(values: np.ndarray) -> np.ndarray:
    """Linear interpolation equivalent to pandas limit_direction='both'."""
    values = np.asarray(values, dtype=np.float32)
    valid = np.flatnonzero(np.isfinite(values))
    if valid.size == 0:
        return np.zeros_like(values)
    indexes = np.arange(values.size)
    return np.interp(indexes, valid, values[valid]).astype(np.float32)


def prepare_upfall_sequence(
    raw_frames: np.ndarray,
    pose_detected: np.ndarray | None = None,
) -> np.ndarray | None:
    """Reproduce training preprocessing for one realtime 30-frame window."""
    frames = np.asarray(raw_frames, dtype=np.float32)
    if frames.shape != (30, 17, 3):
        raise ValueError(f"Expected raw frames shaped (30, 17, 3), received {frames.shape}")

    if pose_detected is None:
        pose_detected = np.isfinite(frames[:, :, :2]).any(axis=(1, 2))
    flags = np.asarray(pose_detected, dtype=bool)
    if flags.shape != (30,):
        raise ValueError(f"Expected 30 pose flags, received {flags.shape}")
    if 1.0 - float(flags.mean()) > MAX_MISSING_FRAME_RATIO:
        return None

    interpolated = frames.copy()
    for keypoint in range(17):
        for coordinate in (0, 1):
            interpolated[:, keypoint, coordinate] = _interpolate_coordinate(
                interpolated[:, keypoint, coordinate]
            )
    interpolated[:, :, 2] = np.nan_to_num(interpolated[:, :, 2], nan=0.0)

    normalized = np.stack(
        [normalize_upfall_frame(frame) for frame in interpolated], axis=0
    )
    return normalized.astype(np.float32)


def mediapipe_to_upfall_frame(landmarks) -> np.ndarray:
    """Backward-compatible single-frame conversion (not for model inference)."""
    raw = mediapipe_to_upfall_raw_frame(landmarks)
    return normalize_upfall_frame(raw)


class PMGTransformerPredictor:
    """Loads the float32 five-model ensemble and returns fall probability."""

    def __init__(self, num_threads: int = 4) -> None:
        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(f"PMG model directory not found: {MODEL_DIR}")
        self.model = HybridFallModel(MODEL_DIR, variant="float32", num_threads=num_threads)
        self.threshold = self.model.tau

    def predict(self, sequence: np.ndarray) -> float:
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.shape != (30, 51):
            raise ValueError(f"Expected a (30, 51) sequence, received {sequence.shape}")
        return self.model.predict(sequence)
