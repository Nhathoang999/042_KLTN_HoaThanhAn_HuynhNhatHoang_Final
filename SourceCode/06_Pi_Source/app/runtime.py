from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from . import alerts, hardware
from .alert_manager import SUSPECT, AlertManager
from .config import settings
from .features_np import torso_angle_deg_last
from .metrics import MetricsLogger, system_snapshot
from .inference import (
    PMGTransformerPredictor,
    mediapipe_to_upfall_raw_frame,
    prepare_upfall_sequence, resample_window,
)


logger = logging.getLogger("fall_pi")
SEQ_LEN = 30
DRAW_VISIBILITY = 0.30
MEDIAPIPE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (17, 19), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (18, 20), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)


def has_required_pose_anchors(raw_frame: np.ndarray) -> bool:
    visible = np.isfinite(np.asarray(raw_frame)[:, :2]).all(axis=1)
    return bool(visible[[1, 2, 7, 8]].all()) and int(visible.sum()) >= 9


def torso_angle_degrees(raw_frame: np.ndarray) -> float | None:
    points = np.asarray(raw_frame, dtype=np.float32)[:, :2]
    if not np.isfinite(points[[1, 2, 7, 8]]).all():
        return None
    shoulders = (points[1] + points[2]) / 2.0
    hips = (points[7] + points[8]) / 2.0
    vector = shoulders - hips
    return float(np.degrees(np.arctan2(abs(vector[0]), abs(vector[1]) + 1e-6)))


def landmarks_to_array(landmarks) -> np.ndarray:
    return np.asarray(
        [[float(item.x), float(item.y), float(item.visibility or 0.0)] for item in landmarks],
        dtype=np.float32,
    )


def draw_skeleton(frame: np.ndarray, landmarks: np.ndarray) -> int:
    height, width = frame.shape[:2]
    points: dict[int, tuple[int, int]] = {}
    for index, landmark in enumerate(landmarks):
        x, y, visibility = map(float, landmark[:3])
        if (
            visibility >= DRAW_VISIBILITY
            and np.isfinite([x, y]).all()
            and 0 <= x <= 1 and 0 <= y <= 1
        ):
            points[index] = (
                min(width - 1, int(x * width)),
                min(height - 1, int(y * height)),
            )
    for start, end in MEDIAPIPE_EDGES:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], (0, 0, 0), 7, cv2.LINE_AA)
            cv2.line(frame, points[start], points[end], (0, 255, 80), 4, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(frame, point, 7, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 5, (0, 220, 255), -1, cv2.LINE_AA)
    return len(points)


def _banner(frame: np.ndarray, text: str, y: int, color: tuple[int, int, int]) -> None:
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


def render_overlay(frame: np.ndarray, visual: dict[str, Any]) -> np.ndarray:
    output = frame.copy()
    landmarks = visual.get("landmarks")
    display_count = draw_skeleton(output, landmarks) if landmarks is not None else 0
    model_count = int(visual.get("model_visible_joints", 0))
    quality_ok = bool(visual.get("pose_quality_ok", False))
    color = (0, 210, 0) if quality_ok else (0, 165, 255)
    suffix = "" if quality_ok else " - SHOW FULL BODY"
    _banner(output, f"POSE {display_count}/33 | AI {model_count}/17{suffix}", 25, color)
    _banner(
        output,
        f"P(FALL) {float(visual.get('fall_probability', 0.0)):.3f} | "
        f"TAU {float(visual.get('fall_threshold') or 0.0):.3f}",
        52,
        (255, 255, 255),
    )
    label = visual.get("label", "starting")
    if label == "fall_pending":
        _banner(output, "SUSPECTED FALL - VERIFYING POSTURE", 79, (0, 165, 255))
    elif label == "fall":
        cv2.rectangle(output, (0, 0), (output.shape[1] - 1, output.shape[0] - 1), (0, 0, 255), 12)
        cv2.putText(output, "FALL DETECTED", (75, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (0, 0, 0), 8)
        cv2.putText(output, "FALL DETECTED", (75, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (0, 0, 255), 4)
    return output


class FallDetectionRuntime:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)
        self._jpeg = self._placeholder("INITIALIZING CAMERA")
        self._frame_id = 0
        self._started_at = time.monotonic()
        self._status: dict[str, Any] = {
            "state": "initializing", "camera": f"/dev/video{settings.camera_index}",
            "label": "starting", "fall_probability": 0.0, "pose_detected": False,
            "pose_quality_ok": False, "visible_joints": 0, "model_visible_joints": 0,
            "torso_angle": None, "theta_bar": None, "fall_threshold": settings.fall_threshold,
            "alert_state": "BINH_THUONG", "window_stride": settings.window_stride,
            "decisions": 0, "dropped_windows": 0,
            "inference_fps": 0.0, "model_variant": "unknown", "model_f2_threshold": None,
            "sequence_seconds": None, "temporal_quality": "warming_up",
            "last_error": None, "last_frame_at": None,
        }

    @staticmethod
    def _placeholder(message: str) -> bytes:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, message, (45, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return encoded.tobytes() if ok else b""

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._supervise, name="camera-ai", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._status)
        result["uptime_seconds"] = round(time.monotonic() - self._started_at, 1)
        result["alerts"] = alerts.status()
        return result

    def wait_for_jpeg(self, previous_id: int, timeout: float = 2.0) -> tuple[int, bytes]:
        self._last_viewer = time.monotonic()
        with self._frame_ready:
            self._frame_ready.wait_for(
                lambda: self._frame_id != previous_id or self._stop.is_set(), timeout=timeout
            )
            return self._frame_id, self._jpeg

    def _publish(self, frame: np.ndarray, status: dict[str, Any]) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
        if not ok:
            raise RuntimeError("OpenCV JPEG encoding failed")
        with self._frame_ready:
            self._jpeg = encoded.tobytes()
            self._frame_id += 1
            self._status.update(status)
            self._status["last_frame_at"] = datetime.now().isoformat(timespec="seconds")
            self._frame_ready.notify_all()

    @staticmethod
    def _open_camera():
        if os.name == "nt":
            cap = cv2.VideoCapture(settings.camera_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(f"/dev/video{settings.camera_index}", cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(settings.camera_index)
        if not cap.isOpened():
            return None
        # Request compressed MJPEG before resolution/FPS. On USB 2.0 this
        # avoids the bandwidth pressure and corrupted YUYV frames commonly
        # seen as colored static on Raspberry Pi.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*settings.camera_fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.camera_height)
        cap.set(cv2.CAP_PROP_FPS, settings.camera_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        if settings.camera_autofocus:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        return cap

    @staticmethod
    def _camera_properties(cap) -> dict[str, Any]:
        fourcc_value = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((fourcc_value >> (8 * index)) & 0xFF) for index in range(4))
        return {
            "camera_width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "camera_height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "camera_requested_fps": settings.camera_fps,
            "camera_driver_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 2),
            "camera_fourcc": fourcc.strip("\x00") or "unknown",
        }

    def _supervise(self) -> None:
        """Restart the camera/model worker after a recoverable runtime failure."""
        while not self._stop.is_set():
            try:
                self._run_once()
            except Exception:
                if self._stop.wait(3.0):
                    return
                logger.warning("Restarting camera/AI worker after failure")

    def _run_once(self) -> None:
        cap = None
        pose = None
        worker_stop = threading.Event()
        worker_threads: list[threading.Thread] = []
        latest_condition: threading.Condition | None = None
        try:
            predictor = PMGTransformerPredictor(settings.model_threads)
            # Thuật toán 2.2: tau mặc định là ngưỡng chọn trên tập kiểm chứng (0,784).
            tau = (
                float(settings.fall_threshold) if settings.fall_threshold is not None
                else float(predictor.threshold)
            )
            manager = AlertManager(
                tau, settings.lie_angle, settings.post_confirm_seconds, settings.alert_cooldown
            )
            metrics = MetricsLogger(
                alerts.DATA_DIR / "metrics.csv", settings.metrics_log, settings.metrics_max_bytes
            )
            history = 4 * SEQ_LEN  # enough real frames for a 1.67 s window even at ~8 FPS
            raw_sequence: deque[np.ndarray] = deque(maxlen=history)
            quality_sequence: deque[bool] = deque(maxlen=history)
            capture_sequence: deque[float] = deque(maxlen=history)
            pose_latency_sequence: deque[float] = deque(maxlen=SEQ_LEN)
            frames_since_decision = 0
            last_decision_t: float | None = None
            window_span = (SEQ_LEN - 1) / settings.model_target_fps
            stride_seconds = settings.window_stride / settings.model_target_fps
            counters = {"windows": 0, "decisions": 0, "dropped": 0}
            shared = {"last_alert_at": None, "ai_fps": 0.0, "capture_fps": 0.0}
            window_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2)
            inference_times: deque[float] = deque(maxlen=30)
            capture_times: deque[float] = deque(maxlen=60)
            stream_times: deque[float] = deque(maxlen=60)
            frame_store: dict[int, np.ndarray] = {}
            frame_store_lock = threading.Lock()
            # Chỉ cho phép một khung "đang xử lý" trong MediaPipe. Nếu gửi khung
            # nhanh hơn tốc độ xử lý, MediaPipe xếp hàng và kết quả trễ dần tới
            # hàng chục giây (đo được ~12 s trên Pi 4). Khung mới chỉ được gửi khi
            # khung trước đã có kết quả, nên độ trễ tư thế ≈ thời gian xử lý một khung.
            pose_idle = threading.Event()
            pose_idle.set()
            visual_lock = threading.Lock()
            visual: dict[str, Any] = {
                "state": "opening_camera", "label": "starting", "fall_probability": 0.0,
                "pose_detected": False, "pose_quality_ok": False, "visible_joints": 0,
                "model_visible_joints": 0, "torso_angle": None, "theta_bar": None,
                "alert_state": manager.state, "inference_fps": 0.0, "sequence_seconds": None,
                "temporal_quality": "warming_up", "landmarks": None,
                "fall_threshold": tau, "last_error": None, "decisions": 0, "dropped_windows": 0,
            }

            def display_label(pose_label: str) -> str:
                last_alert_at = shared["last_alert_at"]
                if last_alert_at is not None and time.monotonic() - last_alert_at < settings.fall_display_seconds:
                    return "fall"
                if manager.state == SUSPECT:
                    return "fall_pending"
                return pose_label

            def on_pose_result(result, _output_image, timestamp_ms: int) -> None:
                """Luồng MediaPipe: chỉ cập nhật bộ đệm, không chạy mô hình phân loại."""
                nonlocal frames_since_decision, last_decision_t
                pose_idle.set()
                try:
                    now = time.monotonic()
                    inference_times.append(now)
                    inference_fps = 0.0
                    if len(inference_times) >= 2:
                        inference_fps = (len(inference_times) - 1) / (
                            inference_times[-1] - inference_times[0]
                        )
                    shared["ai_fps"] = inference_fps

                    with frame_store_lock:
                        source_frame = frame_store.pop(timestamp_ms, None)
                        if source_frame is None and frame_store:
                            source_frame = next(reversed(frame_store.values())).copy()
                        for stale in [key for key in frame_store if key < timestamp_ms]:
                            frame_store.pop(stale, None)

                    landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
                    if landmarks:
                        landmark_array = landmarks_to_array(landmarks)
                        raw = mediapipe_to_upfall_raw_frame(landmarks)
                        display_count = int(
                            ((landmark_array[:, 2] >= DRAW_VISIBILITY)
                             & np.isfinite(landmark_array[:, :2]).all(axis=1)).sum()
                        )
                    else:
                        landmark_array = None
                        raw = np.full((17, 3), np.nan, dtype=np.float32)
                        display_count = 0

                    model_count = int(np.isfinite(raw[:, :2]).all(axis=1).sum())
                    quality_ok = bool(landmarks) and has_required_pose_anchors(raw)
                    raw_sequence.append(raw)
                    quality_sequence.append(quality_ok)
                    capture_sequence.append(timestamp_ms / 1000.0)
                    pose_latency_sequence.append(now * 1000.0 - timestamp_ms)
                    frames_since_decision += 1
                    torso_angle = torso_angle_degrees(raw)

                    # Bước trượt T_step = WINDOW_STRIDE khung (mặc định 5 khung = 0,28 s ở 18 FPS).
                    t_now = timestamp_ms / 1000.0
                    if settings.window_resample:
                        ready = (
                            t_now - capture_sequence[0] >= window_span
                            and (last_decision_t is None or t_now - last_decision_t >= stride_seconds - 1e-3)
                        )
                    else:
                        ready = len(raw_sequence) >= SEQ_LEN and frames_since_decision >= settings.window_stride
                    window_data = None
                    if ready:
                        if settings.window_resample:
                            window_data = resample_window(
                                np.asarray(capture_sequence), np.asarray(raw_sequence),
                                np.asarray(quality_sequence), t_now, settings.model_target_fps, SEQ_LEN,
                            )
                        else:
                            window_data = (
                                np.asarray(list(raw_sequence)[-SEQ_LEN:], dtype=np.float32),
                                np.asarray(list(quality_sequence)[-SEQ_LEN:], dtype=bool), SEQ_LEN,
                            )
                    if window_data is not None:
                        frames_since_decision = 0
                        last_decision_t = t_now
                        window_raw, window_quality, real_frames = window_data
                        if settings.window_resample:
                            window_times = t_now - np.arange(SEQ_LEN - 1, -1, -1) / settings.model_target_fps
                        else:
                            window_times = np.asarray(list(capture_sequence)[-SEQ_LEN:], dtype=np.float64)
                        counters["windows"] += 1
                        job = {
                            "index": counters["windows"],
                            "raw": window_raw,
                            "quality": window_quality,
                            "capture_times": window_times,
                            "frames_in_window": real_frames,
                            "pose_latency_ms": float(np.mean(pose_latency_sequence)),
                            "landmarks": landmark_array,
                            "source_frame": source_frame,
                            "visible_joints": display_count,
                            "model_visible_joints": model_count,
                            "torso_angle": torso_angle,
                            "enqueued_at": now,
                        }
                        try:
                            window_queue.put_nowait(job)
                        except queue.Full:
                            counters["dropped"] += 1
                            metrics.write({
                                "window_index": job["index"], "decision": "dropped",
                                "dropped_windows": counters["dropped"],
                            })

                    pose_label = "non_fall" if landmarks else "no_pose"
                    if landmarks and not quality_ok:
                        pose_label = "low_pose_quality"
                    # Thời gian thực tế mà 30 khung thật gần nhất bao phủ (chỉ để hiển thị FPS thấp).
                    window = list(capture_sequence)[-SEQ_LEN:]
                    sequence_seconds = (
                        (window[-1] - window[0]) * SEQ_LEN / (SEQ_LEN - 1)
                        if len(window) == SEQ_LEN else None
                    )
                    next_visual = {
                        "state": "running", "label": display_label(pose_label), "pose_label": pose_label,
                        "pose_detected": bool(landmarks), "pose_quality_ok": quality_ok,
                        "visible_joints": display_count, "model_visible_joints": model_count,
                        "torso_angle": torso_angle, "alert_state": manager.state,
                        "inference_fps": round(inference_fps, 2),
                        "sequence_seconds": round(sequence_seconds, 2) if sequence_seconds else None,
                        "temporal_quality": (
                            "ok" if inference_fps >= settings.model_target_fps * 0.8 else "low_fps"
                        ),
                        "landmarks": landmark_array, "dropped_windows": counters["dropped"],
                    }
                    with visual_lock:
                        visual.update(next_visual)
                except Exception as exc:
                    logger.exception("Asynchronous pose callback failed")
                    with visual_lock:
                        visual.update({
                            "state": "ai_error", "label": "processing_error",
                            "last_error": f"{type(exc).__name__}: {exc}",
                        })

            def inference_worker() -> None:
                """Luồng phân loại: Thuật toán 2.1 (mô hình lai) + Thuật toán 2.2 (cảnh báo)."""
                while not worker_stop.is_set() and not self._stop.is_set():
                    try:
                        job = window_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    try:
                        started = time.monotonic()
                        capture_times_job = job["capture_times"]
                        quality = job["quality"]
                        quality_ratio = float(quality.mean())
                        window_seconds = float(
                            (capture_times_job[-1] - capture_times_job[0]) * SEQ_LEN / (SEQ_LEN - 1)
                        )
                        row = {
                            "window_index": job["index"],
                            "pose_quality_ratio": round(quality_ratio, 3),
                            "window_seconds": round(window_seconds, 3),
                            "capture_fps": round(shared["capture_fps"], 2),
                            "ai_fps": round(shared["ai_fps"], 2),
                            "pose_latency_ms_mean": round(job["pose_latency_ms"], 1),
                            "frames_in_window": job.get("frames_in_window"),
                            "queue_wait_ms": round(1e3 * (started - job["enqueued_at"]), 1),
                            "dropped_windows": counters["dropped"],
                            **system_snapshot(),
                        }
                        model_input = None
                        if quality[-1] and quality_ratio >= settings.min_pose_quality_ratio:
                            model_input = prepare_upfall_sequence(job["raw"], quality)
                        if model_input is None:
                            row.update({"decision": "skipped_quality", "state_after": manager.state})
                            metrics.write(row)
                            continue

                        probability = float(predictor.predict(model_input))
                        timing = dict(predictor.model.last_timing)
                        theta_bar = float(torso_angle_deg_last(model_input[None], settings.theta_frames)[0])
                        t_j = float(capture_times_job[-1])
                        decision = manager.update(t_j, probability, theta_bar)
                        counters["decisions"] += 1
                        if decision.alert:
                            shared["last_alert_at"] = time.monotonic()
                        decided_at = time.monotonic()

                        with visual_lock:
                            visual.update({
                                "fall_probability": probability, "theta_bar": theta_bar,
                                "alert_state": decision.state, "decisions": counters["decisions"],
                                "label": display_label(visual.get("pose_label", "non_fall")),
                            })
                            evidence_visual = dict(visual)
                        row.update({
                            "decision": "classified", "p_fall": round(probability, 6),
                            "theta_bar": round(theta_bar, 2), "state_after": decision.state,
                            "alert": int(decision.alert),
                            "features_ms": round(timing.get("features_ms", 0.0), 2),
                            "transformer_ms": round(timing.get("transformer_branch_ms", 0.0), 2),
                            "pmg_ms": round(timing.get("pmg_branch_ms", 0.0), 2),
                            "fusion_ms": round(timing.get("fusion_ms", 0.0), 2),
                            "model_total_ms": round(timing.get("total_ms", 0.0), 2),
                            # Từ lúc chụp khung cuối của cửa sổ đến lúc ra quyết định.
                            "decision_latency_ms": round(1e3 * (decided_at - t_j), 1),
                        })
                        metrics.write(row)

                        if decision.alert and job["source_frame"] is not None:
                            evidence_visual.update({
                                "label": "fall", "landmarks": job["landmarks"],
                                "fall_probability": probability,
                            })
                            evidence = render_overlay(job["source_frame"], evidence_visual)
                            alerts.dispatch(evidence, probability, {
                                "suspect_probability": decision.suspect_probability,
                                "theta_bar": theta_bar, "threshold": tau,
                                "torso_angle": job["torso_angle"],
                                "visible_joints": job["visible_joints"],
                                "model_visible_joints": job["model_visible_joints"],
                                "decision_latency_ms": row["decision_latency_ms"],
                            })
                            hardware.alarm()
                    except Exception as exc:
                        logger.exception("Inference worker failed on one window")
                        with visual_lock:
                            visual.update({
                                "state": "ai_error", "label": "processing_error",
                                "last_error": f"{type(exc).__name__}: {exc}",
                            })

            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(settings.pose_model_path)),
                # LIVE_STREAM lets camera capture/JPEG continue while MediaPipe
                # processes the newest frame and drops stale work under load.
                running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
                result_callback=on_pose_result,
                num_poses=1,
                min_pose_detection_confidence=settings.min_detection_confidence,
                min_pose_presence_confidence=settings.min_detection_confidence,
                min_tracking_confidence=settings.min_detection_confidence,
            )
            pose = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            with self._lock:
                self._status.update({
                    "model_variant": predictor.variant,
                    "pose_model_variant": settings.pose_model_variant,
                    "pose_input": f"{settings.pose_input_width}x{settings.pose_input_height}",
                    "model_f2_threshold": float(predictor.threshold),
                    "fall_threshold": tau,
                    "window_stride": settings.window_stride,
                    "lie_angle": settings.lie_angle,
                    "alert_cooldown": settings.alert_cooldown,
                })

            with self._lock:
                self._status["state"] = "opening_camera"
            cap = self._open_camera()
            if cap is None:
                with self._lock:
                    self._status.update({"state": "camera_error", "last_error": "Cannot open USB camera"})
                raise RuntimeError("Cannot open USB camera")

            camera_properties = self._camera_properties(cap)
            logger.info(
                "USB camera %s opened: %sx%s %.1f FPS %s (requested %s FPS %s)",
                settings.camera_index,
                camera_properties["camera_width"], camera_properties["camera_height"],
                camera_properties["camera_driver_fps"], camera_properties["camera_fourcc"],
                settings.camera_fps, settings.camera_fourcc,
            )

            # Only the newest camera frame is retained. This continuously drains
            # V4L2 so slow AI/JPEG work can never create seconds of camera lag.
            latest_condition = threading.Condition()
            latest: dict[str, Any] = {
                "id": -1, "frame": None, "timestamp_ms": 0, "capture_fps": 0.0,
            }
            camera_failed = threading.Event()

            def capture_worker() -> None:
                failures = 0
                last_timestamp_ms = 0
                previous_filtered: np.ndarray | None = None
                frame_id = 0
                while not worker_stop.is_set() and not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        failures += 1
                        if failures >= 5:
                            camera_failed.set()
                            with latest_condition:
                                latest_condition.notify_all()
                            return
                        worker_stop.wait(0.02)
                        continue
                    failures = 0
                    if frame.shape[1] != settings.camera_width or frame.shape[0] != settings.camera_height:
                        frame = cv2.resize(frame, (settings.camera_width, settings.camera_height))
                    if settings.temporal_denoise > 0 and previous_filtered is not None:
                        frame = cv2.addWeighted(
                            frame, 1.0 - settings.temporal_denoise,
                            previous_filtered, settings.temporal_denoise, 0.0,
                        )
                    previous_filtered = frame
                    captured_at = time.monotonic()
                    capture_times.append(captured_at)
                    capture_fps = 0.0
                    if len(capture_times) >= 2:
                        capture_fps = (len(capture_times) - 1) / (
                            capture_times[-1] - capture_times[0]
                        )
                    shared["capture_fps"] = capture_fps
                    timestamp_ms = max(last_timestamp_ms + 1, int(captured_at * 1000))
                    last_timestamp_ms = timestamp_ms
                    with latest_condition:
                        latest.update({
                            "id": frame_id, "frame": frame,
                            "timestamp_ms": timestamp_ms, "capture_fps": capture_fps,
                        })
                        frame_id += 1
                        latest_condition.notify_all()

            def ai_feeder() -> None:
                last_ai_id = -1
                ai_interval = 1.0 / settings.model_target_fps
                next_ai_at = 0.0
                while not worker_stop.is_set() and not self._stop.is_set():
                    remaining = next_ai_at - time.monotonic()
                    if remaining > 0 and worker_stop.wait(remaining):
                        return
                    # Chờ MediaPipe trả kết quả khung trước (tối đa 1 s phòng khi khung bị bỏ).
                    pose_idle.wait(timeout=1.0)
                    if worker_stop.is_set() or self._stop.is_set():
                        return
                    with latest_condition:
                        latest_condition.wait_for(
                            lambda: (
                                latest["id"] != last_ai_id or camera_failed.is_set()
                                or worker_stop.is_set() or self._stop.is_set()
                            ),
                            timeout=0.5,
                        )
                        if camera_failed.is_set() or worker_stop.is_set() or self._stop.is_set():
                            return
                        if latest["frame"] is None or latest["id"] == last_ai_id:
                            continue
                        last_ai_id = int(latest["id"])
                        frame = latest["frame"].copy()
                        timestamp_ms = int(latest["timestamp_ms"])
                    # Pose uses normalized coordinates, so inference can run on
                    # a smaller copy while the LAN stream stays at camera
                    # resolution. This removes a large RGB conversion/upload
                    # cost on Pi without changing the 33 -> 17 joint mapping.
                    pose_frame = cv2.resize(
                        frame,
                        (settings.pose_input_width, settings.pose_input_height),
                        interpolation=cv2.INTER_AREA,
                    )
                    rgb = cv2.cvtColor(pose_frame, cv2.COLOR_BGR2RGB)
                    with frame_store_lock:
                        frame_store[timestamp_ms] = frame
                        while len(frame_store) > 12:
                            frame_store.pop(next(iter(frame_store)))
                    pose_idle.clear()
                    pose.detect_async(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                    )
                    next_ai_at = time.monotonic() + ai_interval

            for name, target in (
                ("camera-capture", capture_worker), ("pose-feeder", ai_feeder),
                ("fall-classifier", inference_worker),
            ):
                thread = threading.Thread(target=target, name=name, daemon=True)
                worker_threads.append(thread)
                thread.start()

            last_stream_id = -1
            stream_interval = 1.0 / settings.web_fps
            next_stream_at = 0.0
            while not self._stop.is_set() and not camera_failed.is_set():
                remaining = next_stream_at - time.monotonic()
                if remaining > 0 and worker_stop.wait(remaining):
                    break
                with latest_condition:
                    latest_condition.wait_for(
                        lambda: (
                            latest["id"] != last_stream_id or camera_failed.is_set()
                            or worker_stop.is_set() or self._stop.is_set()
                        ),
                        timeout=0.5,
                    )
                    if camera_failed.is_set() or worker_stop.is_set() or self._stop.is_set():
                        break
                    if latest["frame"] is None or latest["id"] == last_stream_id:
                        continue
                    last_stream_id = int(latest["id"])
                    frame = latest["frame"].copy()
                    capture_fps = float(latest["capture_fps"])
                with visual_lock:
                    current = dict(visual)
                    if current.get("landmarks") is not None:
                        current["landmarks"] = current["landmarks"].copy()
                current.update(camera_properties)
                current["capture_fps"] = round(capture_fps, 2)
                current["stream_target_fps"] = settings.web_fps
                stream_times.append(time.monotonic())
                stream_fps = 0.0
                if len(stream_times) >= 2:
                    stream_fps = (len(stream_times) - 1) / (
                        stream_times[-1] - stream_times[0]
                    )
                current["stream_fps"] = round(stream_fps, 2)
                output = render_overlay(frame, current)
                publish_status = {key: value for key, value in current.items() if key != "landmarks"}
                self._publish(output, publish_status)
                # Khi không ai xem video, chỉ vẽ + nén JPEG 1 lần/giây để dành CPU cho MediaPipe.
                viewer_active = time.monotonic() - getattr(self, "_last_viewer", 0.0) < 5.0
                next_stream_at = time.monotonic() + (stream_interval if viewer_active else 1.0)

            if camera_failed.is_set() and not self._stop.is_set():
                raise RuntimeError("USB camera stopped returning frames")
        except Exception as exc:
            logger.exception("Camera/AI worker stopped unexpectedly")
            with self._lock:
                self._status.update({"state": "fatal_error", "last_error": f"{type(exc).__name__}: {exc}"})
            raise
        finally:
            worker_stop.set()
            if latest_condition is not None:
                with latest_condition:
                    latest_condition.notify_all()
            for thread in worker_threads:
                thread.join(timeout=2.0)
            if cap is not None:
                cap.release()
            if pose is not None:
                pose.close()


runtime = FallDetectionRuntime()
