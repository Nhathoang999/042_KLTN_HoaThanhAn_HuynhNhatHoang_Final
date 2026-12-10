import sys
import os
import shutil

# Đảm bảo import được các module từ thư mục gốc ver2
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import asyncio
import base64
from collections import deque
import time
import threading

from backend.hardware import setup_hardware, trigger_alarm, cleanup_hardware
from backend.alert_service import (
    get_alert_status,
    handle_fall_event,
    send_blynk_online_status,
)
from backend.pmg_inference import (
    MEDIAPIPE_INDICES,
    PMGTransformerPredictor,
    mediapipe_to_upfall_raw_frame,
    prepare_upfall_sequence,
)

app = FastAPI(title="Edge IoT Fall Detection")

# Cho phép React/Vite kết nối
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
INPUT_TIMESTEPS = 30
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSE_MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), "data", "pose_landmarker_full.task")
if not os.path.isfile(POSE_MODEL_PATH):
    raise FileNotFoundError(f"Pose Landmarker model not found: {POSE_MODEL_PATH}")

pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
)
pose = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)

# EXP_099: two Transformer models and three PMG specialists, fused at tau.
pmg_predictor = PMGTransformerPredictor()
MODEL_F2_THRESHOLD = float(pmg_predictor.threshold)
FALL_CONFIDENCE_THRESHOLD = float(os.getenv("FALL_CONFIDENCE_THRESHOLD", "0.90"))
if not 0.5 <= FALL_CONFIDENCE_THRESHOLD < 1.0:
    raise ValueError("FALL_CONFIDENCE_THRESHOLD must be in [0.5, 1.0)")
# Deployment may be stricter than the validation-F2 threshold, never looser.
FALL_CONFIDENCE_THRESHOLD = max(MODEL_F2_THRESHOLD, FALL_CONFIDENCE_THRESHOLD)
FALL_CONFIRMATION_FRAMES = max(1, int(os.getenv("FALL_CONFIRMATION_FRAMES", "5")))
MIN_TORSO_ANGLE_DEGREES = float(os.getenv("MIN_TORSO_ANGLE_DEGREES", "45"))
MIN_POSE_QUALITY_RATIO = float(os.getenv("MIN_POSE_QUALITY_RATIO", "0.90"))
FALL_ALERT_COOLDOWN_SECONDS = max(
    5.0, float(os.getenv("FALL_ALERT_COOLDOWN_SECONDS", "30"))
)

CAMERA_SCAN_MAX_INDEX = max(0, int(os.getenv("CAMERA_SCAN_MAX_INDEX", "5")))
CAMERA_READ_ATTEMPTS = max(1, int(os.getenv("CAMERA_READ_ATTEMPTS", "5")))

# Camera sources are integer indexes (0, 1, ...); uploaded videos are paths.
selected_camera_index = 0
global_video_source = selected_camera_index
camera_runtime_status = {}

# A camera and the MediaPipe/PMG inference chain are single-device resources.
# Keep one streaming client to prevent stale browser reconnects from creating
# several synchronous OpenCV loops and starving the async server.
active_video_websocket = None


class CameraSelection(BaseModel):
    index: int = Field(ge=0, le=CAMERA_SCAN_MAX_INDEX)


def is_camera_source(source):
    return isinstance(source, int) and not isinstance(source, bool)


def camera_backend_candidates():
    if os.name == "nt":
        return [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "MSMF"),
            (cv2.CAP_ANY, "Default"),
        ]
    if sys.platform.startswith("linux"):
        return [
            (cv2.CAP_V4L2, "V4L2"),
            (cv2.CAP_ANY, "Default"),
        ]
    return [(cv2.CAP_ANY, "Default")]


def open_camera(index, require_frame=True):
    """Open a camera with platform fallbacks and optionally verify a real frame."""
    for backend, backend_name in camera_backend_candidates():
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not require_frame:
            return cap, backend_name

        for _ in range(CAMERA_READ_ATTEMPTS):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return cap, backend_name
            time.sleep(0.05)
        cap.release()

    return None, None


def probe_camera(index):
    cap, backend_name = open_camera(index, require_frame=True)
    if cap is None:
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {
        "index": index,
        "label": f"Camera {index}",
        "backend": backend_name,
        "resolution": f"{width}x{height}" if width and height else None,
    }

def open_capture(source):
    if is_camera_source(source):
        cap, backend_name = open_camera(source, require_frame=True)
        camera_runtime_status[source] = {
            "available": cap is not None,
            "backend": backend_name,
        }
        if cap is not None:
            print(f"Opened camera {source} using {backend_name}")
            return cap
        print(f"Unable to open camera {source} with any supported backend")
        return cv2.VideoCapture()
    return cv2.VideoCapture(source)


@app.get("/cameras")
async def list_cameras():
    cameras = []
    unavailable_indices = []

    for index in range(CAMERA_SCAN_MAX_INDEX + 1):
        # Do not reopen the camera currently owned by the WebSocket stream.
        if (
            active_video_websocket is not None
            and is_camera_source(global_video_source)
            and index == global_video_source
        ):
            runtime = camera_runtime_status.get(index, {})
            cameras.append({
                "index": index,
                "label": f"Camera {index}",
                "backend": runtime.get("backend") or "In use",
                "resolution": None,
            })
            continue

        camera = await asyncio.to_thread(probe_camera, index)
        if camera is not None:
            cameras.append(camera)
        else:
            unavailable_indices.append(index)

    return {
        "cameras": cameras,
        "selected_camera_index": selected_camera_index,
        "active_source": "camera" if is_camera_source(global_video_source) else "video",
        "unavailable_indices": unavailable_indices,
    }


@app.post("/select-camera")
async def select_camera(selection: CameraSelection):
    global global_video_source, selected_camera_index

    if selection.index != global_video_source:
        camera = await asyncio.to_thread(probe_camera, selection.index)
        if camera is None:
            raise HTTPException(
                status_code=409,
                detail=f"Camera {selection.index} is unavailable or is being used by another application",
            )

    selected_camera_index = selection.index
    global_video_source = selection.index
    print(f"Switching live source to camera {selection.index}")
    return {
        "status": "success",
        "info": f"Switched to Camera {selection.index}",
        "source": selection.index,
        "camera_index": selection.index,
    }

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    global global_video_source
    print(f"Received upload request for: {file.filename}")
    file_location = os.path.join(BASE_DIR, "temp_video.mp4")
    try:
        with open(file_location, "wb+") as file_object:
            shutil.copyfileobj(file.file, file_object)
        global_video_source = file_location
        print(f"Upload successful, switched video source to: {file_location}")
        return {"status": "success", "info": "Video uploaded successfully", "source": file_location, "filename": file.filename}
    except Exception as e:
        print(f"Upload failed: {e}")
        return {"status": "error", "error": str(e)}

@app.post("/reset-camera")
def reset_camera():
    global global_video_source
    print(f"Resetting source to selected camera {selected_camera_index}")
    global_video_source = selected_camera_index
    return {
        "status": "success",
        "info": f"Switched to Camera {selected_camera_index}",
        "source": selected_camera_index,
        "camera_index": selected_camera_index,
    }

@app.get("/video-status")
def get_video_status():
    global global_video_source
    return {
        "source": "webcam" if is_camera_source(global_video_source) else "video",
        "source_type": "camera" if is_camera_source(global_video_source) else "video",
        "source_path": global_video_source if not is_camera_source(global_video_source) else "webcam",
        "camera_index": global_video_source if is_camera_source(global_video_source) else selected_camera_index,
    }

# Full MediaPipe Pose topology for visualization (33 landmarks), matching the
# user's reference diagram.  Model inference remains the thesis 17-keypoint
# subset defined by MEDIAPIPE_INDICES.
MEDIAPIPE_SKELETON_EDGES = (
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
    (11,12),(11,13),(13,15),(15,17),(17,19),(15,19),(15,21),
    (12,14),(14,16),(16,18),(18,20),(16,20),(16,22),
    (11,23),(12,24),(23,24),(23,25),(25,27),(27,29),(29,31),(27,31),
    (24,26),(26,28),(28,30),(30,32),(28,32),
)

def draw_mediapipe_skeleton(frame, landmarks):
    h, w = frame.shape[:2]
    points = {}
    for i, lm in enumerate(landmarks):
        # Drawing is intentionally a little more permissive than model input.
        # Model preprocessing still uses the notebook's 0.5 visibility cutoff.
        if lm.visibility >= 0.3 and np.isfinite([lm.x,lm.y]).all() and 0 <= lm.x <= 1 and 0 <= lm.y <= 1:
            points[i] = (min(w-1, int(lm.x*w)), min(h-1, int(lm.y*h)))
    for a,b in MEDIAPIPE_SKELETON_EDGES:
        if a in points and b in points:
            # Dark outline keeps the 17-joint skeleton visible on light walls,
            # white clothes and overexposed webcam frames.
            cv2.line(frame, points[a], points[b], (0, 0, 0), 7, cv2.LINE_AA)
            cv2.line(frame, points[a], points[b], (0, 255, 80), 4, cv2.LINE_AA)
    for xy in points.values():
        cv2.circle(frame, xy, 7, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, xy, 5, (0, 220, 255), -1, cv2.LINE_AA)
    return len(points)

def extract_features(results):
    """Return raw 17x3 features; window preprocessing happens before inference."""
    if results.pose_landmarks:
        return mediapipe_to_upfall_raw_frame(results.pose_landmarks[0])
    return np.full((17, 3), np.nan, dtype=np.float32)


def has_required_pose_anchors(raw_frame):
    """Reject cropped views that cannot use hip-centered normalization."""
    xy = np.asarray(raw_frame, dtype=np.float32)[:, :2]
    visible = np.isfinite(xy).all(axis=1)
    # Indices in the thesis layout: shoulders 1/2 and hips 7/8.
    anchors_visible = bool(visible[[1, 2, 7, 8]].all())
    return anchors_visible and int(visible.sum()) >= 9


def model_visible_joint_count(raw_frame):
    return int(np.isfinite(np.asarray(raw_frame)[:, :2]).all(axis=1).sum())


def torso_angle_degrees(raw_frame):
    """Return torso inclination: vertical=0 degrees, horizontal=90 degrees."""
    points = np.asarray(raw_frame, dtype=np.float32)[:, :2]
    if not np.isfinite(points[[1, 2, 7, 8]]).all():
        return None
    shoulder_center = (points[1] + points[2]) / 2.0
    hip_center = (points[7] + points[8]) / 2.0
    vector = shoulder_center - hip_center
    return float(np.degrees(np.arctan2(abs(vector[0]), abs(vector[1]) + 1e-6)))


def draw_pose_diagnostics(frame, display_joints, model_joints, quality_ok):
    status = f"MEDIAPIPE: {display_joints}/33 | AI: {model_joints}/17"
    if not quality_ok:
        status += " - STEP BACK / SHOW FULL BODY"
    color = (0, 190, 0) if quality_ok else (0, 140, 255)
    (text_width, text_height), _ = cv2.getTextSize(
        status, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2
    )
    cv2.rectangle(frame, (8, 8), (20 + text_width, 20 + text_height), (0, 0, 0), -1)
    cv2.putText(
        frame, status, (14, 14 + text_height), cv2.FONT_HERSHEY_SIMPLEX,
        0.58, color, 2, cv2.LINE_AA,
    )


@app.get("/alerts/status")
def alert_status():
    return get_alert_status()


@app.post("/blynk/test")
async def test_blynk_connection():
    try:
        await asyncio.to_thread(send_blynk_online_status)
        return {"status": "success", "message": "Blynk V0 received SYSTEM ONLINE"}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Blynk test failed: {type(exc).__name__}: {exc}")

@app.on_event("startup")
def startup_event():
    setup_hardware()
    threading.Thread(
        target=_publish_blynk_startup_status,
        name="blynk-startup",
        daemon=True,
    ).start()
    print("Edge AI Backend Started!")


def _publish_blynk_startup_status():
    try:
        send_blynk_online_status()
    except Exception as exc:
        # Failure is available through /alerts/status and runtime_alerts.log;
        # it must never prevent the camera/inference server from starting.
        print(f"Blynk startup status failed: {type(exc).__name__}: {exc}")

@app.on_event("shutdown")
def shutdown_event():
    cleanup_hardware()
    pose.close()
    print("Edge AI Backend Shutdown.")

@app.websocket("/ws/video")
async def websocket_video_endpoint(websocket: WebSocket):
    global global_video_source, active_video_websocket
    await websocket.accept()

    # Vite reloads and manual reconnects may leave an old WebSocket alive.
    # Replace it rather than opening another camera and inference loop.
    previous_websocket = active_video_websocket
    active_video_websocket = websocket
    if previous_websocket is not None and previous_websocket is not websocket:
        try:
            await previous_websocket.close(code=1012, reason="Superseded by a newer dashboard connection")
        except (RuntimeError, WebSocketDisconnect):
            pass
    
    current_source = global_video_source
    cap = open_capture(current_source)
    
    feature_sequence = deque(maxlen=INPUT_TIMESTEPS)
    pose_sequence = deque(maxlen=INPUT_TIMESTEPS)
    last_fall_time = 0
    fall_candidate_count = 0
    camera_read_failures = 0
    
    try:
        while True:
            # A newer dashboard connection owns the camera.  End this stale
            # loop before it can start another expensive inference pass.
            if active_video_websocket is not websocket:
                break
            # Check nếu nguồn video thay đổi (ví dụ user vừa upload file hoặc chuyển về webcam)
            if current_source != global_video_source:
                cap.release()
                current_source = global_video_source
                cap = open_capture(current_source)
                feature_sequence.clear()
                pose_sequence.clear()
            
            loop_start_time = time.time()
            ret, frame = await asyncio.to_thread(cap.read)
            
            if not ret or frame is None:
                if not is_camera_source(current_source):
                    # Video file đã chạy hết -> lặp lại từ đầu để liên tục test
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    feature_sequence.clear()
                    pose_sequence.clear()
                    await asyncio.sleep(0.04)
                    continue
                else:
                    # Không đọc được webcam (không có thiết bị webcam hoặc đang bị app khác chiếm)
                    camera_read_failures += 1
                    # Windows cameras may need a moment after another app
                    # releases them. Reopen periodically instead of requiring
                    # a backend restart.
                    if camera_read_failures % 4 == 0:
                        cap.release()
                        await asyncio.sleep(0.25)
                        cap = open_capture(current_source)
                    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(placeholder, "Webcam Not Available", (110, 220), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 165, 255), 2, cv2.LINE_AA)
                    cv2.putText(placeholder, "Please upload a video to test fall detection", (85, 270), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
                    _, buffer = cv2.imencode('.jpg', placeholder, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
                    await websocket.send_json({
                        "image": jpg_as_text,
                        "label": "no_webcam",
                        "confidence": 0.0,
                        "source_type": "webcam"
                    })
                    await asyncio.sleep(0.5)
                    continue
            
            # Frame resize nhẹ để AI chạy nhanh hơn nếu video gốc 4K/1080p
            camera_read_failures = 0
            frame_resized = await asyncio.to_thread(cv2.resize, frame, (640, 480))
            image_rgb = await asyncio.to_thread(cv2.cvtColor, frame_resized, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = await asyncio.to_thread(pose.detect, mp_image)
            
            # Vẽ khung xương lên frame trước
            display_visible_joints = 0
            raw_frame = extract_features(results)
            ai_visible_joints = model_visible_joint_count(raw_frame)
            pose_quality_ok = False
            if results.pose_landmarks:
                display_visible_joints = draw_mediapipe_skeleton(
                    frame_resized, results.pose_landmarks[0]
                )
                pose_quality_ok = has_required_pose_anchors(raw_frame)
            else:
                cv2.putText(frame_resized, "NO POSE - show full body", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,165,255), 2)
            draw_pose_diagnostics(
                frame_resized, display_visible_joints, ai_visible_joints, pose_quality_ok
            )
            feature_sequence.append(raw_frame)
            pose_sequence.append(pose_quality_ok)
            
            label = "non_fall" if results.pose_landmarks else "no_pose"
            conf = 0.0
            torso_angle = torso_angle_degrees(raw_frame)
            
            if len(feature_sequence) == INPUT_TIMESTEPS:
                quality_ratio = float(np.mean(pose_sequence))
                # A stale mostly-valid window must not trigger an alert when
                # the current frame is cropped or normalization anchors vanish.
                if not pose_quality_ok or quality_ratio < MIN_POSE_QUALITY_RATIO:
                    input_data = None
                else:
                    input_data = prepare_upfall_sequence(
                        np.array(feature_sequence, dtype=np.float32),
                        np.array(pose_sequence, dtype=bool),
                    )
                if input_data is None:
                    fall_candidate_count = 0
                    cv2.putText(frame_resized, "POSE QUALITY LOW", (10, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,165,255), 2)
                else:
                    out = await asyncio.to_thread(pmg_predictor.predict, input_data)
                    conf = float(out)

                posture_confirmed = (
                    torso_angle is not None
                    and torso_angle >= MIN_TORSO_ANGLE_DEGREES
                )
                if (
                    input_data is not None
                    and out >= FALL_CONFIDENCE_THRESHOLD
                    and posture_confirmed
                ):
                    fall_candidate_count += 1
                    label = (
                        "fall" if fall_candidate_count >= FALL_CONFIRMATION_FRAMES
                        else "fall_pending"
                    )
                else:
                    fall_candidate_count = 0

                if label == "fall":
                    current_time = time.time()
                    
                    # Vẽ hiệu ứng EMERGENCY giống hình minh hoạ
                    text = "EMERGENCY"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 3
                    thickness = 7
                    color = (0, 0, 255) # Đỏ
                    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
                    x = (frame_resized.shape[1] - text_width) // 2
                    y = text_height + 40 # Đưa lên góc trên cùng (cách mép trên một chút)
                    pad = 15
                    # Vẽ khung chữ nhật và text
                    if current_time - last_fall_time > FALL_ALERT_COOLDOWN_SECONDS:
                        print("TRIGGER ALARM!")
                        threading.Thread(target=trigger_alarm, args=(2.0,), daemon=True).start()
                        
                        # Gọi module cảnh báo mới (Lưu ảnh, Ghi log, Gửi Telegram, Gửi Email)
                        handle_fall_event(frame_resized.copy(), conf)
                        
                        last_fall_time = current_time
                elif input_data is not None and label == "fall_pending":
                    cv2.putText(
                        frame_resized,
                        f"VERIFYING FALL {fall_candidate_count}/{FALL_CONFIRMATION_FRAMES}",
                        (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (0, 165, 255), 2, cv2.LINE_AA,
                    )
            
            _, buffer = await asyncio.to_thread(
                cv2.imencode, '.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 60]
            )
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')
            
            payload = {
                "image": jpg_as_text,
                "label": label,
                "confidence": conf,
                "visible_joints": display_visible_joints,
                "model_visible_joints": ai_visible_joints,
                "pose_detected": bool(results.pose_landmarks),
                "pose_quality_ok": pose_quality_ok,
                "fall_probability": conf,
                "fall_threshold": FALL_CONFIDENCE_THRESHOLD,
                "model_f2_threshold": MODEL_F2_THRESHOLD,
                "torso_angle": torso_angle,
                "fall_confirmation_count": fall_candidate_count,
                "fall_confirmation_required": FALL_CONFIRMATION_FRAMES,
                "source_type": "webcam" if is_camera_source(current_source) else "video",
                "camera_index": current_source if is_camera_source(current_source) else selected_camera_index,
            }
            await websocket.send_json(payload)
            
            # Đồng bộ FPS nếu là file video để không bị phát quá nhanh
            if not is_camera_source(current_source):
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 5 or fps > 120 or np.isnan(fps):
                    fps = 30.0
                target_frame_time = 1.0 / fps
                elapsed = time.time() - loop_start_time
                sleep_duration = max(0.005, target_frame_time - elapsed)
                await asyncio.sleep(sleep_duration)
            else:
                # Nhường CPU cho luồng event loop (0.001s để không làm chậm video webcam)
                await asyncio.sleep(0.001)
            
    except (WebSocketDisconnect, RuntimeError):
        print("Frontend Client Disconnected.")
    finally:
        cap.release()
        if active_video_websocket is websocket:
            active_video_websocket = None

if __name__ == "__main__":
    # Webcam frames and alert diagnostics are private; expose locally by
    # default. Set up an authenticated reverse proxy for intentional LAN use.
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8002, reload=True)

